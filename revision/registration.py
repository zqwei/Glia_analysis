"""Steps 2-3: 3D rigid registration of functional volumes to the reference-stack template.

A rigid transform is stored as 6 plain numbers
    params = [rot_x, rot_y, rot_z, shift_x, shift_y, shift_z]
rotations in radians, shifts in micrometres (SimpleITK Euler3D convention).
Because the shifts are in micrometres, a transform estimated on the xy-downsampled
volumes can be applied unchanged to the full-resolution volumes.

All volumes are numpy arrays with the axis order (z, y, x).
"""
import os
from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import uniform_filter1d

from parallel import run_parallel
from prep import (FUNC_Z_UM, FULL_SHAPE, REF_Z_UM, XY_DOWNSAMPLE, XY_UM,
                  mean_volume_downsampled, stack_on_functional_grid)
from qc import tile_scores


# ---- geometry -----------------------------------------------------------------
def volume_center_um(full_shape):
    """Physical centre (x, y, z) in um of a full-resolution functional volume.
    The rotation centre is always this point, for downsampled and full-res images."""
    z, y, x = full_shape
    return ((x - 1) / 2 * XY_UM, (y - 1) / 2 * XY_UM, (z - 1) / 2 * FUNC_Z_UM)


def to_sitk_image(volume, z_um, xy_downsample=XY_DOWNSAMPLE):
    """numpy (z, y, x) -> SimpleITK image with the correct physical pixel size and position."""
    image = sitk.GetImageFromArray(volume.astype(np.float32))
    image.SetSpacing((XY_UM * xy_downsample, XY_UM * xy_downsample, z_um))
    # the centre of a block-mean pixel sits half a block inside the first full-res pixel
    xy_origin = (xy_downsample - 1) / 2 * XY_UM
    image.SetOrigin((xy_origin, xy_origin, 0.0))
    return image


def make_transform(params, center_um):
    transform = sitk.Euler3DTransform()
    transform.SetCenter(center_um)
    transform.SetParameters([float(p) for p in params])
    return transform


# ---- one registration -----------------------------------------------------------
def register_rigid3d(template, moving, z_um, center_um, start_params=None):
    """Find the rigid transform that maps the template onto the moving volume.

    template, moving : numpy arrays (z, y, x) of the same shape (xy-downsampled)
    z_um             : z step of both volumes
    start_params     : 6 numbers to start from, default is no motion
    The similarity measure that is optimised is mutual information (32 bins).
    Returns (params, score). score is the plain correlation between the registered moving volume
    and the template, 1 is perfect. It is only used for quality control.
    """
    fixed_image = to_sitk_image(template, z_um)
    moving_image = to_sitk_image(moving, z_um)
    if start_params is None:
        start_params = np.zeros(6)

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.1, 1)    # 10 % of the voxels, fixed seed
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-3, numberOfIterations=100,
        relaxationFactor=0.5, gradientMagnitudeTolerance=1e-8)
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel([4, 2, 1])      # coarse -> fine, the finest level is the input itself
    registration.SetSmoothingSigmasPerLevel([2, 1, 0])    # (tested: within 0.3 um of a full resolution registration)
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    registration.SetInitialTransform(make_transform(start_params, center_um), inPlace=False)

    final_transform = registration.Execute(fixed_image, moving_image)
    params = np.array(final_transform.GetParameters())
    registered = move_to_template_space(moving, template, params, z_um, center_um)
    return params, np.corrcoef(registered.ravel(), template.ravel())[0, 1]


def rigid_matrix_um(params, center_um):
    """The transform as a 4x4 matrix in micrometres (x, y, z order).
    It maps a point of the template to the point of the moving volume that belongs to it."""
    transform = make_transform(params, center_um)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array(transform.GetMatrix()).reshape(3, 3)
    matrix[:3, 3] = transform.TransformPoint((0.0, 0.0, 0.0))
    return matrix


def matrix_in_voxels(matrix_um, spacing_um, origin_um=(0.0, 0.0, 0.0)):
    """The same transform written for pixel indices (x, y, z order) of an image with the
    given pixel size, instead of micrometres."""
    index_to_um = np.eye(4)
    index_to_um[:3, :3] = np.diag(spacing_um)
    index_to_um[:3, 3] = origin_um
    return np.linalg.inv(index_to_um) @ matrix_um @ index_to_um


def move_to_template_space(moving, template, params, z_um, center_um):
    """Resample a moving volume into the template space with a given transform."""
    fixed_image = to_sitk_image(template, z_um)
    moving_image = to_sitk_image(moving, z_um)
    transform = make_transform(params, center_um)
    resampled = sitk.Resample(moving_image, fixed_image, transform, sitk.sitkLinear, 0.0)
    return sitk.GetArrayFromImage(resampled)


# ---- step 2: template from the reference stack ----------------------------------
def to_functional_z_grid(stack):
    """1 um ref stack (401 planes) -> 5 um functional grid (81 planes).
    Each functional plane is the mean of the 5 ref planes around it (z-2 ... z+2)."""
    step = int(round(FUNC_Z_UM / REF_Z_UM))
    smoothed = uniform_filter1d(stack, size=step, axis=0, mode='nearest')
    return smoothed[::step]


def build_template(ref_files, n_workers):
    """Average the reference stacks and put them on the functional z grid.

    1. read + offset + xy block mean of every stack (parallel)
    2. register stacks 1..N to stack 0 (parallel), to remove drift between the stacks
    3. average the aligned stacks, convert to the functional z grid
    Returns template (81, 286, 512) and the 6 transform parameters of every stack.
    A stack that already has the 81 planes of the functional grid (5 um) is used as it is (no averaging of planes).
    """
    stacks = run_parallel(mean_volume_downsampled_one, ref_files, n_workers=n_workers)
    stacks = np.array(stacks)                                  # (n_stack, 401, 286, 512)
    # the ref stack covers the same 0-400 um in z as the functional volume -> same centre
    center = volume_center_um((81, 1144, 2048))
    first = stacks[0]
    z_um = stack_z_um(stacks.shape[1])

    others = list(stacks[1:])
    results = run_parallel(register_stack_to_first, others, n_workers=n_workers,
                           first=first, center=center, z_um=z_um) if others else []     # a single stack: nothing to align
    aligned = [first]
    stack_params = [np.zeros(6)]
    for stack, (params, _) in zip(others, results):
        aligned.append(move_to_template_space(stack, first, params, z_um, center))
        stack_params.append(params)

    average = np.mean(aligned, axis=0)
    template = average if z_um == FUNC_Z_UM else to_functional_z_grid(average)
    return template, np.array(stack_params)


def stack_moved_to_first(job):
    """One reference stack on the functional grid at full resolution, moved onto the first stack.
    job = (file of the stack, 6 transform parameters from build_template). The transform is in um,
    so it can be used at full resolution although it was found on the downsampled stacks."""
    path, params = job
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    image = to_sitk_image(stack_on_functional_grid(path), FUNC_Z_UM, xy_downsample=1)
    transform = make_transform(params, volume_center_um(FULL_SHAPE))
    return sitk.GetArrayFromImage(sitk.Resample(image, image, transform, sitk.sitkLinear, 0.0))


def build_template_full_resolution(ref_files, stack_params, n_workers):
    """The same template as build_template, but at full resolution: (81, 1144, 2048) float32.
    The stack transforms (stack_params) come from build_template."""
    moved = run_parallel(stack_moved_to_first, list(zip(ref_files, stack_params)), n_workers=n_workers,
                         description='full resolution template')
    return np.mean(moved, axis=0, dtype=np.float32)


def mean_volume_downsampled_one(path):
    return mean_volume_downsampled([path])


def stack_z_um(n_planes):
    """z step of a reference stack: 1 um (401 planes), or 5 um if it already has the 81 planes of the functional volume."""
    return FUNC_Z_UM if n_planes == FULL_SHAPE[0] else REF_Z_UM


def register_stack_to_first(stack, first, center, z_um=REF_Z_UM):
    return register_rigid3d(first, stack, z_um, center)


# ---- step 3: register blocks of frames ------------------------------------------
@dataclass
class BlockResults:
    """One entry per block of frames. All fields are numpy arrays with one row per block."""
    block_starts: np.ndarray     # first frame index of each block
    params: np.ndarray           # (n_blocks, 6) rigid transform
    score: np.ndarray            # correlation with the template after registration
    tile_ncc: np.ndarray         # lowest-10% tile correlation (local misfit)
    tile_shift_um: np.ndarray    # 90th percentile of the local xy shift left over (local deformation)
    coverage: np.ndarray         # (n_blocks, n_planes) fraction of the brain of each plane inside the imaged volume

    FIELDS = ('block_starts', 'params', 'score', 'tile_ncc', 'tile_shift_um', 'coverage')

    def save(self, path):
        np.savez(path, **{name: getattr(self, name) for name in self.FIELDS})

    @staticmethod
    def load(path):
        d = np.load(path)
        coverage = d['coverage'] if 'coverage' in d.files else np.full((len(d['score']), 1), np.nan)
        return BlockResults(d['block_starts'], d['params'], d['score'], d['tile_ncc'],
                            d['tile_shift_um'], coverage)

    @staticmethod
    def join(list_of_results):
        return BlockResults(*[np.concatenate([getattr(r, name) for r in list_of_results])
                              for name in BlockResults.FIELDS])


def make_chains(frame_ranges, block_size, blocks_per_chain):
    """Cut the frame ranges into blocks of `block_size` frames, and the blocks into chains.

    frame_ranges : list of (first_frame, stop_frame), e.g. [(0, 10806)]
    A chain is a run of neighbouring blocks that one worker registers one after the other.
    Different chains run in parallel. Returns a list of arrays with the first frame of each block.
    """
    chains = []
    for first_frame, stop_frame in frame_ranges:
        starts = np.arange(first_frame, stop_frame - block_size + 1, block_size)
        for i in range(0, len(starts), blocks_per_chain):
            chains.append(starts[i:i + blocks_per_chain])
    return chains


def register_one_block(start, volume_files, template, center, block_size, mode, previous_params):
    """Register the average of one block of frames to the template.
    Returns (6 transform parameters, correlation score, worst tile correlation, local shift left in um)."""
    block = mean_volume_downsampled(volume_files[start:start + block_size])     # 5 frames averaged -> one low-noise volume

    params, score = None, -np.inf
    if mode in ('independent', 'best') or previous_params is None:
        params, score = register_rigid3d(template, block, FUNC_Z_UM, center)
    if mode in ('warm', 'best') and previous_params is not None:
        warm_params, warm_score = register_rigid3d(template, block, FUNC_Z_UM, center,
                                                   start_params=previous_params)
        if warm_score > score:
            params, score = warm_params, warm_score

    corrected = move_to_template_space(block, template, params, FUNC_Z_UM, center)
    tile_ncc, tile_shift = tile_scores(template, corrected, pixel_um=XY_UM * XY_DOWNSAMPLE)
    return params, score, tile_ncc, tile_shift


def register_chain(block_starts, volume_files, template, block_size=5, mode='best'):
    """Register a run of neighbouring blocks to the template (runs inside one worker).

    block_starts : first frame of every block of this chain
    volume_files : list with the file of every frame of the recording
    mode         : 'independent' every block starts from "no motion"
                   'warm'        every block starts from the result of the previous block
                   'best'        try both starting points and keep the better score
    """
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)   # parallelism is across workers
    center = volume_center_um((template.shape[0], 1144, 2048))

    all_params, all_scores, all_tile_ncc, all_tile_shift = [], [], [], []
    previous_params = None
    for start in block_starts:
        params, score, tile_ncc, tile_shift = register_one_block(start, volume_files, template, center,
                                                                 block_size, mode, previous_params)
        previous_params = params
        all_params.append(params)
        all_scores.append(score)
        all_tile_ncc.append(tile_ncc)
        all_tile_shift.append(tile_shift)

    return BlockResults(np.array(block_starts), np.array(all_params), np.array(all_scores),
                        np.array(all_tile_ncc), np.array(all_tile_shift),
                        np.full((len(block_starts), template.shape[0]), np.nan))     # coverage: filled in the QC stage


def block_result_file(block_dir, start):
    return f'{block_dir}/block_{start:06d}.npz'


def register_and_save_blocks(block_starts, volume_files, template_file, block_dir, block_size=5, mode='independent'):
    """Like register_chain, but every block is saved to its own small file as soon as it is done.
    A stopped run loses at most the block that was in progress; blocks that have a file are skipped.
    The template is read from template_file (so that it does not have to be sent to every task)."""
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    template = np.load(template_file)
    center = volume_center_um((template.shape[0], 1144, 2048))
    previous_params = None
    for start in block_starts:
        final_file = block_result_file(block_dir, start)
        if os.path.exists(final_file):
            previous_params = np.load(final_file)['params'][0]
            continue
        params, score, tile_ncc, tile_shift = register_one_block(start, volume_files, template, center,
                                                                 block_size, mode, previous_params)
        previous_params = params
        result = BlockResults(np.array([start]), params[None], np.array([score]), np.array([tile_ncc]),
                              np.array([tile_shift]), np.full((1, template.shape[0]), np.nan))
        result.save(final_file[:-4] + '.tmp.npz')                # a stopped run never leaves a half written file
        os.replace(final_file[:-4] + '.tmp.npz', final_file)
    return len(block_starts)


def params_for_frames(frame_ids, results):
    """The transform of every frame = the transform of the block the frame belongs to."""
    which_block = np.searchsorted(results.block_starts, frame_ids, side='right') - 1
    which_block = np.clip(which_block, 0, len(results.block_starts) - 1)
    return results.params[which_block]
