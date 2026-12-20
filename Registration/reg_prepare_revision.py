"""Prepare the images of the revision fish for greedy.

    python reg_prepare_revision.py            all fish of the data list
    python reg_prepare_revision.py 20261101 fish00

For every fish (arrays are (z, y, x)):
  1. read the reference stacks, align them to the first one with the transforms that are
     already saved in save_dir/ref_stack_params.npy, and average them
  2. xy block mean, z in pairs of planes (2 um), clip, subtract the percentile, divide by the max
  3. flip as set in reg_revision_settings.py
  4. save fix.nii.gz, altas.nii.gz and sample_parameters.npz in WORK_ROOT/<date>_<fish>/

The functional image Y_ave.npy is already in the space of the reference stack (the revision
pipeline registered every frame to the template made from it), so the functional -> high-res
step is the identity: only an identity fimg_fix_affine.mat is written.
"""
import csv
import glob
import os
import shutil
import sys

import h5py
import nibabel as nib
import numpy as np

# the revision pipeline (prep.py, registration.py) sits next to this folder in the repository
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'revision'))
import reg_revision_settings as cfg
from prep import FUNC_Z_UM, block_mean_xy, clean_volume
from registration import make_transform, to_sitk_image, volume_center_um
import SimpleITK as sitk

FULL_SHAPE = (81, 1144, 2048)


def read_data_list():
    with open(cfg.DATA_LIST, newline='') as f:
        return list(csv.DictReader(f))


def fish_name_of(row):
    return row['date'] + '_' + row['fish']


def read_z_step(xml_file):
    """z_step (um) of an experiment, from its ch0_cam0.xml."""
    from xml.dom import minidom
    xml_doc = minidom.parse(xml_file)
    for item in xml_doc.getElementsByTagName('info'):
        attributes = dict(item.attributes.items())
        if 'z_step' in attributes:
            return float(attributes['z_step'])
    raise ValueError('no z_step in ' + xml_file)


def normalise(volume, lower_percentile):
    """Clip at the upper percentile, subtract the lower percentile, divide by the max."""
    volume = volume.astype('float32')
    upper = np.percentile(volume, cfg.UPPER_PERCENTILE)
    lower = np.percentile(volume, lower_percentile)
    volume[volume > upper] = upper
    volume = volume - lower
    volume[volume < 0] = 0
    return volume / volume.max()


def average_ref_stacks(row):
    """Mean of all reference stacks of a fish after the saved rigid alignment to the first.

    Returns (volume, z_um): volume (z, y, x) with xy block mean of XY_DOWN, z_um its z step.
    """
    ref_dir = row['ref_stack'] + '/im_CM0'
    files = sorted(glob.glob(ref_dir + '/TM*_CM0_CHN00.h5'))
    params = np.load(row['save_dir'] + '/ref_stack_params.npy')
    if len(files) != len(params):
        raise ValueError('%d stacks but %d transforms' % (len(files), len(params)))
    z_um = read_z_step(ref_dir + '/ch0_cam0.xml')
    center = volume_center_um(FULL_SHAPE)
    first = None
    total = None
    for path, param in zip(files, params):
        stack = block_mean_xy(clean_volume(path, median=False), cfg.XY_DOWN)
        if first is None:
            first = stack
        moved = stack
        if np.any(param != 0):
            fixed_image = to_sitk_image(first, z_um, cfg.XY_DOWN)
            moving_image = to_sitk_image(stack, z_um, cfg.XY_DOWN)
            transform = make_transform(param, center)
            resampled = sitk.Resample(moving_image, fixed_image, transform,
                                      sitk.sitkLinear, 0.0)
            moved = sitk.GetArrayFromImage(resampled)
        total = moved if total is None else total + moved
    return total / len(files), z_um, len(files)


def to_fix_z_grid(volume, z_um):
    """1 um planes -> pairs of planes averaged (2 um). Stacks with a coarser step stay as they are."""
    if z_um != 1.0:
        return volume, z_um
    n_pairs = volume.shape[0] // 2
    pairs = volume[:2 * n_pairs].reshape(n_pairs, 2, volume.shape[1], volume.shape[2])
    return pairs.mean(axis=1), cfg.FIX_Z_UM


def apply_flips(volume):
    if cfg.FLIP_Z:
        volume = volume[::-1]
    if cfg.FLIP_Y:
        volume = volume[:, ::-1]
    if cfg.FLIP_X:
        volume = volume[:, :, ::-1]
    return np.ascontiguousarray(volume)


def load_atlas():
    """Atlas as in registration.py: swap y and x, flip z, crop z, xy block mean, normalise.
    The result is cached because it is the same for every fish."""
    os.makedirs(cfg.ATLAS_CACHE_DIR, exist_ok=True)
    cache = '%s/atlas_xy%d_z%d.npy' % (cfg.ATLAS_CACHE_DIR, cfg.XY_DOWN, cfg.ATLAS_Z_PLANES)
    if os.path.exists(cache):
        return np.load(cache)
    with h5py.File(cfg.ATLAS_FILE, 'r') as f:
        atlas = f['channel0'][()]
    atlas = np.swapaxes(atlas, 1, 2)[::-1][:cfg.ATLAS_Z_PLANES].astype('float32')
    if cfg.ATLAS_X_RANGE is not None:
        atlas = atlas[:, :, cfg.ATLAS_X_RANGE[0]:cfg.ATLAS_X_RANGE[1]]
    n_z, n_y, n_x = atlas.shape
    n_y = n_y // cfg.XY_DOWN * cfg.XY_DOWN
    n_x = n_x // cfg.XY_DOWN * cfg.XY_DOWN
    atlas = block_mean_xy(atlas[:, :n_y, :n_x], cfg.XY_DOWN)
    atlas = normalise(atlas, cfg.LOWER_PERCENTILE)
    np.save(cache, atlas)
    return atlas


def save_nifti(volume, voxel_um, path):
    """(z, y, x) array -> (x, y, z) NIfTI with the voxel size as affine."""
    affine = np.diag([voxel_um[0], voxel_um[1], voxel_um[2], 1.0])
    nib.save(nib.Nifti1Image(volume.swapaxes(0, 2), affine=affine), path)


def prepare_fish(row):
    name = fish_name_of(row)
    work_dir = cfg.WORK_ROOT + '/' + name + '/'
    os.makedirs(work_dir, exist_ok=True)
    if os.path.exists(work_dir + 'sample_parameters.npz'):
        print(name, 'already prepared')
        return
    print(name, 'averaging the reference stacks', flush=True)
    fix, z_um, n_stacks = average_ref_stacks(row)
    fix, fix_z_um = to_fix_z_grid(fix, z_um)
    fix = normalise(fix, cfg.LOWER_PERCENTILE)
    fix = apply_flips(fix)
    atlas = load_atlas()
    atlas_x_start = 0 if cfg.ATLAS_X_RANGE is None else cfg.ATLAS_X_RANGE[0]

    xy_um = cfg.XY_UM * cfg.XY_DOWN
    fix_vox = np.array([xy_um, xy_um, fix_z_um])
    atlas_vox = np.array([xy_um, xy_um, cfg.ATLAS_Z_UM])
    save_nifti(fix, fix_vox, work_dir + 'fix.nii.gz')
    save_nifti(atlas, atlas_vox, work_dir + 'altas.nii.gz')    # file name as in the old code

    fz, fy, fx = fix.shape
    az, ay, ax = atlas.shape
    # voxel sizes as (x, y, z, 1), the format of the older registrations (reg_points_*.py use [:-1])
    fimg_vox = np.array([cfg.XY_UM, cfg.XY_UM, FUNC_Z_UM, 1.0])
    np.savez(work_dir + 'sample_parameters',
             fix_range=np.array([[0, fx], [0, fy], [0, fz]]),
             atlas_range=np.array([[0, ax], [0, ay], [0, az]]),
             fimg_vox=fimg_vox, fix_vox=np.append(fix_vox, 1.0),
             atlas_vox=np.append(atlas_vox, 1.0), xy_down=cfg.XY_DOWN,
             flip_xyz=np.array([cfg.FLIP_X, cfg.FLIP_Y, cfg.FLIP_Z]),
             n_ref_stacks=n_stacks, ref_z_um=z_um,
             func_shape=np.array(FULL_SHAPE), atlas_x_start=atlas_x_start)
    shutil.copy(cfg.__file__.replace('.pyc', '.py'), work_dir + 'reg_revision_settings.py')
    shutil.copy(cfg.PATHS_FILE, work_dir + 'reg_paths.json')

    # functional image and high-res stack share one space: identity transform
    registration_dir = row['save_dir'] + '/registration/'
    os.makedirs(registration_dir, exist_ok=True)
    np.savetxt(registration_dir + 'fimg_fix_affine.mat', np.eye(4), fmt='%.6f')
    print(name, 'fix', fix.shape, fix_vox, 'atlas', atlas.shape, atlas_vox, flush=True)


if __name__ == '__main__':
    rows = read_data_list()
    for row in rows:
        if len(sys.argv) == 3 and (row['date'], row['fish']) != (sys.argv[1], sys.argv[2]):
            continue
        if row['excluded_fish'] == 'T':
            print(fish_name_of(row), 'excluded fish, skipped')
            continue
        if (row['date'], row['fish']) in cfg.SKIP_FISH:
            print(fish_name_of(row), 'in SKIP_FISH, skipped')
            continue
        prepare_fish(row)
