"""Step 5: apply the rigid transforms to every frame at full resolution.

The corrected volumes are all in the same pixel space: the functional resolution
(81 planes of 5 um, 1144 x 2048 pixels of 0.41 um), aligned to the reference-stack template.
"""
import h5py
import numpy as np
import SimpleITK as sitk
import zarr
from scipy.ndimage import median_filter

from prep import FULL_SHAPE, FUNC_Z_UM, PADDED_Y, XY_UM, clean_volume, subtract_offset
from registration import make_transform, rigid_matrix_um, to_sitk_image, volume_center_um


def correct_volume(path, params):
    """Read one frame, clean it (offset + median filter) and move it into the template space."""
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    volume = clean_volume(path, median=True)
    image = to_sitk_image(volume, FUNC_Z_UM, xy_downsample=1)      # full resolution
    transform = make_transform(params, volume_center_um(FULL_SHAPE))
    corrected = sitk.Resample(image, image, transform, sitk.sitkLinear, 0.0)
    return sitk.GetArrayFromImage(corrected)


def create_corrected_store(store_path, n_frames):
    """Empty zarr array (frame, z, y, x). One chunk = a quarter-resolution tile of 9 planes,
    so each frame can be written by a different worker without conflicts."""
    return zarr.create_array(store=store_path, shape=(n_frames, *FULL_SHAPE),
                             chunks=(1, 9, 286, 512), dtype='float16', overwrite=True)


def correct_and_save_frame(job, store_path):
    """job = (index in the store, file of the frame, 6 transform parameters)."""
    index, path, params = job
    corrected = correct_volume(path, params)
    store = zarr.open_array(store_path, mode='r+')
    store[index] = corrected.astype(np.float16)
    return index


def source_planes_needed(params, planes):
    """Which planes of the raw frame are needed to compute the output planes `planes`?
    The corners of the output slab are moved with the transform, the planes between the
    lowest and the highest source position (and one more on each side for the interpolation) are read."""
    matrix = rigid_matrix_um(params, volume_center_um(FULL_SHAPE))
    x_um, y_um = (FULL_SHAPE[2] - 1) * XY_UM, (FULL_SHAPE[1] - 1) * XY_UM
    z_um = np.array([planes[0], planes[-1]]) * FUNC_Z_UM
    corners = np.array([[x, y, z, 1.0] for x in (0, x_um) for y in (0, y_um) for z in z_um])
    source_z = (matrix @ corners.T)[2] / FUNC_Z_UM                  # in planes
    first = max(0, int(np.floor(source_z.min())) - 1)
    stop = min(FULL_SHAPE[0], int(np.ceil(source_z.max())) + 2)
    return first, stop


def correct_slab_frame(path, params, planes, median=True):
    """One frame, only a few planes: read what is needed from the raw file and move it into the template space.

    planes : the output planes, e.g. range(10, 20)
    Returns float16 (n_planes, 1152, 2048). Pixels that are outside of the imaged volume are NaN
    (not zero, zero would look like a drop of the signal). The 8 padding rows are NaN, too.
    """
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    first, stop = planes[0], planes[-1] + 1
    padded = np.full((len(planes), PADDED_Y, FULL_SHAPE[2]), np.nan, dtype=np.float32)
    read_first, read_stop = source_planes_needed(params, planes)
    if read_stop <= read_first:                                 # the whole slab is outside of the frame
        return padded.astype(np.float16)
    with h5py.File(path, 'r') as f:
        raw = f['default'][read_first:read_stop]               # only these planes are read and decompressed
    image = to_sitk_image(subtract_offset(raw), FUNC_Z_UM, xy_downsample=1)
    image.SetOrigin((0.0, 0.0, read_first * FUNC_Z_UM))         # position of the first plane in um

    target = sitk.Image(FULL_SHAPE[2], FULL_SHAPE[1], len(planes), sitk.sitkFloat32)
    target.SetSpacing((XY_UM, XY_UM, FUNC_Z_UM))
    target.SetOrigin((0.0, 0.0, first * FUNC_Z_UM))
    transform = make_transform(params, volume_center_um(FULL_SHAPE))
    moved = sitk.GetArrayFromImage(sitk.Resample(image, target, transform, sitk.sitkLinear, float('nan')))

    outside = np.isnan(moved)
    if median:                                                  # 3 x 3 median filter in each plane (zeros outside)
        moved[outside] = 0.0
        moved = median_filter(moved, size=(1, 3, 3))
        moved[outside] = np.nan
    padded[:, :FULL_SHAPE[1]] = moved
    return padded.astype(np.float16)
