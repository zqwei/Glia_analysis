"""Steps 0-1: find the data of one recording and clean the raw volumes.

Everything here works on plain numpy arrays with the axis order (z, y, x).
"""
import csv
import glob
from typing import NamedTuple

import h5py
import numpy as np
from scipy.ndimage import median_filter

# ---- constants of the camera / microscope -----------------------------------
CAMERA_OFFSET = 100.0   # counts, the same for every pixel (camera maps are not usable any more)
PIXEL_GAIN = 1.0        # no gain normalisation
XY_UM = 6.5 / 16        # camera pixel 6.5 um / 16x objective  -> about 0.41 um per pixel
FUNC_Z_UM = 5.0         # z step of the functional imaging
REF_Z_UM = 1.0          # z step of the reference stack
XY_DOWNSAMPLE = 4       # xy block-mean used for the registration (1144 x 2048 -> 286 x 512)
FULL_SHAPE = (81, 1144, 2048)   # one functional volume (z, y, x)
TILE = 64               # segmentation works in tiles of 64 x 64 pixels (as in the old pipeline)
PADDED_Y = 1152         # 1144 rows padded to 18 tiles of 64


class Recording(NamedTuple):
    date: str
    fish: str
    imaging_dir: str      # folder with the functional TM*.h5 files
    ref_stack_dir: str    # folder with the reference stack TM*.h5 files
    save_dir: str         # where the final results go
    drug_start_s: float   # drug added, seconds after the start of imaging
    drug_end_s: float


def read_recording(csv_path, date, fish):
    """Look up one row of data_list_revision.csv."""
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            if row['date'] == str(date) and row['fish'] == fish:
                return Recording(
                    date=row['date'],
                    fish=row['fish'],
                    imaging_dir=row['data_loc'] + '/im_CM0',
                    ref_stack_dir=row['ref_stack'] + '/im_CM0',
                    save_dir=row['save_dir'],
                    drug_start_s=float(row['add_start']),
                    drug_end_s=float(row['add_end']),
                )
    raise ValueError(f'{date} {fish} is not in {csv_path}')


def list_volume_files(im_dir):
    """All volumes of a folder, sorted by time point."""
    return sorted(glob.glob(im_dir + '/TM*_CM0_CHN00.h5'))


def imaging_rate_hz(im_dir):
    """Volumes per second, first line of Stack_frequency.txt."""
    with open(im_dir + '/Stack_frequency.txt') as f:
        return float(f.readline())


# ---- reading and cleaning ------------------------------------------------------
def read_raw_volume(path):
    with h5py.File(path, 'r') as f:
        return f['default'][()]


def subtract_offset(raw):
    """(raw - offset) / gain. Zero or negative values are set to 1e-6, as in the old code."""
    volume = (raw.astype(np.float32) - CAMERA_OFFSET) / PIXEL_GAIN
    volume[volume <= 0] = 1e-6
    return volume


def clean_volume(path, median=True):
    """Raw file -> offset subtracted volume, optionally with the 3x3 in-plane median filter.

    The median filter is only needed for the volumes that go to cell segmentation.
    For registration it is skipped, the xy block mean does the denoising.
    """
    volume = subtract_offset(read_raw_volume(path))
    if median:
        volume = median_filter(volume, size=(1, 3, 3))
    return volume


def block_mean_xy(volume, factor=XY_DOWNSAMPLE):
    """Average factor x factor pixels in xy."""
    z, y, x = volume.shape
    blocks = volume.reshape(z, y // factor, factor, x // factor, factor)
    return blocks.mean(axis=(2, 4), dtype=np.float32)


def mean_volume_downsampled(paths):
    """Average several volumes (a block of frames, or one reference stack), then block-mean xy."""
    total = None
    for path in paths:
        volume = clean_volume(path, median=False)
        total = volume if total is None else total + volume
    return block_mean_xy(total / len(paths))


def stack_on_functional_grid(path):
    """Reference stack (401 planes of 1 um) -> (81, 1144, 2048) on the functional z grid (5 um).
    Each functional plane is the mean of the 5 reference planes around it (z-2 ... z+2).
    One output plane at a time, so only a few planes are converted to float at once."""
    step = int(round(FUNC_Z_UM / REF_Z_UM))
    raw = read_raw_volume(path)
    if raw.shape[0] == FULL_SHAPE[0]:                       # already on the functional z grid (81 planes), nothing to average
        return subtract_offset(raw)
    out = np.empty((FULL_SHAPE[0], raw.shape[1], raw.shape[2]), dtype=np.float32)
    for plane in range(FULL_SHAPE[0]):
        group = raw[max(0, step * plane - step // 2):min(raw.shape[0], step * plane + step // 2 + 1)]
        out[plane] = subtract_offset(group).mean(axis=0)
    return out
