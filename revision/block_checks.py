"""Checks of every registered block that need the frames once more (run after the registration).

For each block (5 frames averaged, one transform for all 5), saved as numbers per block:
  own_corr      correlation of the block with the template after its own transform
  neighbour_corr  the same, but with the median transform of the 3 blocks before and the 3 blocks after
                -> if this is higher than own_corr, the neighbours' transform fits better: the own estimate failed
  bright_corr   correlation in the tiles with real signal: (10th percentile, lowest)
  bright_shift  left-over xy shift (um) in the same tiles: (median, 90th percentile, largest)
                -> a rigid transform that does not fit (deformation) leaves correlation low and shifts large there
One small file per block, saved as soon as it is done (a stopped run is continued where it stopped).
"""
import os

import numpy as np
import SimpleITK as sitk

from prep import FULL_SHAPE, FUNC_Z_UM, XY_DOWNSAMPLE, XY_UM, block_mean_xy, read_raw_volume, subtract_offset
from qc import bright_tiles, tile_correlations, tile_shift_vectors
from registration import move_to_template_space, volume_center_um


def check_file(check_dir, start):
    return f'{check_dir}/block_{start:06d}.npz'


def neighbour_params(all_params, b, n_each_side=3):
    """Median transform of the blocks next to block b (not b itself)."""
    first, stop = max(0, b - n_each_side), min(len(all_params), b + n_each_side + 1)
    others = [i for i in range(first, stop) if i != b]
    return np.median(all_params[others], axis=0)


def check_blocks(block_indices, volume_files, template_file, block_starts, all_params, check_dir, block_size=5):
    """Run the checks for some blocks (a task of the worker pool). Blocks that already have a file are skipped."""
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    template = np.load(template_file)
    bright = bright_tiles(template)
    center = volume_center_um(FULL_SHAPE)
    for b in block_indices:
        start = int(block_starts[b])
        final_file = check_file(check_dir, start)
        if os.path.exists(final_file):
            continue
        frames = [block_mean_xy(subtract_offset(read_raw_volume(f))) for f in volume_files[start:start + block_size]]
        block = np.mean(frames, axis=0)
        own = move_to_template_space(block, template, all_params[b], FUNC_Z_UM, center)
        neighbours = move_to_template_space(block, template, neighbour_params(all_params, b), FUNC_Z_UM, center)
        own_corr = np.corrcoef(own.ravel(), template.ravel())[0, 1]
        neighbour_corr = np.corrcoef(neighbours.ravel(), template.ravel())[0, 1]

        tile_corr = tile_correlations(template, own)[bright]
        tile_corr = tile_corr[~np.isnan(tile_corr)]
        shifts = tile_shift_vectors(template, own, XY_UM * XY_DOWNSAMPLE)
        shift_um = np.hypot(shifts[..., 0], shifts[..., 1])[bright]
        shift_um = shift_um[~np.isnan(shift_um)]
        np.savez(final_file[:-4] + '.tmp.npz', own_corr=own_corr, neighbour_corr=neighbour_corr,
                 bright_corr=np.array([np.percentile(tile_corr, 10), tile_corr.min()]),
                 bright_shift=np.array([np.median(shift_um), np.percentile(shift_um, 90), shift_um.max()]))
        os.replace(final_file[:-4] + '.tmp.npz', final_file)
    return len(block_indices)


def combine_checks(check_dir, block_starts):
    """All block files in block order. Returns own_corr (n,), neighbour_corr (n,), bright_corr (n, 2), bright_shift (n, 3)."""
    files = [np.load(check_file(check_dir, int(s))) for s in block_starts]
    return (np.array([f['own_corr'] for f in files]), np.array([f['neighbour_corr'] for f in files]),
            np.array([f['bright_corr'] for f in files]), np.array([f['bright_shift'] for f in files]))
