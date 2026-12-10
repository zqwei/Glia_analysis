"""Y_ave (mean image) and cell_center for one processed recording.

    python summary_images.py 20261027 fish01

Y_ave.npy       (81, 1144, 2048, 1) float16, like the old pipeline. The mean over frames of the corrected volumes
                (the same correction as for finding the cells), in the pixel space of the template. Only every
                SAMPLE_EVERY-th frame before the drug is used: the mean image is very stable, so a subsample is enough.
cell_center.npy (cells, 3) float32: plane, row, column of the centre of each cell, in the pixel grid of Y_ave.
                The same order as the rows of cell_raw_dff_sparse.npz. The recipe of cell_location() in
                .depreciated/DataProcessing/cell_centers.py: centre of mass of the footprint above 40 % of its maximum.
"""
import os
import sys
import time

import numpy as np

from apply import correct_slab_frame
from copy_recording import CSV_PATH, run_dir_of
from parallel import choose_n_workers, run_parallel
from prep import FULL_SHAPE, list_volume_files, read_recording
from registration import BlockResults, params_for_frames
from runlog import log_stage

SAMPLE_EVERY = 10          # frames before the drug: every 10th (3375 s * 2 Hz / 10 = 675 frames)
N_SLABS = 8
FRAMES_PER_TASK = 50


def mean_task(job, volume_files, params_per_frame):
    """Sum and count of the corrected planes of one slab over some frames. NaN (outside of the volume) is not counted."""
    planes, frames = job
    total = np.zeros((len(planes), FULL_SHAPE[1], FULL_SHAPE[2]), dtype=np.float32)
    count = np.zeros(total.shape, dtype=np.uint16)
    for frame in frames:
        corrected = correct_slab_frame(volume_files[frame], params_per_frame[frame], planes)[:, :FULL_SHAPE[1]].astype(np.float32)
        inside = ~np.isnan(corrected)
        total[inside] += corrected[inside]
        count += inside
    return planes[0], total, count


def compute_y_ave(volume_files, results, frames, n_workers):
    params_per_frame = params_for_frames(np.arange(len(volume_files)), results)
    slabs = [[int(p) for p in s] for s in np.array_split(np.arange(FULL_SHAPE[0]), N_SLABS)]
    frame_groups = [frames[i:i + FRAMES_PER_TASK] for i in range(0, len(frames), FRAMES_PER_TASK)]
    jobs = [(slab, [int(f) for f in group]) for slab in slabs for group in frame_groups]
    parts = run_parallel(mean_task, jobs, n_workers, description='mean image', volume_files=volume_files,
                         params_per_frame=params_per_frame)
    y_ave = np.zeros((FULL_SHAPE[0], FULL_SHAPE[1], FULL_SHAPE[2]), dtype=np.float32)
    count = np.zeros(y_ave.shape, dtype=np.uint32)
    for first_plane, total, n in parts:
        y_ave[first_plane:first_plane + len(total)] += total
        count[first_plane:first_plane + len(total)] += n
    y_ave = np.where(count > 0, y_ave / np.maximum(count, 1), 0)
    return y_ave.astype(np.float16)[..., None], count


def compute_cell_center(A, A_loc, chunk=50000):
    """(plane, row, column) = (z, y, x) of every cell: centre of mass of the footprint above 40 % of its maximum, plus the tile corner.
    Vectorised version of cell_location() in .depreciated/DataProcessing/cell_centers.py (the correct one, not cell_location_,
    which is marked there as a rotation mistake). The footprints are 64 x 64 here, 100 x 100 there."""
    center = np.zeros((len(A), 3), dtype=np.float32)
    rows, cols = np.arange(A.shape[1])[None, :, None], np.arange(A.shape[2])[None, None, :]
    for first in range(0, len(A), chunk):
        footprint = A[first:first + chunk].astype(np.float32)
        footprint[footprint < 0.4 * footprint.max(axis=(1, 2), keepdims=True)] = 0
        weight = footprint.sum(axis=(1, 2))
        with np.errstate(invalid='ignore', divide='ignore'):
            row = (footprint * rows).sum(axis=(1, 2)) / weight
            col = (footprint * cols).sum(axis=(1, 2)) / weight
        loc = A_loc[first:first + chunk]
        center[first:first + chunk] = np.stack([loc[:, 0], loc[:, 1] + row, loc[:, 2] + col], axis=1)
    return center


if __name__ == '__main__':
    date, fish = sys.argv[1], sys.argv[2]
    rec = read_recording(CSV_PATH, date, fish)
    run_dir = run_dir_of(date, fish)

    start = time.time()
    cells = np.load(f'{run_dir}/cell_raw_dff_sparse.npz')
    center = compute_cell_center(cells['A'], cells['A_loc'])
    np.save(f'{run_dir}/cell_center.npy', center)
    log_stage(run_dir, 'cell_center', time.time() - start, f'{len(center)} cells, {int(np.isnan(center).any(axis=1).sum())} without a centre')

    start = time.time()
    volume_files = list_volume_files(run_dir + '/imaging')
    results = BlockResults.load(f'{run_dir}/block_results.npz')
    bad_block = np.load(f'{run_dir}/bad_block.npy')
    block_of_frame = np.clip(np.searchsorted(results.block_starts, np.arange(len(volume_files)), side='right') - 1, 0, len(bad_block) - 1)
    frames = [f for f in range(0, int(rec.drug_start_s * 2), SAMPLE_EVERY) if not bad_block[block_of_frame[f]]]
    y_ave, count = compute_y_ave(volume_files, results, np.array(frames), choose_n_workers(8))
    np.save(f'{run_dir}/Y_ave.npy', y_ave)
    log_stage(run_dir, 'Y_ave', time.time() - start, f'{len(frames)} frames before the drug (every {SAMPLE_EVERY}th), {y_ave.shape}')
