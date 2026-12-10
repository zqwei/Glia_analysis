"""Step 5-6: correct the frames slab by slab and segment the cells tile by tile.

A slab is a group of neighbouring z planes (for example 10). The cell segmentation works plane by plane
and tile by tile (64 x 64 pixels), so we never need all 81 planes of all frames at the same time.

For one slab:
  1. write_slab_chunk   : for a chunk of frames, read the planes of the slab from the raw files, move them
                          into the template space and save them as tiles (one file per plane and chunk)
  2. segment_tile       : for one tile, load all frames, find the cells on the good frames (old fish_proc
                          code), then compute the trace of each cell on all frames
  3. the slab files are deleted, the next slab starts
At the end, combine_tiles puts the results of all tiles together.
"""
import functools
import os
import time
import traceback

import h5py
import numpy as np

from fish_proc.wholeBrainDask.utils import baseline, compute_cell_raw_dff, demix_blocks

from apply import correct_slab_frame
from prep import FULL_SHAPE, PADDED_Y, TILE

N_TILES_Y = PADDED_Y // TILE            # 18
N_TILES_X = FULL_SHAPE[2] // TILE       # 32
FRAMES_PER_CHUNK = 50                   # frames that one worker corrects and writes at once

# result codes of segment_tile
OK, FEW_FRAMES, NO_CELLS, ERROR, ALREADY_DONE = 0, 1, 2, 3, 4


# ---- which tiles contain brain? ---------------------------------------------------------------
def brain_mask_from_template(template, percentile=40):
    """True for the brain pixels (xy) of the template: above the given percentile of the z-max image."""
    z_max = template.max(axis=0)
    return z_max > np.percentile(z_max, percentile)


def select_tiles(template, mask_ds, min_signal=10.0, min_brain_fraction=0.25):
    """Which tiles are segmented? Returns a bool array (n_planes, 18, 32).
    A tile needs some signal in the template plane (not just background) and some brain pixels."""
    n_planes = template.shape[0]
    padded = np.zeros((n_planes, N_TILES_Y * TILE // 4, N_TILES_X * TILE // 4), dtype=np.float32)
    padded[:, :template.shape[1]] = template                              # tiles are 16 x 16 pixels at 4x downsampling
    padded_mask = np.zeros(padded.shape[1:], dtype=bool)
    padded_mask[:mask_ds.shape[0]] = mask_ds
    signal = padded.reshape(n_planes, N_TILES_Y, 16, N_TILES_X, 16).mean(axis=(2, 4))
    brain_fraction = padded_mask.reshape(N_TILES_Y, 16, N_TILES_X, 16).mean(axis=(1, 3))
    return (signal >= min_signal) & (brain_fraction[None] >= min_brain_fraction)


def brain_mask_full_resolution(mask_ds):
    """The 286 x 512 mask as 1152 x 2048 pixels (the 8 padding rows are outside the brain)."""
    full = np.zeros((PADDED_Y, FULL_SHAPE[2]), dtype=bool)
    upsampled = np.kron(mask_ds, np.ones((4, 4), dtype=bool))
    full[:upsampled.shape[0]] = upsampled[:FULL_SHAPE[1]]
    return full


# ---- 1. correct the frames of a slab and save them as tiles --------------------------------
def make_frame_chunks(n_frames):
    """List of (chunk number, frames) with FRAMES_PER_CHUNK frames each (the last one can be shorter)."""
    starts = np.arange(0, n_frames, FRAMES_PER_CHUNK)
    return [(i, np.arange(s, min(s + FRAMES_PER_CHUNK, n_frames))) for i, s in enumerate(starts)]


def tile_file(slab_dir, plane, chunk):
    return f'{slab_dir}/z{plane:02d}_t{chunk:03d}.npy'


def write_slab_chunk(job, volume_files, params_per_frame, planes, slab_dir):
    """Correct FRAMES_PER_CHUNK frames for the planes of a slab and save them tile by tile.
    One file per plane: array (576 tiles, frames, 64, 64) float16, tile number = row * 32 + column."""
    chunk, frames = job
    if all(os.path.exists(tile_file(slab_dir, z, chunk)) for z in planes):
        return chunk
    data = np.empty((len(frames), len(planes), PADDED_Y, FULL_SHAPE[2]), dtype=np.float16)
    for i, frame in enumerate(frames):
        data[i] = correct_slab_frame(volume_files[frame], params_per_frame[frame], planes)
    for k, plane in enumerate(planes):
        tiles = data[:, k].reshape(len(frames), N_TILES_Y, TILE, N_TILES_X, TILE)
        tiles = tiles.transpose(1, 3, 0, 2, 4).reshape(N_TILES_Y * N_TILES_X, len(frames), TILE, TILE)
        np.save(tile_file(slab_dir, plane, chunk) + '.tmp.npy', tiles)
        os.replace(tile_file(slab_dir, plane, chunk) + '.tmp.npy', tile_file(slab_dir, plane, chunk))
    return chunk


def load_tile(slab_dir, plane, tile_number, n_chunks):
    """All frames of one tile: float32 array (frames, 64, 64), NaN where the tile was outside of the volume."""
    parts = [np.load(tile_file(slab_dir, plane, c), mmap_mode='r')[tile_number] for c in range(n_chunks)]
    return np.concatenate(parts, axis=0).astype(np.float32)


# ---- 2. find the cells of one tile -----------------------------------------------------------
@functools.lru_cache(maxsize=1)
def load_shared_inputs(run_dir):
    """Small arrays that every tile needs; loaded once per worker process."""
    valid_plane_frame = np.load(f'{run_dir}/valid_plane_frame.npy')       # (n_frames, n_planes) bool
    brain_mask = np.load(f'{run_dir}/brain_mask_full.npy')                # (1152, 2048) bool
    return valid_plane_frame, brain_mask


def segment_tile(job, run_dir, slab_dir, results_dir, n_chunks, baseline_window=600,
                 baseline_percentile=20, dt=3, min_good_frames=1500):
    """Cell segmentation of one tile (the old demix code), then the trace of every cell on all frames.

    1. good frames  = frames where the plane is usable (registration QC, coverage) and the tile is inside the volume
    2. detrend      = subtract a running 20th percentile (baseline_window frames), only for finding the cells
    3. cells        = old demix_blocks on every dt-th good frame
    4. traces       = least squares fit of the cell footprints to all frames that have the tile inside the volume;
                      NaN for the other frames
    Returns (plane, tile row, tile column, result code, number of cells, good frames, seconds).
    """
    plane, tile_row, tile_col = job
    start_time = time.time()
    block_id = (plane, tile_row, tile_col, 0)
    # the old code names its files 'period_Y_demix_block_' + '_<plane>_<row>_<column>_0' + '_rlt.h5' (two underscores)
    result_file = f'{results_dir}/cell_raw_dff/period_Y_demix_block__{plane}_{tile_row}_{tile_col}_0_rlt.h5'
    try:
        if os.path.exists(result_file):
            return (plane, tile_row, tile_col, ALREADY_DONE, 0, 0, time.time() - start_time)
        valid_plane_frame, brain_mask = load_shared_inputs(run_dir)
        rows = slice(tile_row * TILE, (tile_row + 1) * TILE)
        cols = slice(tile_col * TILE, (tile_col + 1) * TILE)
        tile_mask = brain_mask[rows, cols]

        frames = load_tile(slab_dir, plane, tile_row * N_TILES_X + tile_col, n_chunks)       # (T, 64, 64)
        real_pixels = np.ones((TILE, TILE), dtype=bool)                                    # the padding rows are not real
        real_rows = FULL_SHAPE[1] - tile_row * TILE
        if real_rows < TILE:
            real_pixels[max(real_rows, 0):] = False
        frames[:, ~real_pixels] = 0.0
        in_volume = ~np.isnan(frames[:, real_pixels]).any(axis=1)                          # (T,)
        good = valid_plane_frame[:len(frames), plane] & in_volume
        if good.sum() < min_good_frames:
            return (plane, tile_row, tile_col, FEW_FRAMES, 0, int(good.sum()), time.time() - start_time)

        # find the cells on the good frames
        good_series = np.transpose(frames[good], (1, 2, 0))                               # (64, 64, good frames)
        detrended = good_series - baseline(good_series, window=baseline_window,
                                           percentile=baseline_percentile, downsample=baseline_window // 40)
        detrended_max = detrended.max(axis=-1)
        block = detrended[:, :, ::dt][None].astype('float64')                              # (1, 64, 64, T/dt)
        mask_block = detrended_max[None, :, :, None].astype('float64')
        os.makedirs(f'{results_dir}/sup_demix_rlt', exist_ok=True)
        demix_blocks(block, mask_block, save_folder=results_dir, is_skip=True, block_id=block_id)

        # traces of the cells on all frames inside the volume
        os.makedirs(f'{results_dir}/cell_raw_dff', exist_ok=True)
        series_all = np.transpose(frames[in_volume], (1, 2, 0))[None].astype('float64')   # (1, 64, 64, frames in volume)
        compute_cell_raw_dff(series_all, tile_mask[None, :, :, None], save_root=results_dir, ext='', block_id=block_id)
        n_cells = 0
        if os.path.exists(result_file):
            n_cells = expand_traces_to_all_frames(result_file, in_volume)
        code = OK if n_cells > 0 else NO_CELLS
        return (plane, tile_row, tile_col, code, n_cells, int(good.sum()), time.time() - start_time)
    except Exception:
        with open(f'{results_dir}/errors.txt', 'a') as f:
            f.write(f'tile {plane} {tile_row} {tile_col}\n{traceback.format_exc()}\n')
        return (plane, tile_row, tile_col, ERROR, 0, 0, time.time() - start_time)


def expand_traces_to_all_frames(result_file, in_volume):
    """The traces were fitted on the frames inside the volume only. Rewrite them with one value per frame,
    NaN where the tile was outside of the volume. Returns the number of cells."""
    with h5py.File(result_file, 'r+') as f:
        for name in ('cell_F', 'cell_F_s'):
            if name not in f:
                continue
            fitted = f[name][()]
            full = np.full((fitted.shape[0], len(in_volume)), np.nan, dtype=np.float16)
            full[:, in_volume] = fitted
            del f[name]
            f.create_dataset(name, data=full)
        return f['cell_F'].shape[0]


# ---- 3. put the tiles together -----------------------------------------------------------------
def combine_tiles(results_dir, out_prefix, sparse_only=False):
    """Collect all cells of all tiles in two files, like the old cell_raw_dff.npz / cell_raw_dff_sparse.npz:
         A_loc  (cells, 3)        plane, first row, first column of the tile
         A      (cells, 64, 64)   footprint inside the tile (float16)
         F      (cells, frames)   trace (float16, NaN where the cell was outside of the volume)
    'sparse' keeps only the cells with more than 10 pixels inside the brain mask, footprints cut by the mask.
    sparse_only: write only the sparse file (the full one is not used later). Returns the number of cells of (all, sparse); None for a file not written."""
    files = sorted(os.listdir(f'{results_dir}/cell_raw_dff'))
    counts = [] if not sparse_only else [None]
    for suffix, a_name, f_name in ([('_sparse', 'A_s', 'cell_F_s')] if sparse_only else [('', 'A', 'cell_F'), ('_sparse', 'A_s', 'cell_F_s')]):
        locations, footprints, traces = [], [], []
        for name in files:
            with h5py.File(f'{results_dir}/cell_raw_dff/{name}', 'r') as f:
                if a_name not in f:
                    continue
                footprint = f[a_name][()]                                    # (64, 64, cells)
                trace = f[f_name][()]                                        # (cells, frames)
                for cell in range(footprint.shape[-1]):
                    if np.nansum(np.abs(trace[cell])) > 0:
                        locations.append(f['A_loc'][()])
                        footprints.append(footprint[:, :, cell].astype(np.float16))
                        traces.append(trace[cell])
        np.savez(f'{out_prefix}{"cell_raw_dff" + suffix}.npz', A_loc=np.array(locations).astype('int16'),
                 A=np.array(footprints), F=np.array(traces))
        counts.append(len(traces))
    return tuple(counts)
