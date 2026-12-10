"""cell_dff.npz, cell_center.npy and cell_in_brain.npy of one processed recording, in the format of the old pipeline.

    python cell_dff.py 20261027 fish01 [--in-brain]

cell_dff.npz   A (cells, 64, 64) float16, A_loc (cells, 3) int16, dFF (cells, frames) float16: only the kept cells.
               The recipe of DFF_visualization.py: cells with max F > 20; baseline = running 20th percentile over
               400 frames (downsample 10, NaN ignored); dFF = F / baseline - 1; cells with dFF max > 5, NaN, or baseline <= 0 are dropped.
               Frames in which the cell was outside of the imaged volume are NaN (the old data had none). F and dFF are not filled;
               the running percentile of the baseline ignores the NaN frames (nearest baseline value where a window has too few).
cell_center.npy       (kept cells, 3): z, y, x of the kept cells, the same rows as cell_dff.npz
cell_center_all.npy   (all cells, 3): the same for every cell of cell_raw_dff_sparse.npz (what summary_images.py makes)
cell_in_brain.npy     only with --in-brain (not made by default: all cells are kept, and the periods with a problem are masked
                      afterwards). (kept cells,) bool, the rule of DataProcessing/cell_in_brain_mask.py: the centre is inside
                      the volume and Y_ave there is above its 60th percentile, and the dFF row has no NaN.
"""
import os
import shutil
import sys
import time

import numpy as np

from baseline import baseline_ignoring_nan
from copy_recording import CSV_PATH, run_dir_of
from parallel import choose_n_workers, run_parallel
from prep import read_recording
from runlog import log_stage

CHUNK = 10000          # cells per task


def compute_dff(F, min_F=20, window=400, percentile=20, downsample=10, dff_max=5):
    """The recipe of DFF_visualization.py, with a baseline that ignores the frames in which the cell was not imaged (NaN).
    F and the dF/F are not filled: those frames are NaN in the result. Returns dF/F and the index (in F) of the kept cells."""
    with np.errstate(all='ignore'):
        keep = np.nanmax(F, axis=1) > min_F
        F = F[keep]
        base = baseline_ignoring_nan(F, window, percentile, downsample)
        dff = F / base - 1
        biggest = np.nanmax(dff, axis=1)
        ok = ~((biggest > dff_max) | np.isnan(biggest) | np.isnan(base).any(axis=1) | (base.min(axis=1) <= 0))
    return dff[ok].astype(np.float32), np.where(keep)[0][ok]


def dff_task(job, F_file, out_dir):
    first, stop = job
    out_file = f'{out_dir}/chunk_{first:07d}.npz'
    if os.path.exists(out_file):
        return first
    F = np.array(np.load(F_file, mmap_mode='r')[first:stop], dtype=np.float32)
    dff, kept = compute_dff(F)
    np.savez(out_file + '.tmp.npz', dFF=dff.astype(np.float16), kept=first + kept)
    os.replace(out_file + '.tmp.npz', out_file)
    return first


def in_brain(center, y_ave, dff):
    """The rule of cell_in_brain_mask.py."""
    brain_map = y_ave.astype('float')
    threshold = np.percentile(brain_map, 60)
    bz, by, bx = brain_map.squeeze().shape
    z, y, x = np.floor(center).astype('int').T
    inside = (y < by) & (z < bz) & (x < bx) & (z > 0) & (y > 0) & (x > 0)
    result = np.zeros(len(center), dtype=bool)
    where = np.where(inside)[0]
    result[where] = brain_map.squeeze()[z[where], y[where], x[where]] > threshold
    no_nan = np.array([~np.isnan(dff[i:i + 50000].astype(np.float32)).any(axis=1) for i in range(0, len(dff), 50000)], dtype=object)
    no_nan = np.concatenate(list(no_nan))
    return result & no_nan, threshold, int((~no_nan).sum())


if __name__ == '__main__':
    date, fish = sys.argv[1], sys.argv[2]
    rec = read_recording(CSV_PATH, date, fish)
    run_dir = run_dir_of(date, fish)

    start = time.time()
    cells = np.load(f'{run_dir}/cell_raw_dff_sparse.npz')
    F_file = f'{run_dir}/cell_F.npy'                       # F as a plain .npy so that every task reads only its cells
    if not os.path.exists(F_file):
        np.save(F_file, cells['F'])
    n_cells = np.load(F_file, mmap_mode='r').shape[0]
    out_dir = f'{run_dir}/dff_chunks'
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(first, min(first + CHUNK, n_cells)) for first in range(0, n_cells, CHUNK)]
    run_parallel(dff_task, jobs, choose_n_workers(10, max_workers=len(jobs)), description='dF/F', F_file=F_file, out_dir=out_dir)

    parts = [np.load(f'{out_dir}/chunk_{first:07d}.npz') for first, _ in jobs]
    kept = np.concatenate([p['kept'] for p in parts])
    dFF = np.concatenate([p['dFF'] for p in parts])
    A, A_loc = cells['A'][kept].astype(np.float16), cells['A_loc'][kept]
    np.savez(f'{run_dir}/cell_dff.npz', A=A, A_loc=A_loc, dFF=dFF)
    log_stage(run_dir, 'cell_dff', time.time() - start, f'{len(kept)} of {n_cells} cells kept, dFF {dFF.shape}')

    center_all = np.load(f'{run_dir}/cell_center_all.npy') if os.path.exists(f'{run_dir}/cell_center_all.npy') else np.load(f'{run_dir}/cell_center.npy')
    if len(center_all) != n_cells:
        raise ValueError('cell_center_all.npy does not have one row per cell of the sparse file')
    np.save(f'{run_dir}/cell_center_all.npy', center_all)
    center = center_all[kept]
    np.save(f'{run_dir}/cell_center.npy', center)
    if '--in-brain' in sys.argv:
        y_ave = np.load(f'{run_dir}/Y_ave.npy')
        cell_in_brain, threshold, n_nan = in_brain(center, y_ave, dFF)
        np.save(f'{run_dir}/cell_in_brain.npy', cell_in_brain)
        log_stage(run_dir, 'cell_in_brain', 0.0, f'{int(cell_in_brain.sum())} of {len(cell_in_brain)} kept cells in the brain (Y_ave 60th percentile {threshold:.2f}); '
                                               f'{n_nan} cells have a NaN frame')
