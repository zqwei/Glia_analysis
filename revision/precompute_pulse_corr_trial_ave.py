"""Correlation of every cell with the pulses, from the TRIAL AVERAGE of the selected swim-free trials before the drug.

Saved next to cell_dff.npz in the save_dir of the data list:
cell_dff_pre_drug_pulse_corr_trial_ave.npz
    rho         (cells, n_tau)  Spearman correlation of the trial average (frames FIRST_FRAME to LAST_FRAME of the trial) with the pulses filtered with exp(-t / tau)
    tau_s       (n_tau,)        the time constants (s), the same grid as cell_dff_pre_drug_pulse_corr.npz
    trial_idx   (n_trials,)     first volume of every trial that was averaged (before_drug_trial_idx of trial_selection.npz)
    window      (2,)            first and last frame of the trial that were fitted
    n_trials
The rows are the cells of cell_dff.npz (the same order as dFF and cell_dff_pre_drug_pulse_corr.npz). NaN for a cell that is not imaged in these trials.

Logic
 1. Trials: before_drug_trial_idx of trial_selection.npz.
 2. Response of a cell: its dF/F averaged over these trials, frames 20-45 of the trial (the gap and the first 5 pulses).
 3. Regressors: the pulses of these frames (the same in every trial, the first trial is taken) filtered with exp(-t / tau) for every tau, starting at 0.
 4. rho(cell, tau) = Spearman correlation of the response with the regressor, every tau on its own.

python precompute_pulse_corr_trial_ave.py 20261111 fish00
python precompute_pulse_corr_trial_ave.py --all [--workers 6]
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.stats import rankdata

from compute_motor_signal import dff_memmap
from prep import read_recording
from precompute_pre_drug import CSV_PATH, calcium_filter, ephys_per_volume

FIRST_FRAME = 20            # frames of the trial that are fitted
LAST_FRAME = 45
TRIAL_LEN = 66
TAUS = np.arange(0.5, 32.5, 0.5)      # seconds
MIN_TRIALS = 5
CHUNK = 20000               # cells read at once


def process(date, fish):
    rec = read_recording(CSV_PATH, date, fish)
    record = np.load(f'{rec.save_dir}/trial_selection.npz')
    starts = np.array(record['before_drug_trial_idx'])
    if len(starts) < MIN_TRIALS:
        return f'{date} {fish}: only {len(starts)} trials, not computed'
    dff = dff_memmap(rec.save_dir)                                 # (cells, frames)
    n_cells, n_frames = dff.shape
    window = np.arange(FIRST_FRAME, LAST_FRAME + 1)

    # regressors: the pulses of the window filtered with every tau, as ranks (Spearman)
    gain, forward, _, _ = ephys_per_volume(rec.save_dir, n_frames)
    pulses = forward[starts[0] + window]
    regressors = np.stack([calcium_filter(pulses, tau) for tau in TAUS], axis=1)      # (frames of the window, taus)
    regressors = rankdata(regressors, axis=0)
    regressors = (regressors - regressors.mean(axis=0)) / regressors.std(axis=0)

    rho = np.zeros((n_cells, len(TAUS)), dtype=np.float32)
    for first in range(0, n_cells, CHUNK):
        chunk = dff[first:first + CHUNK].astype(np.float32)
        average = np.mean([chunk[:, s + window] for s in starts], axis=0)             # (cells, frames of the window)
        response = rankdata(average, axis=1)
        response = response - response.mean(axis=1, keepdims=True)
        response = response / (response.std(axis=1, keepdims=True) + 1e-9)
        rho[first:first + CHUNK] = response @ regressors / len(window)
        rho[first:first + CHUNK][np.isnan(average).any(axis=1)] = np.nan             # a cell that is not imaged in these trials

    np.savez(f'{rec.save_dir}/cell_dff_pre_drug_pulse_corr_trial_ave.npz', rho=rho, tau_s=TAUS, trial_idx=starts,
             window=np.array([FIRST_FRAME, LAST_FRAME]), n_trials=len(starts))
    valid = ~np.isnan(rho).any(axis=1)
    best = rho[valid].max(axis=1)
    counts = ', '.join(f'>{c}: {int((best > c).sum())}' for c in (0.6, 0.7, 0.8))
    return f'{date} {fish}: {len(starts)} trials, {valid.sum()} cells with a value; cells with the best rho {counts}'


def run_one(job):
    return process(*job)


if __name__ == '__main__':
    arguments = sys.argv[1:]
    if '--all' in arguments:
        n_workers = int(arguments[arguments.index('--workers') + 1]) if '--workers' in arguments else 6
        with open(CSV_PATH, newline='', encoding='utf-8-sig') as f:
            rows = [r for r in csv.DictReader(f) if r['excluded_fish'] != 'T' and os.path.exists(os.path.join(r['save_dir'], 'trial_selection.npz'))]
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[name] = '2'
        with ProcessPoolExecutor(n_workers, mp_context=get_context('spawn')) as pool:
            for line in pool.map(run_one, [(r['date'], r['fish']) for r in rows]):
                print(line, flush=True)
    else:
        print(process(arguments[0], arguments[1]))
