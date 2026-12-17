"""DRAFT, not run on the data yet. Three summaries of every cell for the time before the drug, saved next to cell_dff.npz (save_dir of the data list):

cell_dff_pre_drug_std.npz         dff_std (cells,)             std of the dF/F in the pre-drug frames: a noisy cell has a large std
cell_dff_pre_drug_pulse_corr.npz  rho (cells, n_tau), tau_s    Spearman correlation of the dF/F with the forward grating, filtered with exp(-t / tau)
                                                               for every tau of tau_s (the calcium filter of 04_sensory_response.ipynb)
cell_dff_pre_drug_motor_corr.npz  rho (cells, 2)               Spearman correlation with the swim power (lswim_frame, rswim_frame), filtered with tau = 4 s;
                                                               NaN for a channel without any swim signal (has_signal tells which)

The rows are the cells of cell_dff.npz (the same order as dFF, A_loc and cell_center.npy).
Pre-drug frames: from 600 s (the first 10 minutes are skipped) to the drug start, without the held-out frames.
The pulse correlation uses only the frames with gain 0 (open loop); the motor correlation uses all pre-drug frames.

python precompute_pre_drug.py 20261107 fish01 [--out DIR]    one recording (--out: write to DIR/<date>_<fish>/ instead of save_dir, for tests)
python precompute_pre_drug.py --all [--workers 8]            every recording of the data list that has a cell_dff.npz, in parallel
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.stats import rankdata

from prep import read_recording

CSV_PATH = '/groups/ahrens/home/weiz/Projects/Glia_analysis/Datalists/data_list_revision.csv'
RATE_HZ = 2.0
SKIP_FIRST_S = 600                        # the first 10 minutes are not used
TAU_S = np.arange(0.5, 32.5, 0.5)         # time constants of the calcium filter for the grating (s)
MOTOR_TAU_S = 4.0                         # time constant for the swim power (s)
KERNEL_TAUS = 3                           # the filter is cut after this many time constants
CHUNK = 2000                              # cells per step


def ephys_per_volume(save_dir, n_frames):
    """Gain (ch7), forward grating (ch11), lswim_frame and rswim_frame of KA_ephys.npz, one value per imaging volume.
    Fewer volumes than the imaging: zeros are added at the start when the first trigger was missed, otherwise at the end.
    More volumes (20261110 fish00: triggers after the end of the imaging): cut at the end."""
    ka = np.load(f'{save_dir}/KA_ephys.npz')
    trigger_sample = ka['camera_trigger_sample']
    at_start = trigger_sample[0] > 0.5 * np.median(np.diff(trigger_sample))

    def fit(x):
        n_missing = n_frames - x.shape[-1]
        if n_missing > 0:
            return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(n_missing, 0) if at_start else (0, n_missing)])
        return x[..., :n_frames]

    stats = fit(ka['channel_stats_frame'])
    return stats[0, 7], stats[0, 11], fit(ka['lswim_frame']), fit(ka['rswim_frame'])


def calcium_filter(x, tau_s):
    """Causal convolution of x with exp(-t / tau), cut after KERNEL_TAUS time constants (output[i] uses x[i], x[i-1], ... only)."""
    n_taps = int(KERNEL_TAUS * tau_s * RATE_HZ) + 1
    kernel = np.exp(-(np.arange(n_taps) / RATE_HZ) / tau_s)
    return np.convolve(x, kernel, mode='full')[:len(x)]


def spearman_matrix(dff_used, regressors_used):
    """dff_used (cells, frames) without NaN, regressors_used (frames, n_regressors) -> (cells, n_regressors). Spearman = Pearson of the ranks."""
    ranked = rankdata(dff_used, axis=1)
    ranked -= ranked.mean(axis=1, keepdims=True)
    ranked_regressors = np.apply_along_axis(rankdata, 0, regressors_used)
    ranked_regressors -= ranked_regressors.mean(axis=0)
    ranked_regressors /= np.linalg.norm(ranked_regressors, axis=0) + 1e-12
    return (ranked @ ranked_regressors) / (np.linalg.norm(ranked, axis=1, keepdims=True) + 1e-12)


def correlate(dff, frames, regressors):
    """Spearman correlation of every cell with every regressor in the given frames. A cell with a NaN among these frames gets NaN."""
    rho = np.full((dff.shape[0], regressors.shape[1]), np.nan, dtype=np.float32)
    for first in range(0, dff.shape[0], CHUNK):
        chunk = dff[first:first + CHUNK][:, frames].astype(np.float32)
        complete = ~np.isnan(chunk).any(axis=1)
        rho[first + np.where(complete)[0]] = spearman_matrix(chunk[complete], regressors[frames])
    return rho


def precompute(date, fish, out_dir=None):
    rec = read_recording(CSV_PATH, date, fish)
    out_dir = rec.save_dir if out_dir is None else os.path.join(out_dir, f'{date}_{fish}')
    os.makedirs(out_dir, exist_ok=True)
    dff = np.load(f'{rec.save_dir}/cell_dff.npz')['dFF']                                  # (cells, frames) float16, NaN = not imaged
    n_cells, n_frames = dff.shape
    time_s = np.arange(n_frames) / RATE_HZ
    held = np.load(f'{rec.save_dir}/held_out_frames.npy')                                 # the drug period (+ 5 min) and the large z drifts
    pre_drug = (time_s >= SKIP_FIRST_S) & (time_s < rec.drug_start_s) & ~held
    gain, forward, lswim, rswim = ephys_per_volume(rec.save_dir, n_frames)

    # 1. std of the dF/F (NaN frames are ignored)
    dff_std = np.full(n_cells, np.nan, dtype=np.float32)
    for first in range(0, n_cells, CHUNK):
        dff_std[first:first + CHUNK] = np.nanstd(dff[first:first + CHUNK][:, pre_drug].astype(np.float32), axis=1)
    np.savez(f'{out_dir}/cell_dff_pre_drug_std.npz', dff_std=dff_std, n_frames_used=int(pre_drug.sum()))

    # 2. forward grating filtered with every tau, only the frames with gain 0
    open_loop = gain < 0.05
    drive = np.where(open_loop, forward, 0.0)
    regressors = np.stack([calcium_filter(drive, tau) for tau in TAU_S], axis=1)           # (frames, n_tau)
    rho_pulse = correlate(dff, pre_drug & open_loop, regressors)
    np.savez(f'{out_dir}/cell_dff_pre_drug_pulse_corr.npz', rho=rho_pulse, tau_s=TAU_S, n_frames_used=int((pre_drug & open_loop).sum()))

    # 3. swim power of every channel filtered with tau = 4 s, all pre-drug frames; a channel without any swim signal stays NaN
    swims = np.stack([lswim, rswim], axis=1)                                               # (frames, 2): left, right
    has_signal = (swims[pre_drug] > 0).any(axis=0)
    rho_motor = np.full((n_cells, 2), np.nan, dtype=np.float32)
    if has_signal.any():
        motor = np.stack([calcium_filter(swims[:, k], MOTOR_TAU_S) for k in np.where(has_signal)[0]], axis=1)
        rho_motor[:, has_signal] = correlate(dff, pre_drug, motor)
    np.savez(f'{out_dir}/cell_dff_pre_drug_motor_corr.npz', rho=rho_motor, channel_names=np.array(['left', 'right']), has_signal=has_signal,
             tau_s=MOTOR_TAU_S, n_frames_used=int(pre_drug.sum()))
    return (f'{date} {fish}: {n_cells} cells; frames {pre_drug.sum()} (std, motor), {(pre_drug & open_loop).sum()} open loop (pulse); '
            f'cells without a pulse correlation {np.isnan(rho_pulse[:, 0]).mean() * 100:.1f} %, swim signal left/right {has_signal.tolist()}')


def run_one(job):
    date, fish, out_dir = job
    return precompute(date, fish, out_dir)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:]]
    out_dir = args[args.index('--out') + 1] if '--out' in args else None
    n_workers = int(args[args.index('--workers') + 1]) if '--workers' in args else 8
    if '--all' in args:
        with open(CSV_PATH, newline='') as f:
            todo = [(r['date'], r['fish'], out_dir) for r in csv.DictReader(f) if os.path.exists(os.path.join(r['save_dir'], 'cell_dff.npz'))]
        # one recording per worker (about 15 to 25 GB of memory each because dFF is read as a whole); one thread per worker
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[name] = '1'
        with ProcessPoolExecutor(n_workers, mp_context=get_context('spawn')) as pool:
            for line in pool.map(run_one, todo):
                print(line, flush=True)
    else:
        print(precompute(args[0], args[1], out_dir))
