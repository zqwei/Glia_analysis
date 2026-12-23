"""Single-cell tests of the positive classes: does a cell really follow the pulses (ripple) and does it really ramp up (integration)?

For the trials of trial_selection.npz (swim-free trials, before and after the drug) every cell of the class gets three numbers
from the 66 frames of the trial (frame 25 = the green line, pulses ON at frames 26+4j and 27+4j, OFF at 28+4j and 29+4j, j = 0..9):
  ripple  size of the 0.5 Hz component (the pulse period is 4 frames = 2 s) of the 40 frames of the pulses after the linear trend is removed,
          measured in every trial as a complex number (size and phase, so a delayed response is not missed)
  ramp    slope of the 10 pulse-cycle means (frames 26 to 65, 4 frames = 2 s each), in dF/F per cycle
  gap     slope of the dF/F in the gap before the pulses (frames 20 to 25, no pulses yet)
Each number is averaged over the trials.
  ripple  is a fast signal (0.5 Hz): a Hotelling test over the trials (is the mean complex 0.5 Hz component different from 0?); the lag of the
          response behind the pulses is reported for the cells that pass
  ramp, gap  are slow: they are compared with a null made from the same cell: in every trial the window is moved by a random number of frames
             (0 to 65) of the continuous recording, so the cell keeps its slow fluctuations but loses the alignment to the pulses.
             p = fraction of the null draws that reach the real value (one sided, positive)
Benjamini-Hochberg false discovery rate 5 % within each class for the ripple and the ramp.

A cell passes the sensory test with a significant ripple. A cell passes the integration test with a significant ramp and a gap that is not
significantly rising (a rebound after the closed loop would already rise in the gap).
Random cells (not in a class) are tested the same way: they show how many cells pass by chance.

python positive_cell_tests.py 20261103 fish01
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from compute_motor_signal import dff_memmap
from prep import read_recording
from precompute_pre_drug import CSV_PATH

TRIAL_LEN = 66
N_DRAWS = 300                 # random shifts for the null
FDR = 0.05
GAP_ALPHA = 0.05              # the gap is "rising" when its p value is below this
N_RANDOM_CELLS = 3000
OUT_DIR = 'results/positive_cells'

ON = np.array([26 + 4 * j + k for j in range(10) for k in (0, 1)])
OFF = np.array([28 + 4 * j + k for j in range(10) for k in (0, 1)])
CYCLE = np.arange(10) - 4.5


def statistics(window_pulse, window_gap):
    """window_pulse (cells, trials, 40): frames 26 to 65, window_gap (cells, trials, 6): frames 20 to 25.
    Returns ripple per trial (cells, trials), ramp (cells,) and gap (cells,) averaged over the trials."""
    cycles = window_pulse.reshape(window_pulse.shape[0], window_pulse.shape[1], 10, 4)
    k = np.arange(40) - 19.5
    trend = (window_pulse * k).sum(axis=-1, keepdims=True) / (k ** 2).sum()
    detrended = window_pulse - window_pulse.mean(axis=-1, keepdims=True) - trend * k
    ripple_per_trial = (detrended * np.exp(-1j * np.pi / 2 * np.arange(40))).sum(axis=-1)     # complex, (cells, trials)
    cycle_means = cycles.mean(axis=-1)                                 # (cells, trials, 10)
    ramp = ((cycle_means * CYCLE).sum(axis=-1) / (CYCLE ** 2).sum()).mean(axis=1)
    frames = np.arange(6) - 2.5
    gap = ((window_gap * frames).sum(axis=-1) / (frames ** 2).sum()).mean(axis=1)
    return ripple_per_trial, ramp, gap


def real_statistics(dff, starts):
    index_pulse = np.array(starts)[:, None] + np.arange(26, 66)[None, :]
    index_gap = np.array(starts)[:, None] + np.arange(20, 26)[None, :]
    return statistics(dff[:, index_pulse], dff[:, index_gap])


def null_statistics(dff, starts, rng):
    n_frames = dff.shape[1]
    starts = np.array(starts)
    nulls = np.zeros((2, N_DRAWS, dff.shape[0]), dtype=np.float32)       # ramp, gap
    for draw in range(N_DRAWS):
        shift = rng.integers(0, 66, len(starts))
        shift = np.minimum(shift, n_frames - starts - 66)              # the window stays inside the recording
        moved = starts + shift
        index_pulse = moved[:, None] + np.arange(26, 66)[None, :]
        index_gap = moved[:, None] + np.arange(20, 26)[None, :]
        _, ramp, gap = statistics(dff[:, index_pulse], dff[:, index_gap])
        nulls[:, draw] = [ramp, gap]
    return nulls


def hotelling(complex_per_trial):
    """Is the mean of the complex numbers over the trials different from 0? complex_per_trial (cells, trials).
    Returns the p value and the lag of the response behind the pulses in frames (positive = later) for every cell."""
    n = complex_per_trial.shape[1]
    xy = np.stack([complex_per_trial.real, complex_per_trial.imag], axis=-1)      # (cells, trials, 2)
    mean = xy.mean(axis=1)
    centered = xy - mean[:, None, :]
    covariance = np.einsum('ctk,ctl->ckl', centered, centered) / (n - 1) + 1e-12 * np.eye(2)
    t2 = n * np.einsum('ck,ckl,cl->c', mean, np.linalg.inv(covariance), mean)
    p = stats.f.sf((n - 2) / (2 * (n - 1)) * t2, 2, n - 2)
    # the complex component of the pulses themselves: ON at frames 0 and 1 of the cycle
    stimulus = (np.exp(-1j * np.pi / 2 * np.array([0, 1]))).sum()
    phase = np.angle(complex_per_trial.mean(axis=1) / stimulus)                   # response phase relative to the pulses
    lag = -phase / (np.pi / 2)                                                    # frames, positive = response later than the pulses
    return p, lag


def p_values(real, nulls):
    """One sided p value of every cell: (1 + number of null draws that reach the real value) / (N_DRAWS + 1). real (cells,), nulls (draws, cells)."""
    return (1 + (nulls >= real[None, :]).sum(axis=0)) / (nulls.shape[0] + 1)


def benjamini_hochberg(p):
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(len(p))
    q[order] = ranked
    return q


def classes_of(save_dir):
    """Sensory positive and integration positive cells as in 04_sensory_response.ipynb (best tau, sign, 99th percentile of |rho_best|)."""
    pulse = np.load(f'{save_dir}/cell_dff_pre_drug_pulse_corr.npz')
    rho, tau = pulse['rho'], pulse['tau_s']
    ok = ~np.isnan(rho).any(axis=1)
    best = np.zeros(len(rho), dtype=int)
    best[ok] = np.argmax(np.abs(rho[ok]), axis=1)
    rho_best = np.where(ok, rho[np.arange(len(rho)), best], np.nan)
    threshold = np.nanpercentile(np.abs(rho_best), 99)
    strong = ok & (np.abs(rho_best) >= threshold) & (rho_best > 0)
    sensory = np.where(strong & (tau[best] <= 2))[0]
    integration = np.where(strong & (tau[best] >= 8))[0]
    return sensory, integration


def run(date, fish):
    rec = read_recording(CSV_PATH, date, fish)
    record = np.load(f'{rec.save_dir}/trial_selection.npz')
    groups = {'before': list(record['before_drug_trial_idx']), 'after': list(record['after_drug_trial_idx'])}
    sensory, integration = classes_of(rec.save_dir)
    memmap = dff_memmap(rec.save_dir)
    rng = np.random.default_rng(0)
    random_cells = np.sort(rng.choice(memmap.shape[0], N_RANDOM_CELLS, replace=False))
    sets = {'sensory positive': sensory, 'integration positive': integration, 'random cells': random_cells}
    print(f'{date} {fish}: sensory positive {len(sensory)} cells, integration positive {len(integration)} cells')

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), facecolor='white')
    results = {}
    for col, (group, starts) in enumerate(groups.items()):
        if len(starts) < 5:
            print(f'  {group}: only {len(starts)} trials, not tested')
            continue
        for name, cells in sets.items():
            data = memmap[cells].astype(np.float32)
            complete = ~np.isnan(data[:, np.array(starts)[:, None] + np.arange(TRIAL_LEN)[None, :]]).any(axis=(1, 2))
            cells_ok, data = cells[complete], data[complete]
            ripple_per_trial, ramp, gap = real_statistics(data, starts)
            nulls = null_statistics(data, starts, rng)                   # (2, draws, cells)
            p_ripple, lag_frames = hotelling(ripple_per_trial)
            p_ramp = p_values(ramp, nulls[0])
            p_gap = p_values(gap, nulls[1])
            real = np.array([np.abs(ripple_per_trial.mean(axis=1)), ramp, gap])
            p = np.array([p_ripple, p_ramp, p_gap])
            ripple_ok = benjamini_hochberg(p_ripple) < FDR
            ramp_ok = (benjamini_hochberg(p_ramp) < FDR) & (real[1] > 0)
            gap_not_rising = p_gap >= GAP_ALPHA
            lag_text = f', median lag {np.median(lag_frames[ripple_ok]) * 0.5:+.2f} s' if ripple_ok.sum() > 0 else ''
            results[(group, name)] = dict(lag_frames=lag_frames, cells=cells_ok, real=real, p=p, ripple_ok=ripple_ok, ramp_ok=ramp_ok, gap_not_rising=gap_not_rising, data=data, starts=starts)
            n = len(cells_ok)
            print(f'  {group:6s} ({len(starts)} trials) {name:21s} {n:5d} cells: ripple {ripple_ok.mean() * 100:5.1f} %, ramp {ramp_ok.mean() * 100:5.1f} %, '
                  f'gap not rising {gap_not_rising.mean() * 100:5.1f} %, ramp and gap {(ramp_ok & gap_not_rising).mean() * 100:5.1f} %, '
                  f'ramp and gap and ripple {(ramp_ok & gap_not_rising & ripple_ok).mean() * 100:5.1f} %{lag_text}')
        for row, (name, test) in enumerate([('sensory positive', 'ripple_ok'), ('integration positive', 'ramp_gap')]):
            if (group, name) not in results:
                continue
            r = results[(group, name)]
            passing = r['ripple_ok'] if test == 'ripple_ok' else (r['ramp_ok'] & r['gap_not_rising'])
            ax = axes[row, col]
            t = (np.arange(TRIAL_LEN) - 25) * 0.5
            for mask, color, label in [(np.ones(len(passing), dtype=bool), 'gray', f'all {len(passing)} cells'), (passing, 'tab:red', f'passing {passing.sum()} cells')]:
                if mask.sum() == 0:
                    continue
                trials = np.array([r['data'][mask][:, s:s + TRIAL_LEN].mean(axis=0) for s in r['starts']])
                trials = trials - trials[:, 14:20].mean(axis=1, keepdims=True)
                mean, sem = trials.mean(axis=0), trials.std(axis=0) / np.sqrt(len(trials))
                ax.plot(t, mean, color=color, label=label)
                ax.fill_between(t, mean - sem, mean + sem, color=color, alpha=0.25)
            ax.axvline(0, color='g', ls='--', lw=0.8)
            ax.axhline(0, color='gray', lw=0.5)
            ax.set_title(f'{name}, {group} the drug ({len(r["starts"])} trials)', fontsize=10)
            ax.set_xlabel('s from the green line')
            ax.set_ylabel('mean dF/F')
            ax.legend(fontsize=8, loc='upper right')
    fig.suptitle(f'{date} {fish}: cells that pass the single-cell test (red) and all cells of the class (gray)')
    fig.tight_layout()
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(f'{OUT_DIR}/single_cell_tests', exist_ok=True)
    fig.savefig(f'{OUT_DIR}/single_cell_tests/{date}_{fish}_positive_cells.png', dpi=120, facecolor='white')
    return results


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
