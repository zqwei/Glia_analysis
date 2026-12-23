"""Pulse positive cells of a revision fish: load, trial selection, average response, pulse amplitude.

Only numpy, scipy and matplotlib are needed. The processed data of a fish (cell_dff.npz, Y_ave.npy, KA_ephys.npz, ...) are in the
`save_dir` of Datalists/data_list_revision.csv (on /nrs, readable inside Janelia).

Use (see Jing_pulse_positive_cells.ipynb):
    import pulse_positive_cells as ppc
    fish = ppc.load_fish('20261027', 'fish01')
    cells = ppc.pulse_positive_cells(fish)
    ppc.plot_cells_on_brain(fish, cells)
    selection = ppc.select_trials(fish)
    ppc.plot_trial_selection(fish, selection)
    ppc.plot_average_response(fish, cells, selection)
    amplitudes = ppc.pulse_amplitudes(fish, cells)
    ppc.plot_pulse_amplitude(fish, cells, amplitudes)

A trial is 66 volumes at 2 Hz (33 s): frames 0-19 closed loop, 20-25 pause (no grating, gain 0), frame 25 = the green line, then 10 pulses of
the forward grating: pulse j is ON in frames 26 + 4j and 27 + 4j, OFF in frames 28 + 4j and 29 + 4j.
"""
import csv
import os
import zipfile
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

trapezoid = getattr(np, 'trapezoid', None) or np.trapz        # numpy 2 has trapezoid, older numpy trapz

DATA_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Datalists', 'data_list_revision.csv')

# ---- the structure of a trial --------------------------------------------------------------------------------
RATE_HZ = 2.0
TRIAL_LEN = 66                      # volumes of a trial
PULSE_START = 25                    # the green line: the last volume before the first pulse
FIRST_ON_FRAME = 26                 # first ON volume of the first pulse
CYCLE = 4                           # volumes of a pulse: 2 ON, 2 OFF

# ---- pulse positive cells --------------------------------------------------------------------------------------
SMALL_TAU_S = 2.0                   # pulse positive: the time constant of the filtered grating with the largest |correlation| is at most this ...
RHO_PERCENTILE = 99                 # ... and |correlation| is in the top (100 - this) % of the cells of the fish, with a positive sign

# ---- trial selection (frames of a trial) -----------------------------------------------------------------------
SWIM_CHECK_FIRST_FRAME = 21         # a trial is used if there is no swim volume from this frame ...
SWIM_CHECK_STOP_FRAME = 45          # ... to this frame (not included): 2 s before the green line to the end of the first 5 pulses
MAX_SWIM_VOLUMES = 0
BEFORE_S = 300                      # the period before the drug: the last 5 minutes before the drug start
AFTER_FROM_S, AFTER_TO_S = 300, 600 # the period after the drug: minute 5 to 10 after the drug off
HOLD_OUT_AFTER_DRUG_S = 300         # the drug application and this long after it are never used (the cells were found without these frames)
DRIFT_PAD_S = 60                    # trials within this long of a large z drift of the brain are not used
SWIM_MIN_TRIALS = 5                 # fewer used trials than this: the swim limit goes up (RELATIVE_SWIM_FISH) or the fewest-swims trials are used
SWIM_FALLBACK_N = 20
SWIM_SCALE_WINDOW_S = 300
SWIM_LIMITS = (None, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20)
# fish with a noisy swim channel or that swim in every trial: when fewer than SWIM_MIN_TRIALS trials pass, the SWIM_FALLBACK_N trials with the fewest swim volumes
SWIM_FALLBACK_FISH = {('20261202', 'fish00'), ('20261204', 'fish00'), ('20261204', 'fish01'), ('20261203', 'fish01')}
# fish for which the swim limit goes up in steps (a volume is swimming only if its power is above this fraction of the largest swim power within 300 s)
RELATIVE_SWIM_FISH = {('20261110', 'fish00'), ('20261111', 'fish00'), ('20261027', 'fish01'), ('20261028', 'fish00'), ('20261103', 'fish00'),
                      ('20261106', 'fish00'), ('20261107', 'fish00'), ('20261107', 'fish01'), ('20261108', 'fish01'), ('20261022', 'fish00'),
                      ('20261023', 'fish00'), ('20261025', 'fish01')}
# 20261022 fish00: the left channel is only a flat offset, only the right channel is used
SWIM_CHANNELS_OF_FISH = {('20261022', 'fish00'): ('right',)}

# ---- pulse amplitude ---------------------------------------------------------------------------------------------
N_PULSES = 5                        # the first pulses of every epoch
PULSE_SWIM_LIMIT = 0.10             # a swim above this fraction of the largest swim power within 300 s marks a pulse as 'large swim'
PRE_SWIM_FRAMES = 2                 # the swim check of a pulse starts this many volumes before its baseline volume
N_EPOCHS = 20                       # epochs before the drug (the last ones, from minute 10 on) and after the drug (the first ones, from minute 5 after the drug off)
EPOCHS_BEFORE_FROM_S = 600
EPOCHS_AFTER_FROM_S = 300


# ---- reading a fish -------------------------------------------------------------------------------------------------
def list_fish(data_list=DATA_LIST):
    """(date, fish, drug) of every fish of the data list that is analysed (not marked as excluded)."""
    with open(data_list, newline='') as f:
        return [(r['date'], r['fish'], r['drug']) for r in csv.DictReader(f) if r['excluded_fish'] != 'T']


def memmap_member(npz_path, name):
    """An uncompressed array of an npz file as a memory map: only the rows that are used are read from the disk."""
    info = zipfile.ZipFile(npz_path).getinfo(name + '.npy')
    with open(npz_path, 'rb') as f:
        f.seek(info.header_offset)
        header = f.read(30)
        f.seek(info.header_offset + 30 + int.from_bytes(header[26:28], 'little') + int.from_bytes(header[28:30], 'little'))
        version = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(f)
        offset = f.tell()
    return np.memmap(npz_path, dtype=dtype, mode='r', offset=offset, shape=shape, order='F' if fortran else 'C')


def large_z_drift(z_shift, block_seconds=2.5, max_deviation_um=10.0, smooth_seconds=50.0, margin_seconds=30.0):
    """Blocks in which the brain is far (> 10 um, smoothed over 50 s) from its median z position, extended by 30 s on each side."""
    window = int(smooth_seconds / block_seconds) // 2 * 2 + 1
    far = np.abs(median_filter(z_shift, size=window, mode='nearest') - np.median(z_shift)) > max_deviation_um
    margin = int(margin_seconds / block_seconds)
    return np.convolve(far.astype(float), np.ones(2 * margin + 1), mode='same') > 0


def load_fish(date, fish, data_list=DATA_LIST, save_dir=None):
    """Everything of one fish that the analysis needs. Attributes of the result:
    date, fish, drug, save_dir, drug_start_s, drug_end_s, n_frames, time_s
    dff            (cells, frames) dF/F as a memory map (NaN = not imaged); read rows with fish.dff[cells]
    forward, gain  stimulus of every volume (forward grating 2 / 0, gain 0.2 in closed loop and 0 otherwise)
    left_swim, right_swim   swim power above the detector threshold in every volume
    held           volumes that are never used: the drug application + 5 min, and the large z drifts of the brain
    skip           held + the volumes within 60 s of a large z drift: a trial must not touch them
    epoch_start    first volume of every trial of the recording
    """
    row = None
    with open(data_list, newline='') as f:
        for r in csv.DictReader(f):
            if r['date'] == date and r['fish'] == fish:
                row = r
    if row is None:
        raise ValueError(f'{date} {fish} is not in {data_list}')
    if save_dir is None:
        save_dir = row['save_dir']
    result = SimpleNamespace(date=date, fish=fish, drug=row['drug'], save_dir=save_dir,
                             drug_start_s=float(row['add_start']), drug_end_s=float(row['add_end']))

    result.dff = memmap_member(f'{save_dir}/cell_dff.npz', 'dFF')
    result.n_frames = result.dff.shape[1]
    result.time_s = np.arange(result.n_frames) / RATE_HZ

    # ephys: one value per imaging volume
    ephys = np.load(f'{save_dir}/KA_ephys.npz')
    trigger_sample = ephys['camera_trigger_sample']

    def one_value_per_volume(x):
        """The ephys has one volume more or less than the imaging at times: pad with zeros or cut."""
        n_missing = result.n_frames - x.shape[-1]
        if n_missing > 0:
            # the trigger of the first volume is missed when the first rising edge of the camera signal is a whole interval late
            at_start = trigger_sample[0] > 0.5 * np.median(np.diff(trigger_sample))
            print(f'ephys has {n_missing} volume(s) less than the imaging: padded with zeros at the {"start" if at_start else "end"}')
            return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(n_missing, 0) if at_start else (0, n_missing)])
        if n_missing < 0:
            print(f'ephys has {-n_missing} volume(s) more than the imaging: cut at the end')
            return x[..., :result.n_frames]
        return x

    stats = one_value_per_volume(ephys['channel_stats_frame'])           # (4, 13, volumes): mean, std, min, max of every channel
    result.gain = stats[0, 7]
    result.forward = stats[0, 11]
    result.left_swim = one_value_per_volume(ephys['lswim_frame'])
    result.right_swim = one_value_per_volume(ephys['rswim_frame'])
    result.swim_channels = SWIM_CHANNELS_OF_FISH.get((date, fish), ('left', 'right'))
    result.epoch_start = np.where((result.gain[:-1] == 0) & (result.gain[1:] > 0))[0] + 1

    # frames that are never used, and frames near a large z drift
    blocks = np.load(f'{save_dir}/block_results.npz')
    block_starts, z_shift = blocks['block_starts'], blocks['params'][:, 5]
    block_of_frame = np.clip(np.searchsorted(block_starts, np.arange(result.n_frames), side='right') - 1, 0, len(block_starts) - 1)
    z_drift_frame = large_z_drift(z_shift)[block_of_frame]
    in_drug = (result.time_s >= result.drug_start_s) & (result.time_s < result.drug_end_s + HOLD_OUT_AFTER_DRUG_S)
    result.held = in_drug | z_drift_frame
    n_pad = int(DRIFT_PAD_S * RATE_HZ)
    near_drift = np.convolve(z_drift_frame.astype(int), np.ones(2 * n_pad + 1), mode='same') > 0
    result.skip = result.held | near_drift
    result.z_drift_frame = z_drift_frame
    return result


def pulse_positive_cells(fish):
    """Cells whose dF/F follows the forward grating pulses (positive correlation, short time constant), from the precomputed
    Spearman correlations with the filtered grating before the drug (cell_dff_pre_drug_pulse_corr.npz, made by precompute_pre_drug.py).
    Returns the cell numbers (rows of cell_dff.npz, cell_center.npy) and prints how many there are."""
    file = np.load(f'{fish.save_dir}/cell_dff_pre_drug_pulse_corr.npz')
    rho_tau, tau_s = file['rho'], file['tau_s']                       # (cells, n_tau), time constants (s)
    has_corr = ~np.isnan(rho_tau[:, 0])
    best_index = np.zeros(len(rho_tau), dtype=int)
    best_index[has_corr] = np.argmax(np.abs(rho_tau[has_corr]), axis=1)
    best_tau = np.full(len(rho_tau), np.nan)
    best_tau[has_corr] = tau_s[best_index[has_corr]]
    rho_best = np.full(len(rho_tau), np.nan)
    rho_best[has_corr] = rho_tau[has_corr, best_index[has_corr]]
    rho_threshold = np.nanpercentile(np.abs(rho_best), RHO_PERCENTILE)
    positive = has_corr & (np.abs(rho_best) >= rho_threshold) & (best_tau <= SMALL_TAU_S) & (rho_best > 0)
    cells = np.where(positive)[0]
    print(f'{fish.date} {fish.fish}: {len(cells)} pulse positive cells of {len(rho_tau)} '
          f'(|rho| >= {rho_threshold:.3f}, best tau <= {SMALL_TAU_S} s, rho > 0)')
    return cells


# ---- 1. the cells on the brain --------------------------------------------------------------------------------------
def plot_cells_on_brain(fish, cells, max_cells=3000):
    """Top view (maximum over z) and side view (maximum over y) of the average brain Y_ave.npy with the cells (at most max_cells random ones)."""
    brain_map = np.load(f'{fish.save_dir}/Y_ave.npy', mmap_mode='r')[..., 0].astype(np.float32)     # (z, y, x)
    cell_locs = np.load(f'{fish.save_dir}/cell_center.npy')                                         # (cells, 3): z, y, x
    top_view = brain_map.max(axis=0).T                      # (x, y): the head (large x) is up
    side_view = brain_map.max(axis=1).T                     # (x, z)
    shown = cells
    if len(cells) > max_cells:
        shown = np.random.default_rng(0).choice(cells, max_cells, replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), gridspec_kw={'width_ratios': [1, 1.5]})
    axes[0].imshow(top_view, cmap='gray', vmax=np.percentile(top_view, 99.5), origin='lower')
    axes[0].scatter(cell_locs[shown, 1], cell_locs[shown, 2], s=3, color='tab:orange')
    axes[0].set_title('top view (max over z)')
    axes[1].imshow(side_view, cmap='gray', vmax=np.percentile(side_view, 99.5), aspect='auto', origin='lower')
    axes[1].scatter(cell_locs[shown, 0], cell_locs[shown, 2], s=3, color='tab:orange')
    axes[1].set_title('side view (max over y)')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'{fish.drug} {fish.date} {fish.fish}: {len(cells)} pulse positive cells ({len(shown)} drawn)')
    plt.tight_layout()
    plt.show()


# ---- 2. trial selection -----------------------------------------------------------------------------------------------
def swimming(swim_power, limit):
    """Volumes with swimming: any power above the detector threshold (limit None), or above a fraction of the largest swim power within 300 s."""
    if limit is None:
        return swim_power > 0
    largest_nearby = maximum_filter1d(swim_power, size=2 * int(SWIM_SCALE_WINDOW_S * RATE_HZ) + 1, mode='nearest')
    return swim_power > limit * largest_nearby


def swim_volumes(fish, limit):
    """Volumes with swimming in the swim channels of the fish (bool, one value per volume)."""
    volumes = np.zeros(fish.n_frames, dtype=bool)
    if 'left' in fish.swim_channels:
        volumes |= swimming(fish.left_swim, limit)
    if 'right' in fish.swim_channels:
        volumes |= swimming(fish.right_swim, limit)
    return volumes


def trials_of_period(fish, from_s, to_s, swim_volume, max_swim_volumes=MAX_SWIM_VOLUMES):
    """Trials that start between from_s and to_s and do not touch fish.skip.
    Returns all of them, the swim volumes of each of them in frames 21-44, and the ones that are used (at most max_swim_volumes)."""
    trials = []
    for start in fish.epoch_start:
        if start + TRIAL_LEN > fish.n_frames:
            continue
        if fish.skip[start:start + TRIAL_LEN].any():
            continue
        if start / RATE_HZ < from_s or start / RATE_HZ >= to_s:
            continue
        trials.append(int(start))
    swim_count = np.array([swim_volume[t + SWIM_CHECK_FIRST_FRAME:t + SWIM_CHECK_STOP_FRAME].sum() for t in trials], dtype=int)
    used = [t for t, count in zip(trials, swim_count) if count <= max_swim_volumes]
    return trials, swim_count, used


def fewest_swim_trials(trials, swim_count, n):
    """The n trials with the fewest swim volumes (ties: the earlier trial), in the order of the recording."""
    order = np.argsort(swim_count, kind='stable')[:n]
    return sorted(int(trials[k]) for k in order)


def select_trials(fish):
    """The trials of the 5 minutes before the drug and of minute 5 to 10 after the drug off, without a swim volume in frames 21-44.
    A fish with fewer than 5 such trials in a period: the swim limit goes up in steps (RELATIVE_SWIM_FISH) or the 20 trials with the fewest swims are used
    (SWIM_FALLBACK_FISH). Returns an object with, for 'before' and 'after': period_s, trials (all eligible), swim_count, used, swim_limit, fewest_swims."""
    key = (fish.date, fish.fish)
    limits = SWIM_LIMITS if key in RELATIVE_SWIM_FISH else (None,)
    periods = {'before': (fish.drug_start_s - BEFORE_S, fish.drug_start_s),
               'after': (fish.drug_end_s + AFTER_FROM_S, fish.drug_end_s + AFTER_TO_S)}
    selection = SimpleNamespace()
    for name, (from_s, to_s) in periods.items():
        for limit in limits:
            swim_volume = swim_volumes(fish, limit)
            trials, swim_count, used = trials_of_period(fish, from_s, to_s, swim_volume)
            if len(used) >= min(SWIM_MIN_TRIALS, len(trials)):
                break
        fewest = False
        if key in SWIM_FALLBACK_FISH and len(used) < SWIM_MIN_TRIALS:
            used = fewest_swim_trials(trials, swim_count, SWIM_FALLBACK_N)
            fewest = True
        setattr(selection, name, SimpleNamespace(period_s=(from_s, to_s), trials=trials, swim_count=swim_count, used=used,
                                                 swim_limit=limit, fewest_swims=fewest, swim_volume=swim_volume))
        label = f'swim limit {limit * 100:.1f} %' if limit is not None else 'swim limit 0 (any power above the detector threshold)'
        print(f'{name} the drug: {from_s:.0f} to {to_s:.0f} s, {len(trials)} trials, {len(used)} used ({label}' +
              (f', the {len(used)} trials with the fewest swims' if fewest else '') + ')')
    return selection


def plot_trial_selection(fish, selection, n_cells_for_mean=20000, seed=0):
    """Top: mean dF/F of the whole recording (random cells, smoothed over 10 s) with the periods of the analysis (the used trials), the drug and the
    held-out frames. Below: the swim volumes of all eligible trials of each period (one row per trial, in the order of the recording); a green bar
    marks the used trials. The dashed lines are the frames 21 and 44 of the swim check, the green line is frame 25."""
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(fish.dff.shape[0], min(n_cells_for_mean, fish.dff.shape[0]), replace=False))
    mean_dff = np.nanmean(fish.dff[sample].astype(np.float32), axis=0)
    n_smooth = int(10 * RATE_HZ)
    mean_dff_smooth = np.convolve(np.nan_to_num(mean_dff), np.ones(n_smooth) / n_smooth, mode='same')

    def shade(ax, frames, color, label, alpha):
        change = np.diff(np.r_[0, frames.astype(int), 0])
        for k, (a, b) in enumerate(zip(np.where(change == 1)[0], np.where(change == -1)[0])):
            ax.axvspan(a / RATE_HZ, b / RATE_HZ, color=color, alpha=alpha, label=label if k == 0 else None)

    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.2])
    ax = fig.add_subplot(grid[0, :])
    shade(ax, fish.z_drift_frame, 'gray', 'large z drift', 0.3)
    for name, color in [('before', 'tab:blue'), ('after', 'tab:red')]:
        used_frames = np.zeros(fish.n_frames, dtype=bool)
        for t in getattr(selection, name).used:
            used_frames[t:t + TRIAL_LEN] = True
        shade(ax, used_frames, color, f'used trials {name} the drug', 0.35)
    ax.axvspan(fish.drug_start_s, fish.drug_end_s, color='gold', alpha=0.6, label='drug application')
    ax.plot(fish.time_s, mean_dff_smooth, 'k', lw=0.8)
    ax.set_xlim(0, fish.time_s[-1])
    ax.set_xlabel('time (s)')
    ax.set_ylabel('mean dF/F')
    ax.legend(loc='upper left', fontsize=8, ncol=4)
    ax.set_title(f'{fish.drug} {fish.date} {fish.fish}')

    for column, (name, color) in enumerate([('before', 'tab:blue'), ('after', 'tab:red')]):
        part = getattr(selection, name)
        ax = fig.add_subplot(grid[1, column])
        if len(part.trials) == 0:
            ax.set_title(f'{name} the drug: no trial')
            continue
        raster = np.array([part.swim_volume[t:t + TRIAL_LEN] for t in part.trials])
        ax.imshow(raster, aspect='auto', cmap='gray_r', interpolation='nearest')
        for row, t in enumerate(part.trials):
            ax.plot([-2, -2], [row - 0.4, row + 0.4], color='tab:green' if t in part.used else 'lightgray', lw=4)
        ax.axvline(PULSE_START, color='g', ls='--', lw=0.8)
        ax.axvline(SWIM_CHECK_FIRST_FRAME, color='gray', ls=':')
        ax.axvline(SWIM_CHECK_STOP_FRAME - 1, color='gray', ls=':')
        ax.set_xlim(-3, TRIAL_LEN - 0.5)
        ax.set_yticks([])
        ax.set_xlabel('frame of the trial')
        ax.set_ylabel('eligible trials (recording order, top = first)')
        ax.set_title(f'{name} the drug: {len(part.used)} of {len(part.trials)} trials used (green bar)' +
                     ('\nfewest swims fallback' if part.fewest_swims else ''), color=color, fontsize=10)
    plt.tight_layout()
    plt.show()


# ---- 3. average response of the cells ---------------------------------------------------------------------------------------
def trial_average(fish, cells, trials):
    """Mean dF/F of the cells in every trial minus the mean of frames 23-25 of the trial: (trials, TRIAL_LEN)."""
    data = fish.dff[cells].astype(np.float32)
    means = []
    for start in trials:
        trial = data[:, start:start + TRIAL_LEN]
        baseline = np.nanmean(trial[:, PULSE_START - 2:PULSE_START + 1], axis=1, keepdims=True)
        means.append(np.nanmean(trial - baseline, axis=0))
    return np.array(means)


def plot_average_response(fish, cells, selection):
    """The stimulus, the swim power (left and right) and the mean dF/F of the cells in the used trials before (blue) and after (red) the drug.
    Band: s.e.m. over trials. Every trial is set to 0 at the green line (mean of frames 23-25)."""
    t = (np.arange(TRIAL_LEN) - PULSE_START) * 0.5
    groups = [('before', 'tab:blue', selection.before.used), ('after', 'tab:red', selection.after.used)]
    reference_trials = selection.before.used if len(selection.before.used) > 0 else selection.before.trials
    fig, axes = plt.subplots(4, 1, figsize=(7, 11), sharex=True)
    axes[0].plot(t, np.mean([fish.forward[s:s + TRIAL_LEN] for s in reference_trials], axis=0), 'k', label='forward grating')
    axes[0].plot(t, np.mean([fish.gain[s:s + TRIAL_LEN] for s in reference_trials], axis=0) * 10, 'b', label='gain x 10')
    axes[0].set_ylabel('stimulus')
    axes[0].legend(fontsize=7)
    for ax, swim, channel in [(axes[1], fish.left_swim, 'left'), (axes[2], fish.right_swim, 'right')]:
        for name, color, used in groups:
            if len(used) == 0:
                continue
            swim_trials = np.array([swim[s:s + TRIAL_LEN] for s in used], dtype=np.float32)
            mean = swim_trials.mean(axis=0)
            sem = swim_trials.std(axis=0) / np.sqrt(len(used))
            ax.plot(t, mean, color=color, label=f'{name} the drug ({len(used)} trials)')
            ax.fill_between(t, mean - sem, mean + sem, color=color, alpha=0.3)
        ax.set_ylabel(f'swim power, {channel}\n(x 10000)')
        ax.legend(fontsize=7)
    for name, color, used in groups:
        if len(used) == 0:
            continue
        trial_means = trial_average(fish, cells, used)
        mean = trial_means.mean(axis=0)
        sem = trial_means.std(axis=0) / np.sqrt(len(used))
        axes[3].plot(t, mean, color=color, label=f'{name} the drug ({len(used)} trials)')
        axes[3].fill_between(t, mean - sem, mean + sem, color=color, alpha=0.3)
    axes[3].axhline(0, color='gray', lw=0.5)
    axes[3].set_ylabel(f'{len(cells)} pulse positive cells\nmean dF/F')
    axes[3].legend(fontsize=7)
    axes[3].set_xlabel('s from the green line (the start of the pulses)')
    for ax in axes:
        ax.axvline(0, color='g', ls='--', lw=0.8)
    fig.suptitle(f'{fish.drug} {fish.date} {fish.fish}')
    plt.tight_layout()
    plt.show()


# ---- 4. pulse amplitude ---------------------------------------------------------------------------------------------------------
def pulse_window_start(j):
    """First frame of the window of pulse j (0, 1, ...): the baseline frame, one volume before the first ON volume."""
    return FIRST_ON_FRAME - 1 + CYCLE * j


def pulse_amplitude(trace, j):
    """Trapezoid integral (dF/F * s) of trace - trace[baseline frame] over the baseline frame, 2 ON frames and 2 OFF frames of pulse j."""
    start = pulse_window_start(j)
    y = trace[start:start + CYCLE + 1] - trace[start]
    return trapezoid(y) / RATE_HZ


# a known trace: 1 above the baseline in the 2 ON frames (27, 28) is 1.0 dF/F * s at 2 Hz, and an offset does not matter
_test_trace = np.zeros(TRIAL_LEN)
_test_trace[27:29] = 1.0
assert abs(pulse_amplitude(_test_trace, 0) - 1.0) < 1e-9
assert abs(pulse_amplitude(_test_trace + 5.0, 0) - 1.0) < 1e-9


def pulse_amplitudes(fish, cells):
    """Amplitude of each of the first 5 pulses of 20 epochs (trials) before the drug (the last ones) and 20 after (the first ones from 5 minutes after
    the drug off). Epochs touching a held-out period or a large z drift are skipped; no swim selection, swims are marked per pulse instead.
    Returns an object with epoch_start, is_after, epoch_minutes (from the drug start / the drug off), trace (the mean dF/F of the cells in every epoch),
    amplitude (epochs, pulses), large_swim, small_swim (bool, same shape) and epoch_amplitude (mean of the 5 pulses of an epoch)."""
    any_swim = swim_volumes(fish, None)
    large_swim_volume = swim_volumes(fish, PULSE_SWIM_LIMIT)
    never = np.zeros(fish.n_frames, dtype=bool)
    before_all = trials_of_period(fish, EPOCHS_BEFORE_FROM_S, fish.drug_start_s, never, max_swim_volumes=10 ** 6)[0]
    after_all = trials_of_period(fish, fish.drug_end_s + EPOCHS_AFTER_FROM_S, fish.n_frames / RATE_HZ, never, max_swim_volumes=10 ** 6)[0]
    epochs_before, epochs_after = before_all[-N_EPOCHS:], after_all[:N_EPOCHS]
    epochs = epochs_before + epochs_after
    is_after = np.array([False] * len(epochs_before) + [True] * len(epochs_after))
    epoch_minutes = np.array([(t / RATE_HZ - fish.drug_start_s) / 60 for t in epochs_before] +
                             [(t / RATE_HZ - fish.drug_end_s) / 60 for t in epochs_after])
    data = fish.dff[cells].astype(np.float32)
    trace = np.full((len(epochs), TRIAL_LEN), np.nan)
    amplitude = np.full((len(epochs), N_PULSES), np.nan)
    large_swim = np.zeros((len(epochs), N_PULSES), dtype=bool)
    small_swim = np.zeros((len(epochs), N_PULSES), dtype=bool)
    for k, start in enumerate(epochs):
        trace[k] = np.nanmean(data[:, start:start + TRIAL_LEN], axis=0)
        for j in range(N_PULSES):
            w0 = start + pulse_window_start(j)
            amplitude[k, j] = pulse_amplitude(trace[k], j)
            check = slice(w0 - PRE_SWIM_FRAMES, w0 + CYCLE + 1)
            large_swim[k, j] = large_swim_volume[check].any()
            small_swim[k, j] = any_swim[check].any() and not large_swim[k, j]
    print(f'{len(epochs_before)} epochs before and {len(epochs_after)} after the drug; pulses with a large swim: {large_swim.sum()} of {large_swim.size}, '
          f'with only a small swim: {small_swim.sum()}')
    return SimpleNamespace(epoch_start=np.array(epochs), is_after=is_after, epoch_minutes=epoch_minutes, trace=trace, amplitude=amplitude,
                           large_swim=large_swim, small_swim=small_swim, epoch_amplitude=np.nanmean(amplitude, axis=1))


def plot_pulse_amplitude(fish, cells, amplitudes):
    """Left: amplitude of every pulse (small dots; hollow circle = small swim, hollow square = large swim in the pulse) and of every epoch (big dot,
    the mean of the 5 pulses, whatever swims they have), before (blue) and after (red) the drug. Right: mean trace of the epochs (band: s.e.m.)
    with the windows of the 5 pulses shaded."""
    a = amplitudes
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    ax = axes[0]
    pale = np.where(a.is_after, 'salmon', 'lightsteelblue')
    edge = np.where(a.is_after, 'salmon', 'steelblue')
    for j in range(N_PULSES):
        clean = ~a.small_swim[:, j] & ~a.large_swim[:, j]
        ax.scatter(a.epoch_minutes[clean], a.amplitude[clean, j], s=6, color=pale[clean], zorder=1)
        ax.scatter(a.epoch_minutes[a.small_swim[:, j]], a.amplitude[a.small_swim[:, j], j], s=14, facecolors='none',
                   edgecolors=edge[a.small_swim[:, j]], linewidths=0.8, zorder=1)
        ax.scatter(a.epoch_minutes[a.large_swim[:, j]], a.amplitude[a.large_swim[:, j], j], s=14, marker='s', facecolors='none',
                   edgecolors=edge[a.large_swim[:, j]], linewidths=0.8, zorder=1)
    ax.scatter([], [], s=6, color='gray', label='pulse without swims')
    ax.scatter([], [], s=14, facecolors='none', edgecolors='gray', label='pulse with small swims')
    ax.scatter([], [], s=14, marker='s', facecolors='none', edgecolors='gray', label='pulse with large swims')
    ax.scatter(a.epoch_minutes[~a.is_after], a.epoch_amplitude[~a.is_after], s=40, color='tab:blue', zorder=3, label='before the drug (epoch mean)')
    ax.scatter(a.epoch_minutes[a.is_after], a.epoch_amplitude[a.is_after], s=40, color='tab:red', zorder=3, label='after the drug (epoch mean)')
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_xlabel('minutes from the drug start (before) / from the drug off (after)')
    ax.set_ylabel('pulse amplitude (dF/F * s)')
    low, high = np.nanpercentile(a.amplitude, [0.5, 99.5])
    ax.set_ylim(low - 0.1 * (high - low), high + 0.1 * (high - low))
    ax.set_title(f'{fish.drug} {fish.date} {fish.fish}: {len(cells)} pulse positive cells')
    ax.legend(fontsize=7)
    ax = axes[1]
    t = (np.arange(TRIAL_LEN) - PULSE_START) * 0.5
    for side, color, name in [(~a.is_after, 'tab:blue', 'before the drug'), (a.is_after, 'tab:red', 'after the drug')]:
        traces = a.trace[side] - a.trace[side][:, [PULSE_START]]
        mean = np.nanmean(traces, axis=0)
        sem = np.nanstd(traces, axis=0) / np.sqrt(np.sum(~np.isnan(traces), axis=0))
        ax.plot(t, mean, color=color, label=f'{name} ({traces.shape[0]} epochs)')
        ax.fill_between(t, mean - sem, mean + sem, color=color, alpha=0.25)
    for j in range(N_PULSES):
        w0 = pulse_window_start(j)
        ax.axvspan((w0 - PULSE_START) * 0.5, (w0 + CYCLE - PULSE_START) * 0.5, color='gray', alpha=0.12 if j % 2 == 0 else 0.06)
    ax.set_xlim(-3, 12)
    ax.set_xlabel('s from the green line')
    ax.set_ylabel('mean dF/F of the cells (minus frame 25)')
    ax.set_title('mean of the epochs (band: s.e.m.), shaded: the windows of the first 5 pulses', fontsize=9)
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.show()
