"""Brain signal of the swimming: the mean activity of the cells that follow the swim power best.

For every recording and for each ephys channel (left, right):
  1. the swim vigor (lswim_frame, rswim_frame of KA_ephys.npz) is filtered with exp(-t / MOTOR_TAU_S) and divided by its
     99th percentile (not the maximum: a few giant events would set the maximum)
  2. only the pre-drug frames where this regressor is at least MIN_REGRESSOR (1 % of that) are used: the long blank periods
     without swimming would dominate the correlation
  3. Spearman correlation of every cell with the regressor in these frames; the cells of the top TOP_PERCENT (positive only) are taken
  4. each of these cells is z-scored with its pre-drug frames and the z-scored traces are averaged (NaN = not imaged is ignored)

Saved next to cell_dff.npz in the save_dir of the data list:
  neuron_dff_motor_signal.npy   (2, frames) float32   row 0 = left channel, row 1 = right channel; NaN for a channel without swim signal
  neuron_dff_motor_cells.npz    cells_left, cells_right (row numbers of cell_dff.npz), rho_cut (2,), top_percent,
                                rho (cells, 2) correlation in the swimming frames, n_frames_used (2,)

The cells are chosen with all pre-drug frames: a test of a swim threshold with this signal must choose its cells on other frames.

python compute_motor_signal.py 20261106 fish00      one recording
python compute_motor_signal.py --all                every recording of the data list
"""
import csv
import sys
import zipfile

import numpy as np

from prep import read_recording
from precompute_pre_drug import CSV_PATH, SKIP_FIRST_S, MOTOR_TAU_S, calcium_filter, correlate, ephys_per_volume

TOP_PERCENT = 2        # the cells of this top percentage of the correlation (positive only) of each channel are averaged
MIN_CELLS = 50
MIN_REGRESSOR = 0.01   # frames with the filtered vigor below this fraction of its 99th percentile are not used
MIN_SWIM_VOLUMES = 20  # a channel with fewer pre-drug volumes with vigor has no motor signal


def dff_memmap(save_dir):
    """dFF of the uncompressed cell_dff.npz as a memory map: only the rows we use are read."""
    path = f'{save_dir}/cell_dff.npz'
    info = zipfile.ZipFile(path).getinfo('dFF.npy')
    with open(path, 'rb') as f:
        f.seek(info.header_offset)
        header = f.read(30)
        name_length = int.from_bytes(header[26:28], 'little')
        extra_length = int.from_bytes(header[28:30], 'little')
        f.seek(info.header_offset + 30 + name_length + extra_length)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape)


def motor_signal(date, fish):
    rec = read_recording(CSV_PATH, date, fish)
    dff = dff_memmap(rec.save_dir)
    n_cells, n_frames = dff.shape
    time_s = np.arange(n_frames) / 2.0
    held = np.load(f'{rec.save_dir}/held_out_frames.npy')
    pre_drug = (time_s >= SKIP_FIRST_S) & (time_s < rec.drug_start_s) & ~held
    _, _, lswim, rswim = ephys_per_volume(rec.save_dir, n_frames)
    vigor = [lswim, rswim]

    signal = np.full((2, n_frames), np.nan, dtype=np.float32)
    chosen = [np.array([], dtype=int), np.array([], dtype=int)]
    rho_cut = np.full(2, np.nan)
    rho = np.full((n_cells, 2), np.nan, dtype=np.float32)
    n_used = np.zeros(2, dtype=int)
    for channel in range(2):
        if (vigor[channel][pre_drug] > 0).sum() < MIN_SWIM_VOLUMES:
            continue
        regressor = calcium_filter(vigor[channel], MOTOR_TAU_S)
        reference = regressor[pre_drug]
        regressor = regressor / np.percentile(reference[reference > 0], 99)
        swimming = pre_drug & (regressor >= MIN_REGRESSOR)
        n_used[channel] = swimming.sum()
        if n_used[channel] < 100:
            continue
        rho[:, channel] = correlate(dff, swimming, regressor[:, None])[:, 0]
        rho_channel = rho[:, channel]
        cut = np.nanpercentile(rho_channel, 100 - TOP_PERCENT)
        cells = np.where(rho_channel >= max(cut, 0))[0]
        if len(cells) < MIN_CELLS:
            continue
        traces = dff[cells].astype(np.float32)           # (cells, frames), rows are read from the disk here
        reference = traces[:, pre_drug]
        mean = np.nanmean(reference, axis=1, keepdims=True)
        std = np.nanstd(reference, axis=1, keepdims=True) + 1e-6
        signal[channel] = np.nanmean((traces - mean) / std, axis=0)
        chosen[channel] = cells
        rho_cut[channel] = cut
    np.save(f'{rec.save_dir}/neuron_dff_motor_signal.npy', signal)
    np.savez(f'{rec.save_dir}/neuron_dff_motor_cells.npz', cells_left=chosen[0], cells_right=chosen[1], rho_cut=rho_cut, top_percent=TOP_PERCENT, rho=rho, n_frames_used=n_used)

    both = ~np.isnan(signal).any(axis=0) & pre_drug
    if both.sum() > 10:
        between = np.corrcoef(signal[0][both], signal[1][both])[0, 1]
        shared = len(np.intersect1d(chosen[0], chosen[1]))
        text = f'left-right correlation {between:.2f}, {shared} cells in both'
    else:
        text = 'one channel only'
    return (f'{date} {fish}: frames used {n_used.tolist()} of {pre_drug.sum()}, cells left {len(chosen[0])}, right {len(chosen[1])}, rho cut {np.round(rho_cut, 3).tolist()}; {text}')


if __name__ == '__main__':
    if '--all' in sys.argv:
        with open(CSV_PATH, newline='', encoding='utf-8-sig') as f:
            todo = [(row['date'], row['fish']) for row in csv.DictReader(f)]
        for date, fish in todo:
            print(motor_signal(date, fish), flush=True)
    else:
        print(motor_signal(sys.argv[1], sys.argv[2]))
