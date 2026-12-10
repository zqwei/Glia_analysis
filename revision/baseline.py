"""Running-percentile baseline for dF/F that ignores NaN frames (frames in which a cell was not imaged).

This replaces fish_proc.wholeBrainDask.utils.baseline for traces that have NaN. For traces without NaN it gives the same
result (checked: largest difference 6e-6 on a baseline of about 127). fish_proc itself is not changed.

    base = baseline_ignoring_nan(F)           # F: (cells, frames), NaN where the cell was not imaged
    dff = F / base - 1                        # F is not filled, the dF/F is NaN where F is NaN
"""
import numpy as np
from scipy.interpolate import interp1d


def running_percentile_ignoring_nan(series, size=40, percentile=20, min_valid=10):
    """Running percentile of every row of series (cells, samples) over `size` samples, NaN ignored.
    The windows, the edge handling and the rank are those of scipy.ndimage.percentile_filter (mode='reflect') when there is
    no NaN: rank = int(valid samples * percentile / 100) in the sorted valid samples of the window.
    A window with fewer than `min_valid` valid samples gives NaN."""
    left, right = size // 2, (size - 1) // 2
    padded = np.pad(series, ((0, 0), (left, right)), mode='symmetric')                 # 'symmetric' = scipy 'reflect'
    windows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=1)           # (cells, samples, size)
    ordered = np.sort(windows, axis=2)                                                 # NaN are sorted to the end
    n_valid = size - np.isnan(windows).sum(axis=2)
    rank = np.minimum((n_valid * percentile / 100).astype(int), np.maximum(n_valid - 1, 0))
    result = np.take_along_axis(ordered, rank[:, :, None], axis=2)[:, :, 0]
    result[n_valid < min_valid] = np.nan
    return result


def baseline_ignoring_nan(F, window=400, percentile=20, downsample=10, min_valid=10):
    """The baseline of fish_proc.wholeBrainDask.utils.baseline (running percentile of every `downsample`-th frame, then
    interpolated to all frames), but NaN frames of F are ignored. Where a window has too few valid frames, the nearest
    baseline value is used. F itself is not changed. F: (cells, frames); returns (cells, frames)."""
    frames = np.arange(F.shape[1])
    sample_frames = frames[::downsample]
    small = running_percentile_ignoring_nan(F[:, ::downsample], window // downsample, percentile, min_valid)
    for i in np.where(np.isnan(small).any(axis=1))[0]:                                 # only the cells with a gap
        valid = ~np.isnan(small[i])
        if valid.any():
            small[i] = np.interp(sample_frames, sample_frames[valid], small[i, valid])
    return interp1d(sample_frames, small, axis=1, fill_value='extrapolate')(frames)
