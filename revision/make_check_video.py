"""Video of the raw imaging, projected over z, before and after the motion correction.

python make_check_video.py 20261102 fish00 5020 5280 [out.mp4]

Reads the raw volumes of the time window from the imaging folder of the data list, subtracts the offset, block-averages 4 x 4 pixels in xy
(like the registration) and moves every volume into the template space with the transform of its block (block_results.npz in save_dir).
Panels: raw max projection, motion corrected max projection, motion corrected mean projection divided by its own baseline (first frames
of the window) minus 1, and the mean of the whole volume over time.
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parallel import run_parallel
from prep import FULL_SHAPE, FUNC_Z_UM, block_mean_xy, list_volume_files, read_raw_volume, read_recording, subtract_offset
from registration import BlockResults, move_to_template_space, params_for_frames, volume_center_um

CSV_PATH = '/groups/ahrens/home/weiz/Projects/Glia_analysis/Datalists/data_list_revision.csv'
RATE_HZ = 2.0
FFMPEG = '/groups/ahrens/home/weiz/miniconda3/envs/google_em/bin/ffmpeg'
N_WORKERS = 6                       # the node is shared with the batch
BASELINE_S = 40                     # the first seconds of the window are the baseline of the dF/F-like panel


def project_frame(job, template, ):
    """job = (frame number, file, 6 transform parameters). Returns the projections of the raw and of the corrected volume."""
    frame, path, params = job
    raw = block_mean_xy(subtract_offset(read_raw_volume(path)))                      # (81, 286, 512)
    corrected = move_to_template_space(raw, template, params, FUNC_Z_UM, volume_center_um(FULL_SHAPE))
    return (frame, raw.max(axis=0), corrected.max(axis=0), corrected.mean(axis=0),
            float(raw.mean()), float(corrected.mean()))


def main():
    date, fish, start_s, end_s = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    rec = read_recording(CSV_PATH, date, fish)
    out = sys.argv[5] if len(sys.argv) > 5 else f'/scratch/weiz/revision_runs/{date}_{fish}/check_{int(start_s)}_{int(end_s)}.mp4'
    files = list_volume_files(rec.imaging_dir)
    results = BlockResults.load(f'{rec.save_dir}/block_results.npz')
    template = np.load(f'{rec.save_dir}/template_ds4.npy')
    frames = np.arange(int(start_s * RATE_HZ), min(int(end_s * RATE_HZ), len(files)))
    params = params_for_frames(frames, results)
    jobs = [(int(f), files[f], params[i]) for i, f in enumerate(frames)]
    output = run_parallel(project_frame, jobs, N_WORKERS, description='frames', template=template)
    raw_max = np.array([o[1] for o in output]); corrected_max = np.array([o[2] for o in output]); corrected_mean = np.array([o[3] for o in output])
    raw_mean_trace = np.array([o[4] for o in output]); corrected_mean_trace = np.array([o[5] for o in output])
    np.savez_compressed(out.replace('.mp4', '.npz'), frames=frames, raw_max=raw_max.astype(np.float16), corrected_max=corrected_max.astype(np.float16),
                        corrected_mean=corrected_mean.astype(np.float16), raw_mean_trace=raw_mean_trace, corrected_mean_trace=corrected_mean_trace)
    make_video(out, frames, raw_max, corrected_max, corrected_mean, raw_mean_trace, corrected_mean_trace, rec)


def make_video(out, frames, raw_max, corrected_max, corrected_mean, raw_trace, corrected_trace, rec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    plt.rcParams['animation.ffmpeg_path'] = FFMPEG
    time_s = frames / RATE_HZ
    n_base = int(BASELINE_S * RATE_HZ)
    baseline = np.median(corrected_mean[:n_base], axis=0)
    dff_like = corrected_mean / np.maximum(baseline, 1.0) - 1
    vmax = np.percentile(raw_max, 99.5)

    fig = plt.figure(figsize=(16, 8.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[3, 1.2])
    axes = [fig.add_subplot(grid[0, k]) for k in range(3)]
    images = [axes[0].imshow(raw_max[0], cmap='gray', vmin=0, vmax=vmax),
              axes[1].imshow(corrected_max[0], cmap='gray', vmin=0, vmax=vmax),
              axes[2].imshow(dff_like[0], cmap='RdBu_r', vmin=-0.5, vmax=0.5)]
    for ax, title in zip(axes, ['raw, max over z (not corrected)', 'motion corrected, max over z', 'motion corrected, mean over z: change from the first %d s' % BASELINE_S]):
        ax.set_title(title); ax.axis('off')
    plt.colorbar(images[2], ax=axes[2], fraction=0.04)
    trace_ax = fig.add_subplot(grid[1, :])
    trace_ax.plot(time_s, raw_trace / raw_trace[:n_base].mean(), label='raw volume mean'); trace_ax.plot(time_s, corrected_trace / corrected_trace[:n_base].mean(), label='corrected volume mean')
    trace_ax.set_xlabel('time (s)'); trace_ax.set_ylabel('mean of the volume\n(1 = start of the window)'); trace_ax.legend(loc='upper right')
    if time_s[0] <= rec.drug_end_s and time_s[-1] >= rec.drug_start_s:
        trace_ax.axvspan(rec.drug_start_s, rec.drug_end_s, color='orange', alpha=0.4)
    cursor = trace_ax.axvline(time_s[0], color='k')
    title = fig.suptitle('')
    writer = FFMpegWriter(fps=10, bitrate=4000)
    with writer.saving(fig, out, dpi=70):
        for i in range(len(frames)):
            images[0].set_data(raw_max[i]); images[1].set_data(corrected_max[i]); images[2].set_data(dff_like[i])
            cursor.set_xdata([time_s[i], time_s[i]])
            title.set_text(f'{rec.date} {rec.fish}   t = {time_s[i]:.1f} s   (10 frames per second = 5x real time)')
            writer.grab_frame()
    print('saved', out)


if __name__ == '__main__':
    main()
