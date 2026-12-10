"""Process the recordings of Datalists/data_list_revision.csv one after another, in the order of the table.
A recording that is done (run_info.txt in its save_dir) is skipped. Stops at the first step that fails.

    python run_all.py [--dry-run] [--no-cleanup] [--no-prefetch] [--only DATE FISH]

Steps of a recording:
  1. copy the raw frames and the reference stack to /scratch            (copy_recording.py; the next recording is copied
                                                                          while this one is processed, if there is space)
  2. registration, QC, cell finding, combine                           (run_recording.py)
  3. Y_ave and the centres of all cells                                (summary_images.py)
  4. cell_dff.npz, cell_center.npy                                     (cell_dff.py)
  5. copy Y_ave, cell_center*.npy and cell_dff.npz to save_dir on /nrs and check that the copies are identical
  6. run record (run_info.txt, code_snapshot.tar.gz)
  7. clean up /scratch: the raw copy and the large intermediate files of this recording (not with --no-cleanup)
The ephys is not processed here.
"""
import csv
import filecmp
import glob
import os
import shutil
import subprocess
import sys
import time

from copy_recording import CSV_PATH, RUNS_DIR, run_dir_of
from run_record import write_run_record
from stage import check_free_space

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_SCRATCH_TO_START_TB = 2.2          # one recording needs about 1.3 TB of raw data and 0.7 TB of working files
MIN_SCRATCH_TO_PREFETCH_TB = 3.6       # copying the next recording at the same time needs another 1.3 TB


def say(text):
    print(f'[{time.strftime("%m-%d %H:%M:%S")}] {text}', flush=True)


def is_done(row):
    return os.path.exists(os.path.join(row['save_dir'], 'run_info.txt'))


def scratch_free_tb():
    return shutil.disk_usage(RUNS_DIR).free / 2**40


def start_script(script, row, log_name, extra=()):
    log = open(os.path.join(run_dir_of(row['date'], row['fish']), 'logs', log_name), 'a')
    return subprocess.Popen([sys.executable, '-u', script, row['date'], row['fish'], *extra], cwd=HERE, stdout=log, stderr=subprocess.STDOUT)


def run_step(name, script, row, extra=()):
    say(f'{row["date"]} {row["fish"]}: {name} ...')
    start = time.time()
    process = start_script(script, row, f'{name}.log', extra)
    if process.wait() != 0:
        raise RuntimeError(f'{name} failed for {row["date"]} {row["fish"]}, see {run_dir_of(row["date"], row["fish"])}/logs/{name}.log')
    say(f'{row["date"]} {row["fish"]}: {name} done in {(time.time() - start) / 60:.0f} min')


def copy_to_nrs(row, names):
    """Copy files of the run folder to save_dir and check that the copies are identical."""
    run_dir, save_dir = run_dir_of(row['date'], row['fish']), row['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    check_free_space(save_dir, sum(os.path.getsize(f'{run_dir}/{n}') for n in names))
    for name in names:
        shutil.copyfile(f'{run_dir}/{name}', f'{save_dir}/{name}.tmp')
        os.replace(f'{save_dir}/{name}.tmp', f'{save_dir}/{name}')
        if not filecmp.cmp(f'{run_dir}/{name}', f'{save_dir}/{name}', shallow=False):
            raise RuntimeError(f'the copy of {name} in {save_dir} is not identical')


def clean_up(row):
    """Remove the raw copy and the large intermediate files of a recording, after its results are checked on /nrs."""
    run_dir, save_dir = run_dir_of(row['date'], row['fish']), row['save_dir']
    assert run_dir.startswith(RUNS_DIR + '/') and os.path.isdir(run_dir)
    for name in ['cell_raw_dff_sparse.npz', 'cell_dff.npz', 'Y_ave.npy', 'cell_center.npy', 'cell_center_all.npy']:       # must be on /nrs
        if not filecmp.cmp(f'{run_dir}/{name}', f'{save_dir}/{name}', shallow=False):
            raise RuntimeError(f'{name} on /nrs differs from scratch: nothing is deleted')
    for name in ['imaging', 'ref_stack', 'cells', 'slab_tmp', 'registration_blocks', 'dff_chunks', 'test']:
        shutil.rmtree(f'{run_dir}/{name}', ignore_errors=True)
    for name in ['cell_F.npy', 'cell_raw_dff.npz']:
        if os.path.exists(f'{run_dir}/{name}'):
            os.remove(f'{run_dir}/{name}')
    say(f'{row["date"]} {row["fish"]}: cleaned up, scratch free {scratch_free_tb():.1f} TB')


def main():
    arguments = sys.argv[1:]
    with open(CSV_PATH, newline='') as f:
        rows = list(csv.DictReader(f))
    if '--only' in arguments:
        date, fish = arguments[arguments.index('--only') + 1:arguments.index('--only') + 3]
        rows = [r for r in rows if r['date'] == date and r['fish'] == fish]
    todo = [r for r in rows if not is_done(r)]
    say(f'{len(rows)} recordings in the table, {len(todo)} to do, in this order: ' + ', '.join(f'{r["date"]}/{r["fish"]}' for r in todo))
    if '--dry-run' in arguments:
        return
    prefetch, prefetch_row = None, None
    for index, row in enumerate(todo):
        run_dir = run_dir_of(row['date'], row['fish'])
        os.makedirs(f'{run_dir}/logs', exist_ok=True)
        if scratch_free_tb() < MIN_SCRATCH_TO_START_TB and not (prefetch_row is row):
            raise RuntimeError(f'only {scratch_free_tb():.1f} TB free on /scratch')
        say(f'===== {row["date"]} {row["fish"]} ({row["drug"]}), {index + 1} of {len(todo)} =====')
        # 1. copy (finish the copy that was started while the previous recording was processed)
        if prefetch is not None and prefetch_row is row:
            say('waiting for the copy that was started earlier ...')
            if prefetch.wait() != 0:
                raise RuntimeError(f'the copy of {row["date"]} {row["fish"]} failed')
            prefetch = None
        run_step('copy', 'copy_recording.py', row)          # a copy that is complete is only checked, nothing is copied again
        for source, name in [(row['data_loc'] + '/im_CM0', 'imaging'), (row['ref_stack'] + '/im_CM0', 'ref_stack')]:
            n_source, n_copy = len(glob.glob(source + '/TM*_CM0_CHN00.h5')), len(glob.glob(f'{run_dir}/{name}/TM*_CM0_CHN00.h5'))
            if n_source == 0 or n_source != n_copy:
                raise RuntimeError(f'{name}: {n_copy} files copied, {n_source} at the source')
        # start the copy of the next recording while this one is processed
        if '--no-prefetch' not in arguments and index + 1 < len(todo) and scratch_free_tb() > MIN_SCRATCH_TO_PREFETCH_TB:
            prefetch_row = todo[index + 1]
            os.makedirs(f'{run_dir_of(prefetch_row["date"], prefetch_row["fish"])}/logs', exist_ok=True)
            prefetch = start_script('copy_recording.py', prefetch_row, 'copy.log')
            say(f'started copying {prefetch_row["date"]} {prefetch_row["fish"]} in the background')
        # 2-4. the pipeline
        run_step('pipeline', 'run_recording.py', row)
        run_step('summary_images', 'summary_images.py', row)
        run_step('cell_dff', 'cell_dff.py', row)
        # 5-6. results to /nrs, run record
        copy_to_nrs(row, ['Y_ave.npy', 'cell_center.npy', 'cell_center_all.npy', 'cell_dff.npz'])
        write_run_record(row['date'], row['fish'])
        say(f'{row["date"]} {row["fish"]}: results are in {row["save_dir"]}')
        # 7. clean up
        if '--no-cleanup' not in arguments:
            clean_up(row)
        open(f'{run_dir}/DONE.txt', 'w').write(time.strftime('%Y-%m-%d %H:%M') + '\n')
    say('all recordings are done')


if __name__ == '__main__':
    main()
