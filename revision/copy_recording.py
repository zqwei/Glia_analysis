"""Stage 1: copy the raw imaging folder and the reference stack of one recording to /scratch.
Usage: python copy_recording.py 20261027 fish01
"""
import sys
import time

from parallel import choose_n_workers
from prep import read_recording
from runlog import log_stage
from stage import copy_folder
import os

CSV_PATH = '/groups/ahrens/home/weiz/Projects/Glia_analysis/Datalists/data_list_revision.csv'
RUNS_DIR = '/scratch/weiz/revision_runs'


def run_dir_of(date, fish):
    return f'{RUNS_DIR}/{date}_{fish}'


if __name__ == '__main__':
    date, fish = sys.argv[1], sys.argv[2]
    rec = read_recording(CSV_PATH, date, fish)
    run_dir = run_dir_of(date, fish)
    os.makedirs(run_dir, exist_ok=True)
    n_workers = choose_n_workers(memory_per_worker_gb=1, max_workers=32)
    for name, source in [('ref_stack', rec.ref_stack_dir), ('imaging', rec.imaging_dir)]:
        start = time.time()
        n_bytes = copy_folder(source, f'{run_dir}/{name}', n_workers)
        log_stage(run_dir, f'copy_{name}', time.time() - start, f'{n_bytes / 1e9:.1f} GB')
