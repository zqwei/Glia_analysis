"""Run the block checks of one recording (the rules are chosen afterwards, from the numbers).
    python run_checks.py 20261027 fish01 [max_workers]
Writes block_checks.npz to the run folder."""
import sys
import time

import numpy as np

from block_checks import check_blocks, combine_checks
from copy_recording import run_dir_of
from parallel import choose_n_workers, run_parallel
from prep import list_volume_files
from registration import BlockResults
from runlog import log_stage

if __name__ == '__main__':
    date, fish = sys.argv[1], sys.argv[2]
    max_workers = int(sys.argv[3]) if len(sys.argv) > 3 else None
    run_dir = run_dir_of(date, fish)
    check_dir = f'{run_dir}/block_checks'
    import os
    os.makedirs(check_dir, exist_ok=True)
    results = BlockResults.load(f'{run_dir}/block_results.npz')
    volume_files = list_volume_files(run_dir + '/imaging')
    tasks = [list(range(i, min(i + 2, len(results.score)))) for i in range(0, len(results.score), 2)]
    start = time.time()
    run_parallel(check_blocks, tasks, choose_n_workers(4, max_workers=max_workers), description='block checks',
                 volume_files=volume_files, template_file=f'{run_dir}/template_ds4.npy', block_starts=results.block_starts,
                 all_params=results.params, check_dir=check_dir)
    own_corr, neighbour_corr, bright_corr, bright_shift = combine_checks(check_dir, results.block_starts)
    np.savez(f'{run_dir}/block_checks.npz', own_corr=own_corr, neighbour_corr=neighbour_corr,
             bright_corr=bright_corr, bright_shift=bright_shift)
    log_stage(run_dir, 'block_checks', time.time() - start, f'{len(results.score)} blocks')
