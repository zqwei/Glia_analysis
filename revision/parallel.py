"""Run a function on many items with local worker processes (no dask needed).

We leave 10 % of the cores and 10 % of the free memory to the other users of the node.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import psutil
from tqdm import tqdm

KEEP_FREE_FRACTION = 0.10


def choose_n_workers(memory_per_worker_gb, max_workers=None):
    """Number of workers = 90 % of the cores, but never more than 90 % of the free memory allows."""
    n_cores = len(os.sched_getaffinity(0))
    free_gb = psutil.virtual_memory().available / 2**30
    by_cores = int(n_cores * (1 - KEEP_FREE_FRACTION))
    by_memory = int(free_gb * (1 - KEEP_FREE_FRACTION) / memory_per_worker_gb)
    n_workers = max(1, min(by_cores, by_memory))
    if max_workers is not None:
        n_workers = min(n_workers, max_workers)
    print(f'{n_cores} cores, {free_gb:.0f} GB free -> using {n_workers} workers '
          f'(max {memory_per_worker_gb} GB each)')
    return n_workers


def one_thread_per_worker():
    """Without this, every worker starts a thread pool of the size of the whole machine for numpy / scipy / sklearn
    (BLAS, OpenMP), and 200 workers fight for the cores. The workers inherit these settings when they are started."""
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'


def run_parallel(function, items, n_workers, description='', **fixed_arguments):
    """[function(item, **fixed_arguments) for item in items], in parallel and in order."""
    one_thread_per_worker()
    if len(items) == 0:
        return []
    n_workers = min(n_workers, len(items))
    job = partial(function, **fixed_arguments)
    # 'spawn' starts clean processes: safe together with SimpleITK threads and Jupyter
    with ProcessPoolExecutor(n_workers, mp_context=get_context('spawn')) as pool:
        return list(tqdm(pool.map(job, items), total=len(items), desc=description))
