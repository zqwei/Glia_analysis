"""Copy the raw imaging folder of a recording from /nearline to /scratch, once.

Afterwards every step reads the local copy, so /nearline is read only one time.
Delete the copy when the corrected data are written.
"""
import glob
import os
import shutil

from parallel import run_parallel


def copy_one_file(source_path, target_dir):
    """Copy one file. Skipped if it is already there with the same size.
    The file is copied under a temporary name, so a stopped copy never leaves a half file."""
    target_path = os.path.join(target_dir, os.path.basename(source_path))
    if os.path.exists(target_path) and os.path.getsize(target_path) == os.path.getsize(source_path):
        return 0
    shutil.copyfile(source_path, target_path + '.part')
    os.replace(target_path + '.part', target_path)
    return os.path.getsize(target_path)


def copy_folder(source_dir, target_dir, n_workers):
    """Copy all files of source_dir into target_dir (parallel). Returns the number of bytes copied."""
    os.makedirs(target_dir, exist_ok=True)
    source_files = sorted(glob.glob(source_dir + '/*'))
    sizes = run_parallel(copy_one_file, source_files, n_workers, description='copying',
                         target_dir=target_dir)
    return sum(sizes)


def check_free_space(directory, needed_bytes, reserve_gb=150):
    """Stop (raise) if copying `needed_bytes` into `directory` would leave less than `reserve_gb` free on that disk."""
    free = shutil.disk_usage(directory).free
    if free - needed_bytes < reserve_gb * 2**30:
        raise RuntimeError(f'not enough space in {directory}: {free / 2**30:.0f} GB free, {needed_bytes / 2**30:.0f} GB to copy, '
                           f'{reserve_gb} GB are kept free')
