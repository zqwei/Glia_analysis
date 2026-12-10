"""A plain text log of how long each stage of a recording took (one line per stage)."""
import os
import time


def log_stage(run_dir, stage, seconds, note=''):
    """Append 'stage <TAB> seconds <TAB> note' to run_log.txt and print it."""
    line = f'{stage}\t{seconds:.1f}\t{note}'
    with open(os.path.join(run_dir, 'run_log.txt'), 'a') as f:
        f.write(line + '\n')
    print(f'[{time.strftime("%H:%M:%S")}] {line}', flush=True)


def read_log(run_dir):
    """List of (stage, seconds, note) from run_log.txt."""
    path = os.path.join(run_dir, 'run_log.txt')
    if not os.path.exists(path):
        return []
    entries = []
    for line in open(path):
        parts = line.rstrip('\n').split('\t')
        entries.append((parts[0], float(parts[1]), parts[2] if len(parts) > 2 else ''))
    return entries
