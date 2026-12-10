"""A run record of a processed recording: settings, versions and a snapshot of the code, written next to the results.

    python run_record.py 20261027 fish01 [note]     writes run_info.txt and code_snapshot.tar.gz into save_dir
It is the last file that is written for a recording, so run_info.txt in save_dir also means: this recording is done.
"""
import csv
import inspect
import os
import subprocess
import sys
import tarfile
import time

import h5py
import numpy as np
import scipy
import SimpleITK
import skimage
import sklearn

import prep
import qc
import run_recording
from copy_recording import CSV_PATH, run_dir_of

REPO = '/groups/ahrens/home/weiz/Projects/Glia_analysis'


def git(*arguments):
    return subprocess.run(['git', '-C', REPO, *arguments], capture_output=True, text=True).stdout.strip()


def write_run_record(date, fish, note=''):
    run_dir = run_dir_of(date, fish)
    with open(CSV_PATH, newline='') as f:
        row = [r for r in csv.DictReader(f) if r['date'] == str(date) and r['fish'] == fish][0]
    save_dir = row['save_dir']
    drift = inspect.signature(qc.large_z_drift).parameters
    lines = [
        f'run record of {date} {fish}, written {time.strftime("%Y-%m-%d %H:%M")}',
        note,
        '',
        '== the row of data_list_revision.csv ==',
        *[f'{key}: {value}' for key, value in row.items()],
        '',
        '== code ==',
        f'git commit of {REPO}: {git("rev-parse", "HEAD")}',
        'changes not in that commit (git status --short revision SwimEphys):',
        git('status', '--short', 'revision', 'SwimEphys') or '   (none)',
        'a snapshot of revision/*.py and SwimEphys/ephys_downsample_revision.py is in code_snapshot.tar.gz',
        '',
        '== settings ==',
        f'camera offset {prep.CAMERA_OFFSET}, gain {prep.PIXEL_GAIN}, pixel {prep.XY_UM:.4f} um, z step {prep.FUNC_Z_UM} um (reference stack {prep.REF_Z_UM} um)',
        f'registration: rigid 3D, Mattes mutual information 32 bins, regular step gradient descent, pyramid shrink 4 2 1 on xy x{prep.XY_DOWNSAMPLE} downsampled images,'
        f' 10 % random voxels (seed 1), every block starts from no motion; block = {run_recording.BLOCK_SIZE} frames averaged, one transform for the block',
        f'a plane is usable in a frame if its block is not bad and at least {run_recording.MIN_COVERAGE} of its brain is inside the imaged volume (brain = template > {run_recording.MIN_BRAIN_SIGNAL})',
        f'bad blocks (permissive): sharp drop of the whole-brain or bright-tile correlation (window 41 blocks, 5 spreads), or neighbours transform fits better by {qc.MIN_NEIGHBOUR_GAIN}',
        f'held out from the cell finding: drug on until {run_recording.HOLD_OUT_AFTER_DRUG_S} s after the drug off, and large z drift ({", ".join(f"{k}={v.default}" for k, v in drift.items() if k != "z_shift")})',
        f'cell finding: slabs {run_recording.N_SLABS}, tiles {prep.TILE} x {prep.TILE} px, 3 x 3 median after the transform, detrend window {run_recording.BASELINE_WINDOW} frames (20th percentile), every {run_recording.DT}-th good frame',
        'cell_dff.npz: cells with max F > 20, dF/F = F / baseline - 1, baseline = running 20th percentile over 400 frames of every 10th frame, NaN frames ignored (revision/baseline.py); cells with dF/F max > 5 or baseline <= 0 dropped',
        'cell_center.npy: z, y, x from the footprint (centre of mass above 40 % of its maximum), cell_location() of .depreciated/DataProcessing/cell_centers.py',
        'Y_ave.npy: mean of every 10th frame before the drug (corrected, in the template space)',
        '',
        '== versions ==',
        f'python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}, SimpleITK {SimpleITK.Version_VersionString()}, scikit-image {skimage.__version__}, scikit-learn {sklearn.__version__}, h5py {h5py.__version__}',
        '',
        '== time used per stage (run_log.txt) ==',
        open(f'{run_dir}/run_log.txt').read().rstrip(),
    ]
    os.makedirs(save_dir, exist_ok=True)
    with tarfile.open(f'{save_dir}/code_snapshot.tar.gz', 'w:gz') as tar:
        for name in sorted(os.listdir(f'{REPO}/revision')):
            if name.endswith('.py'):
                tar.add(f'{REPO}/revision/{name}', arcname=f'revision/{name}')
        tar.add(f'{REPO}/SwimEphys/ephys_downsample_revision.py', arcname='SwimEphys/ephys_downsample_revision.py')
    with open(f'{save_dir}/run_info.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return save_dir


if __name__ == '__main__':
    print('written to', write_run_record(sys.argv[1], sys.argv[2], ' '.join(sys.argv[3:])))
