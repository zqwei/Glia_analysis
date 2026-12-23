"""Runs the code cells of 04_sensory_response.ipynb for every recording of the data list, in parallel.

The figure of every recording is saved by the notebook code in results/<drug>_<date>_<fish>_aligned_pulse_response.png
(next to this script). The printed lines of every recording go to results/logs/<date>_<fish>.txt.

python run_sensory_response_all.py [--workers 6] [--only 20261107 fish01] [--include-excluded] [--notebook 06_sensory_response_trial_ave.ipynb]

Fish with excluded_fish = T in the data list are skipped (unless --include-excluded). Also writes trial_selection.npz in every save_dir.
"""
import contextlib
import csv
import json
import os
import re
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(HERE, '04_sensory_response.ipynb')
for folder in ('processing_flow', 'depreciated'):
    if not os.path.exists(NOTEBOOK):
        NOTEBOOK = os.path.join(HERE, folder, '04_sensory_response.ipynb')
if '--notebook' in sys.argv:
    NOTEBOOK = os.path.join(HERE, sys.argv[sys.argv.index('--notebook') + 1])
CSV_PATH = '/groups/ahrens/home/weiz/Projects/Glia_analysis/Datalists/data_list_revision.csv'


def run_one(job):
    """Run all code cells of the notebook for one recording. Returns one line for the summary."""
    date, fish = job
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.chdir(HERE)                                         # the notebook saves to results/ (relative)
    os.makedirs('results/logs', exist_ok=True)
    with open(NOTEBOOK) as f:
        notebook = json.load(f)
    code_cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    namespace = {}
    log_path = f'results/logs/{date}_{fish}.txt'
    try:
        with open(log_path, 'w') as log, contextlib.redirect_stdout(log):
            for code in code_cells:
                code = re.sub(r"DATE, FISH = '\d+', '[a-z0-9]+'", f"DATE, FISH = '{date}', '{fish}'", code)
                exec(code, namespace)
        return f'{date} {fish}: {namespace.get("judgement", "done")} | trials used before/after: {len(namespace.get("used_before", []))}/{len(namespace.get("used_after", []))}'
    except Exception:
        with open(log_path, 'a') as log:
            log.write(traceback.format_exc())
        return f'{date} {fish}: FAILED, see {log_path}'
    finally:
        plt.close('all')


if __name__ == '__main__':
    arguments = sys.argv[1:]
    n_workers = int(arguments[arguments.index('--workers') + 1]) if '--workers' in arguments else 6
    if '--only' in arguments:
        index = arguments.index('--only')
        jobs = [(arguments[index + 1], arguments[index + 2])]
    else:
        with open(CSV_PATH, newline='') as f:
            rows = list(csv.DictReader(f))
        skipped = [f"{r['date']} {r['fish']}" for r in rows if r.get('excluded_fish') == 'T']
        if '--include-excluded' in arguments:
            skipped = []
        if len(skipped) > 0:
            print('not analysed (excluded_fish = T in the data list):', ', '.join(skipped), flush=True)
        jobs = [(r['date'], r['fish']) for r in rows if f"{r['date']} {r['fish']}" not in skipped]
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    with ProcessPoolExecutor(n_workers, mp_context=get_context('spawn')) as pool:
        for line in pool.map(run_one, jobs):
            print(line, flush=True)
