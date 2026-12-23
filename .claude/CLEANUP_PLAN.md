# Repo cleanup plan for the revision analyses (to do near the end of the project)

Decided 2026-12-23: the shared repo should hold only the code that is relevant to the analyses. Filesystem helper files
(copying data to the scratch disk, checking free space on /nrs) are not to be shared on GitHub. Nothing below has been removed yet.
How: `git rm --cached <file>` (the local copy stays), then add the file to `.gitignore`. Do it for a group together, because the files import each other.

## 1. Filesystem and batch files: untrack together at the end
| File | What it does | Imported / used by |
|---|---|---|
| `revision/stage.py` | copies folders to /scratch, free-space check on /nrs | `run_recording.py`, `run_all.py`, `copy_recording.py` |
| `revision/copy_recording.py` | copies the raw frames and the reference stack to /scratch | `run_all.py` |
| `revision/run_all.py` | processes all recordings of the data list one after another | calls the pipeline below |
| `revision/run_checks.py` | batch run of the quality checks | |
| `revision/run_sensory_response_all.py` | runs a sensory-response notebook for every fish | |
| `revision/run_record.py`, `revision/runlog.py` | run records (run_info.txt, code snapshot), log helper | `run_all.py`, `run_recording.py` |
| `revision/sync_data_list.py` | compares the data list with the Google sheet | |

## 2. Processing pipeline (raw data to cell traces): keep or not is open
`prep.py`, `registration.py`, `apply.py`, `qc.py`, `block_checks.py`, `segment.py`, `baseline.py`, `cell_dff.py`, `summary_images.py`, `run_recording.py`, `parallel.py`.
They import each other and `stage`, `runlog`, `parallel`. If group 1 is untracked, `run_recording.py` no longer runs from a fresh clone.
Decide the scope of the repo first: only the analysis from the cell traces on, or the whole path from the raw data.

## 3. Analysis code: keep
`precompute_pre_drug.py`, `precompute_pulse_corr_trial_ave.py`, `compute_motor_signal.py`, `positive_cell_tests.py`.

## 4. Already outside the repo (git-ignored)
`revision/depreciated/` (exploration scripts and old notebooks), `*.ipynb`, `results/`, `*.sh`, `revision/INTERNAL_*.md`, `*.npy`, `*.npz`, `*.png`.

## 5. Also check
- `Registration/` and `SwimEphys/` scripts that were added for the revision data (paths on /nrs).
- `Datalists/data_list_revision.csv`: keep (it is the source of the data locations), but check that no private path should be hidden.
- Remove this file and `.claude/CHECKPOINT.md` if the repo should not carry notes.
