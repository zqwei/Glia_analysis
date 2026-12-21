"""Settings shared by reg_prepare_revision.py and reg_greedy_revision.py.

Everything that decides the result of the registration is here, and a copy of this file is
saved next to the output of every fish, so a run can be repeated exactly.
"""

# ---- paths: read from a json file that is NOT in git ----------------------------------
# Copy reg_paths.example.json to reg_paths.json (same folder) and edit it, or point the
# environment variable REG_PATHS_JSON to another file.
import json
import os

PATHS_FILE = os.environ.get('REG_PATHS_JSON',
                            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         'reg_paths.json'))
if not os.path.exists(PATHS_FILE):
    raise FileNotFoundError('missing ' + PATHS_FILE + ': copy reg_paths.example.json to '
                            'reg_paths.json and edit the paths')
with open(PATHS_FILE) as f:
    _paths = json.load(f)

DATA_LIST = _paths['data_list']
ATLAS_FILE = _paths['atlas_file']
ATLAS_CACHE_DIR = _paths['atlas_cache_dir']
WORK_ROOT = _paths['work_root']
RESULT_FIGURE_DIR = _paths['result_figure_dir']

# ---- voxel sizes (um) ------------------------------------------------------------
XY_UM = 0.406               # camera pixel, no binning (the old x2 of the functional image is not used)
XY_DOWN = 4                 # xy block mean of every image before greedy (1.62 um)
ATLAS_Z_UM = 2.0
FIX_Z_UM = 2.0              # 1 um ref stacks are averaged in pairs of planes to 2 um

# ---- crop and enhance --------------------------------------------------------------
ATLAS_Z_PLANES = 170        # atlas planes kept (after the z flip), as in registration.py
ATLAS_X_RANGE = None        # (first, last) atlas column to keep in full-resolution pixels, None = all
UPPER_PERCENTILE = 99       # clip at this percentile
LOWER_PERCENTILE = 10       # subtract this percentile (atlas and high-res stack)

# ---- orientation of the high-res stack before it is sent to greedy -------------------
# axes are (z, y, x) of the array; set after the orientation test (see report)
FLIP_Z = False
FLIP_Y = False
# user decision 2026-12-19: the head is on the right in the fish and on the left in the atlas,
# so flip x only (no y or z flip)
FLIP_X = True

# ---- greedy ---------------------------------------------------------------------------
RIGID_ITERATIONS = '200x100x50'
# fish that are rotated or pitched too much for the image-centre start of the rigid step:
# it starts from RIGID_SEARCH random rigid transforms (number, sd of the angle in degrees,
# sd of the shift in um) and refines the best
RIGID_SEARCH_FISH = [('20261203', 'fish00')]
RIGID_SEARCH = '400 20 30'
AFFINE_ITERATIONS = '50x20x10'
DEFORM_ITERATIONS = '100x40x20'
DEFORM_METRIC = 'NCC 12x12x6'
DEFORM_SMOOTHING = '1.7vox 0.7vox'

# ---- fish that are not registered for now -----------------------------------------------
# (date, fish) pairs; the last 5 rows of the data list need other processing done first
SKIP_FISH = [
    ('20261203', 'fish01'),
    ('20261204', 'fish00'),
    ('20261204', 'fish01'),
]
