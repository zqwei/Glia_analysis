"""Make the QC figures again from the finished registrations (no greedy).

    python reg_redo_qc_revision.py
"""
import os

import reg_revision_settings as cfg
from reg_greedy_revision import make_qc_figure
from reg_prepare_revision import fish_name_of, read_data_list


def main():
    for row in read_data_list():
        if row['excluded_fish'] == 'T' or (row['date'], row['fish']) in cfg.SKIP_FISH:
            continue
        work = cfg.WORK_ROOT + '/' + fish_name_of(row) + '/'
        if not os.path.exists(row['save_dir'] + '/registration/atlas_fix_wrap_inv_mat.nii.gz'):
            continue
        make_qc_figure(row, work)
        print(fish_name_of(row), 'figure redone', flush=True)


if __name__ == '__main__':
    main()
