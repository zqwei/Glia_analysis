"""Add the registration quality columns to the data list.

    python reg_qc_revision.py

New columns of Datalists/data_list_revision.csv (the other columns are not changed):
    registration_qc        number between 0 and 1, higher is better (see below), empty if not registered
    registration_qc_note   short text when the registration should be used with caution

registration_qc = band-pass correlation between the high-res stack (fix) and the atlas after the
deformable step (atlas_fix_wrap.nii.gz of the work folder):
  * both images are band-passed (Gaussian sigma 1 voxel minus sigma 4 voxels), so that only the
    structure is compared and not the brightness differences between fish and atlas
  * the correlation is taken over the voxels inside both brain masks
    (brain mask = Gaussian smoothed image (sigma 2) above 30 % of its 99th percentile)
It is useful to compare fish with each other (the typical value is 0.26 - 0.45; the fish with only a
5 um reference stack is smoother in z and gets a higher value). It is NOT a pass/fail threshold:
the fish of the gfap-trpv1 line score lower because their signal differs from the atlas stain,
although the outline fits. A badly registered fish (the first attempt of 20261203 fish00) scored 0.244.
The notes come from looking at the QC figures (Registration/results_revision/<date>_<fish>_qc.png).
"""
import csv
import os
import shutil

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

import reg_revision_settings as cfg
from reg_prepare_revision import fish_name_of

# (date, fish, note): fish that should be used with caution
NOTES = [
    ('20261022', 'fish00',
     'only a 5 um reference stack (81 planes): lower z resolution of the registration'),
    ('20261110', 'fish00',
     'low qc: outline fits the atlas, but the signal differs from the atlas stain (gfap-trpv1 line), '
     'so local alignment inside the brain is less certain'),
    ('20261111', 'fish00',
     'low qc: outline fits the atlas, but the signal differs from the atlas stain (gfap-trpv1 line), '
     'so local alignment inside the brain is less certain'),
    ('20261203', 'fish00',
     'mounted rotated and pitched: rigid step needed the random-start search; part of the fish is '
     'outside the atlas, check cells at the edges of the brain'),
    ('20261204', 'fish01',
     'mounted at a slight angle (tilted): part of the hindbrain is not covered by the atlas; '
     'random-start search gave no better fit'),
]
NEW_COLUMNS = ['registration_qc', 'registration_qc_note']


def load(path):
    return np.asarray(nib.load(path).dataobj).astype('float32')


def brain_mask(volume):
    smooth = gaussian_filter(volume, 2)
    return smooth > 0.3 * np.percentile(smooth, 99)


def band_pass(volume):
    return gaussian_filter(volume, 1) - gaussian_filter(volume, 4)


def registration_qc(fix, atlas_moved):
    inside_both = brain_mask(fix) & brain_mask(atlas_moved)
    a = band_pass(fix)[inside_both]
    b = band_pass(atlas_moved)[inside_both]
    return np.corrcoef(a, b)[0, 1]


def read_data_list_file(path):
    with open(path, newline='') as f:
        text = f.read()
    line_ending = '\r\n' if '\r\n' in text else '\n'
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)
    return fields, rows, line_ending


def main():
    data_list = cfg.DATA_LIST

    # 1. the metric of every registered fish (takes some minutes, the data list is not touched)
    fields, rows, line_ending = read_data_list_file(data_list)
    values = {}
    for row in rows:
        name = fish_name_of(row)
        work = cfg.WORK_ROOT + '/' + name + '/'
        if row['excluded_fish'] == 'T':
            continue
        if not os.path.exists(work + 'atlas_fix_wrap.nii.gz'):
            print(name, 'not registered, left empty')
            continue
        value = registration_qc(load(work + 'fix.nii.gz'), load(work + 'atlas_fix_wrap.nii.gz'))
        values[(row['date'], row['fish'])] = '%.3f' % value
        print(name, values[(row['date'], row['fish'])], flush=True)

    # 2. read the data list again (it may have been edited meanwhile), add the columns, write it
    fields, rows, line_ending = read_data_list_file(data_list)
    shutil.copy(data_list, cfg.WORK_ROOT + '/data_list_revision.backup_before_registration_qc.csv')
    for column in NEW_COLUMNS:
        if column not in fields:
            fields.append(column)
    for row in rows:
        key = (row['date'], row['fish'])
        row['registration_qc'] = values.get(key, '')
        row['registration_qc_note'] = ''
        for date, fish, note in NOTES:
            if (date, fish) == key and key in values:
                row['registration_qc_note'] = note
    with open(data_list, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator=line_ending)
        writer.writeheader()
        writer.writerows(rows)
    print('written', data_list)


if __name__ == '__main__':
    main()
