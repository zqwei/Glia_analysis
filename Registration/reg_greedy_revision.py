"""Register the revision fish to the atlas with greedy.

    python reg_greedy_revision.py                  all fish of the data list
    python reg_greedy_revision.py 20261101 fish00  one fish

For every fish (excluded fish are skipped):
  0. reg_prepare_revision.prepare_fish: fix.nii.gz, altas.nii.gz in WORK_ROOT/<date>_<fish>/
  1. functional -> high-res: identity (Y_ave is already in the space of the reference stack),
     fimg_fix_affine.mat is written by the prepare step
  2. atlas -> high-res:  rigid (MI)  ->  affine (NMI)  ->  deformable (NCC)
  3. after every step the atlas is resliced to the high-res stack for the overlays
  4. a QC figure goes to RESULT_FIGURE_DIR/<date>_<fish>_qc.png

Transforms are saved in <save_dir>/registration/, the NIfTI files stay in WORK_ROOT.
A step is skipped when its output exists, so a stopped run can be started again.
The commands that were run are written to <save_dir>/registration/commands.txt.
"""
import os
import re
import shutil
import sys

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import reg_revision_settings as cfg
from reg_prepare_revision import fish_name_of, prepare_fish, read_data_list


def run_greedy(command, log_file, command_file):
    """Run one greedy command, keep its screen output in log_file and the command in command_file."""
    with open(command_file, 'a') as f:
        f.write(command + '\n')
    os.system(command + ' > ' + log_file + ' 2>&1')


def final_metric(log_file):
    """Score of the finest level (Level 0) of a greedy log.

    Rigid and affine logs end with 'Level 0 LastIter Metrics <value>', the deformable log has
    'Level 000 LastIter Energy = <value>' (NCC energy, lower is better).
    """
    if not os.path.exists(log_file):
        return None
    with open(log_file) as f:
        text = f.read()
    found = re.findall(r'Level +0 +LastIter +Metrics +([-0-9.e]+)', text)
    if len(found) == 0:
        found = re.findall(r'Level +0+ +LastIter +Energy = *([-0-9.e]+)', text)
    if len(found) == 0:
        return None
    return float(found[-1])


def register_fish(row):
    name = fish_name_of(row)
    work = cfg.WORK_ROOT + '/' + name + '/'
    reg_dir = row['save_dir'] + '/registration/'
    os.makedirs(reg_dir, exist_ok=True)
    prepare_fish(row)
    command_file = reg_dir + 'commands.txt'
    fix = work + 'fix.nii.gz'
    atlas = work + 'altas.nii.gz'

    # ---- rigid: atlas -> high-res ----
    rigid_mat = reg_dir + 'atlas_fix_rigid.mat'
    if not os.path.exists(rigid_mat):
        command = ('greedy -d 3 -dof 6 -a -m MI -i ' + fix + ' ' + atlas + ' -o ' + rigid_mat
                   + ' -ia-image-centers -n ' + cfg.RIGID_ITERATIONS)
        if (row['date'], row['fish']) in cfg.RIGID_SEARCH_FISH:
            command += ' -search ' + cfg.RIGID_SEARCH
        run_greedy(command, work + 'log_rigid.txt', command_file)
    rigid_out = work + 'atlas_fix_rigid.nii.gz'
    if not os.path.exists(rigid_out):
        command = ('greedy -d 3 -rf ' + fix + ' -rm ' + atlas + ' ' + rigid_out
                   + ' -ri LINEAR -r ' + rigid_mat)
        run_greedy(command, work + 'log_reslice_rigid.txt', command_file)

    # ---- affine ----
    affine_mat = reg_dir + 'atlas_fix_affine.mat'
    if not os.path.exists(affine_mat):
        command = ('greedy -d 3 -dof 12 -a -m NMI -i ' + fix + ' ' + atlas + ' -o ' + affine_mat
                   + ' -ia ' + rigid_mat + ' -n ' + cfg.AFFINE_ITERATIONS)
        run_greedy(command, work + 'log_affine.txt', command_file)
    affine_out = work + 'atlas_fix_affine.nii.gz'
    if not os.path.exists(affine_out):
        command = ('greedy -d 3 -rf ' + fix + ' -rm ' + atlas + ' ' + affine_out
                   + ' -ri LINEAR -r ' + affine_mat)
        run_greedy(command, work + 'log_reslice_affine.txt', command_file)

    # ---- deformable ----
    warp = reg_dir + 'atlas_fix_wrap_mat.nii.gz'
    warp_inverse = reg_dir + 'atlas_fix_wrap_inv_mat.nii.gz'
    if not os.path.exists(warp):
        command = ('greedy -d 3 -m ' + cfg.DEFORM_METRIC + ' -i ' + fix + ' ' + atlas
                   + ' -it ' + affine_mat + ' -o ' + warp + ' -n ' + cfg.DEFORM_ITERATIONS
                   + ' -s ' + cfg.DEFORM_SMOOTHING + ' -oinv ' + warp_inverse)
        run_greedy(command, work + 'log_deformable.txt', command_file)
    deform_out = work + 'atlas_fix_wrap.nii.gz'
    if not os.path.exists(deform_out):
        command = ('greedy -d 3 -rf ' + fix + ' -rm ' + atlas + ' ' + deform_out
                   + ' -ri LINEAR -r ' + warp + ' ' + affine_mat)
        run_greedy(command, work + 'log_reslice_deformable.txt', command_file)
    # high-res image in atlas space (inverse direction)
    inverse_out = work + 'atlas_fix_wrap_inv.nii.gz'
    if not os.path.exists(inverse_out):
        command = ('greedy -d 3 -rf ' + atlas + ' -rm ' + fix + ' ' + inverse_out
                   + ' -r ' + affine_mat + ',-1 ' + warp_inverse)
        run_greedy(command, work + 'log_reslice_inverse.txt', command_file)

    for log_name in ['log_rigid', 'log_affine', 'log_deformable']:
        shutil.copy(work + log_name + '.txt', reg_dir + log_name + '.txt')
    make_qc_figure(row, work)
    save_key_files(row)
    print(name, 'done', flush=True)


def save_key_files(row):
    """Copy what is needed to repeat or check the registration into <save_dir>/registration/:
    the high-res stack sent to greedy, the parameters, the settings, the paths and the QC figure.
    (The resliced images and altas.nii.gz can be made again from these, see commands.txt.)"""
    name = fish_name_of(row)
    work = cfg.WORK_ROOT + '/' + name + '/'
    reg_dir = row['save_dir'] + '/registration/'
    shutil.copy(work + 'fix.nii.gz', reg_dir + 'fix.nii.gz')
    shutil.copy(work + 'sample_parameters.npz', reg_dir + 'sample_parameters.npz')
    shutil.copy(cfg.__file__.replace('.pyc', '.py'), reg_dir + 'reg_revision_settings.py')
    shutil.copy(cfg.PATHS_FILE, reg_dir + 'reg_paths.json')
    shutil.copy(cfg.RESULT_FIGURE_DIR + '/' + name + '_qc.png', reg_dir + 'qc.png')


def load_zyx(path):
    """NIfTI (x, y, z) -> array (z, y, x)."""
    return np.asarray(nib.load(path).dataobj).swapaxes(0, 2)


def overlay(fixed, moving, axis):
    """Fixed in green, moving in red, max projection along an axis."""
    fixed_projection = fixed.max(axis)
    moving_projection = moving.max(axis)
    rgb = np.zeros(fixed_projection.shape + (3,))
    rgb[..., 0] = moving_projection / max(moving_projection.max(), 1e-6)
    rgb[..., 1] = fixed_projection / max(fixed_projection.max(), 1e-6)
    return rgb


def make_qc_figure(row, work):
    """Rows: rigid, affine, deformable (atlas red on high-res green), then the functional image
    and the atlas in the space of the fish. Columns: max over z, y and x."""
    name = fish_name_of(row)
    os.makedirs(cfg.RESULT_FIGURE_DIR, exist_ok=True)
    fix = load_zyx(work + 'fix.nii.gz')
    parameters = np.load(work + 'sample_parameters.npz')
    fix_z_um = parameters['fix_vox'][2]
    steps = [('rigid', 'atlas_fix_rigid', 'log_rigid'),
             ('affine', 'atlas_fix_affine', 'log_affine'),
             ('deformable', 'atlas_fix_wrap', 'log_deformable')]
    fig, axes = plt.subplots(4, 3, figsize=(18, 17))
    for row_index, (step_name, file_name, log_name) in enumerate(steps):
        moved = load_zyx(work + file_name + '.nii.gz')
        metric = final_metric(work + log_name + '.txt')
        for column, projected_axis in enumerate([0, 1, 2]):
            axes[row_index, column].imshow(overlay(fix, moved, projected_axis), aspect='equal')
            title = '%s (max axis %d)' % (step_name, projected_axis)
            if column == 0:
                title += ', final metric %s' % metric
            axes[row_index, column].set_title(title)
    # functional image (mean of the pre-drug frames) in the same orientation as the high-res stack
    y_ave = np.load(row['save_dir'] + '/Y_ave.npy', mmap_mode='r')
    y_ave = np.array(y_ave[..., 0], dtype='float32')
    n_z, n_y, n_x = y_ave.shape
    factor = cfg.XY_DOWN
    y_ave = y_ave[:, :n_y // factor * factor, :n_x // factor * factor]
    y_ave = y_ave.reshape(n_z, n_y // factor, factor, n_x // factor, factor).mean(axis=(2, 4))
    if cfg.FLIP_X:
        y_ave = y_ave[:, :, ::-1]
    axes[3, 0].imshow(fix.max(0), cmap='Greens')
    axes[3, 0].set_title('high-res stack max z (orientation sent to greedy)')
    axes[3, 1].imshow(y_ave.max(0), cmap='Reds')
    axes[3, 1].set_title('functional Y_ave max z, same flip (identity transform)')
    y_ave_clipped = np.clip(y_ave, None, np.percentile(y_ave, 99))
    axes[3, 2].imshow(overlay(fix, y_ave_clipped, 0), aspect='equal')
    axes[3, 2].set_title('overlay: high-res green, functional red')
    note = '%s  ref stacks averaged: %d, flip xyz %s' % (name, parameters['n_ref_stacks'],
                                                       parameters['flip_xyz'])
    if fix_z_um > 2.0:
        note += '   WARNING: only a %.0f um reference stack (low z resolution)' % fix_z_um
    fig.suptitle(note, fontsize=16)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    plt.tight_layout()
    plt.savefig(cfg.RESULT_FIGURE_DIR + '/' + name + '_qc.png', dpi=60)
    plt.close(fig)


if __name__ == '__main__':
    # python reg_greedy_revision.py                      all fish, one after the other
    # python reg_greedy_revision.py 20261101 fish00      one fish
    # python reg_greedy_revision.py --worker 0 3         every 3rd fish, starting with the 1st (3 workers)
    import traceback
    worker_index = 0
    n_workers = 1
    if len(sys.argv) == 4 and sys.argv[1] == '--worker':
        worker_index = int(sys.argv[2])
        n_workers = int(sys.argv[3])
    failed = []
    for row_index, row in enumerate(read_data_list()):
        if len(sys.argv) == 3 and (row['date'], row['fish']) != (sys.argv[1], sys.argv[2]):
            continue
        if row_index % n_workers != worker_index:
            continue
        if row['excluded_fish'] == 'T':
            print(fish_name_of(row), 'excluded fish, skipped')
            continue
        if (row['date'], row['fish']) in cfg.SKIP_FISH:
            print(fish_name_of(row), 'in SKIP_FISH, skipped')
            continue
        try:
            register_fish(row)
        except Exception:
            print(fish_name_of(row), 'FAILED', flush=True)
            traceback.print_exc()
            failed.append(fish_name_of(row))
    print('finished, failed fish:', failed, flush=True)
