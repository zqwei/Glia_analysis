"""Cell centres of the revision fish in atlas coordinates.

    python reg_points_revision.py                       all fish of the data list
    python reg_points_revision.py 20261108 fish01       one fish
    python reg_points_revision.py --check 20261108 fish01
        compare the chain with greedy's own resliced images (needs the work folder)

Core algorithm of reg_points_neuron.py, written with plain numpy:

    cell centre in the functional image (z, y, x pixels of cell_center.npy)
      -> micrometres, through the functional -> high-res matrix (identity for these fish)
      -> pixel of the high-res stack that was sent to greedy (block mean, 2 um planes, flips)
      -> deformable step:  p + displacement(p), with the x and y of the displacement negated
         (greedy writes the field in RAS), then the atlas affine
      -> pixel of the atlas that was sent to greedy -> pixel of the full resolution atlas

Needs, in <save_dir>/registration/:
    sample_parameters.npz, fimg_fix_affine.mat, atlas_fix_affine.mat, atlas_fix_wrap_mat.nii.gz
and <save_dir>/cell_center.npy.

Output in <save_dir>, one row per row of cell_center.npy (cells outside the atlas are kept):
    cell_center_registered.npy      (z, y, x) in pixels of the full resolution atlas (0.406 um xy, 2 um z)
    cell_center_registered_um.npy   (z, y, x) in micrometres
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

import reg_revision_settings as cfg
from reg_prepare_revision import fish_name_of, read_data_list

# greedy writes the displacement field in RAS: x and y of the vectors have the opposite sign
# of the physical (LPS) displacement. Tested against greedy's own reslice (see --check).
DISPLACEMENT_SIGN = np.array([-1.0, -1.0, 1.0])


def read_matrix(path):
    return np.loadtxt(path)


def apply_matrix(matrix, points_um):
    """4x4 matrix applied to points (n, 3) given in micrometres."""
    return points_um @ matrix[:3, :3].T + matrix[:3, 3]


def functional_to_fix_index(cells_zyx, par, functional_to_fix_matrix):
    """Cell centres (z, y, x) in functional pixels -> pixel (x, y, z) of fix.nii.gz.

    fimg_fix_affine.mat maps points of the high-res stack to points of the functional image,
    so its inverse is applied here.
    """
    func_vox = par['fimg_vox'][:3]
    fix_vox = par['fix_vox'][:3]
    xy_down = float(par['xy_down'])
    ref_z_um = float(par['ref_z_um'])
    fix_shape = np.array([par['fix_range'][0][1], par['fix_range'][1][1], par['fix_range'][2][1]])

    z, y, x = cells_zyx.T
    func_um = np.vstack([x, y, z]).T * func_vox
    ref_um = apply_matrix(np.linalg.inv(functional_to_fix_matrix), func_um)

    # the centre of a fix pixel is not the first full resolution pixel of its block:
    # xy: block mean of xy_down pixels, z: pairs of planes (1 um -> 2 um)
    xy_shift_um = (xy_down - 1) / 2 * func_vox[0]
    z_shift_um = 0.5 * (fix_vox[2] / ref_z_um - 1) * ref_z_um
    shift_um = np.array([xy_shift_um, xy_shift_um, z_shift_um])
    fix_index = (ref_um - shift_um) / fix_vox

    flip_xyz = par['flip_xyz']
    for axis in range(3):
        if flip_xyz[axis]:
            fix_index[:, axis] = fix_shape[axis] - 1 - fix_index[:, axis]
    return fix_index


def fix_index_to_atlas_index(fix_index, par, atlas_affine, displacement):
    """Pixel (x, y, z) of fix.nii.gz -> pixel (x, y, z) of altas.nii.gz (deformable, then affine)."""
    fix_vox = par['fix_vox'][:3]
    atlas_vox = par['atlas_vox'][:3]
    shift = np.zeros_like(fix_index)
    for axis in range(3):
        shift[:, axis] = map_coordinates(displacement[..., axis], fix_index.T, order=1,
                                         mode='nearest')
    point_um = fix_index * fix_vox + shift * DISPLACEMENT_SIGN
    atlas_um = apply_matrix(atlas_affine, point_um)
    return atlas_um / atlas_vox


def atlas_index_to_full_resolution(atlas_index, par):
    """Pixel of the block-mean atlas (x, y, z) -> pixel (z, y, x) of the full resolution atlas."""
    xy_down = float(par['xy_down'])
    x_start = float(par['atlas_x_start'])
    centre_of_block = (xy_down - 1) / 2
    x = atlas_index[:, 0] * xy_down + centre_of_block + x_start
    y = atlas_index[:, 1] * xy_down + centre_of_block
    z = atlas_index[:, 2]
    return np.vstack([z, y, x]).T


def read_displacement(path):
    field = np.asarray(nib.load(path).dataobj).squeeze().astype('float32')
    return field                                  # (x, y, z, 3), in micrometres


def register_cells(row):
    name = fish_name_of(row)
    reg_dir = os.path.join(row['save_dir'], 'registration')
    par = np.load(os.path.join(reg_dir, 'sample_parameters.npz'))
    functional_to_fix = read_matrix(os.path.join(reg_dir, 'fimg_fix_affine.mat'))
    atlas_affine = read_matrix(os.path.join(reg_dir, 'atlas_fix_affine.mat'))
    displacement = read_displacement(os.path.join(reg_dir, 'atlas_fix_wrap_mat.nii.gz'))
    cells = np.load(os.path.join(row['save_dir'], 'cell_center.npy'))

    fix_index = functional_to_fix_index(cells, par, functional_to_fix)
    atlas_index = fix_index_to_atlas_index(fix_index, par, atlas_affine, displacement)
    full_index = atlas_index_to_full_resolution(atlas_index, par)

    atlas_shape = np.array([par['atlas_range'][2][1],
                            par['atlas_range'][1][1] * float(par['xy_down']),
                            par['atlas_range'][0][1] * float(par['xy_down'])])
    inside = np.all((full_index >= 0) & (full_index < atlas_shape), axis=1)
    micrometres = full_index * np.array([par['atlas_vox'][2], par['fimg_vox'][0],
                                         par['fimg_vox'][0]])
    np.save(os.path.join(row['save_dir'], 'cell_center_registered.npy'), full_index)
    np.save(os.path.join(row['save_dir'], 'cell_center_registered_um.npy'), micrometres)
    print('%s: %d cells, %.1f %% inside the atlas' % (name, len(cells), 100 * inside.mean()),
          flush=True)


def check_fish(row):
    """Compare the chain with what greedy did, on the images of the work folder.

    1. fix -> atlas: for voxels of the high-res stack the atlas value at the mapped position must
       equal atlas_fix_wrap.nii.gz (the atlas resliced by greedy): correlation 1.000
    2. functional -> fix: Y_ave (block mean) against the high-res stack at the mapped position
       (about 0.9; a wrong flip or offset gives much less)
    """
    name = fish_name_of(row)
    work = cfg.WORK_ROOT + '/' + name + '/'
    reg_dir = os.path.join(row['save_dir'], 'registration')
    par = np.load(os.path.join(reg_dir, 'sample_parameters.npz'))
    atlas_affine = read_matrix(os.path.join(reg_dir, 'atlas_fix_affine.mat'))
    functional_to_fix = read_matrix(os.path.join(reg_dir, 'fimg_fix_affine.mat'))
    displacement = read_displacement(os.path.join(reg_dir, 'atlas_fix_wrap_mat.nii.gz'))
    fix = np.asarray(nib.load(work + 'fix.nii.gz').dataobj).astype('float32')
    atlas = np.asarray(nib.load(work + 'altas.nii.gz').dataobj).astype('float32')
    atlas_in_fix = np.asarray(nib.load(work + 'atlas_fix_wrap.nii.gz').dataobj)
    random = np.random.default_rng(0)

    margin = 12
    inside = np.argwhere(fix > 0.3)
    keep = np.all((inside > margin) & (inside < np.array(fix.shape) - margin), axis=1)
    inside = inside[keep]
    voxels = inside[random.choice(len(inside), 3000, replace=False)]
    atlas_index = fix_index_to_atlas_index(voxels.astype(float), par, atlas_affine, displacement)
    mapped = map_coordinates(atlas, atlas_index.T, order=1, mode='constant', cval=0)
    greedy = atlas_in_fix[voxels[:, 0], voxels[:, 1], voxels[:, 2]]
    print('%s  fix -> atlas   corr with greedy reslice: %.4f' %
          (name, np.corrcoef(mapped, greedy)[0, 1]))

    y_ave = np.load(os.path.join(row['save_dir'], 'Y_ave.npy'), mmap_mode='r')
    y_ave = np.array(y_ave[..., 0], dtype='float32')
    down = int(par['xy_down'])
    n_z, n_y, n_x = y_ave.shape
    small = y_ave[:, :n_y // down * down, :n_x // down * down]
    small = small.reshape(n_z, n_y // down, down, n_x // down, down).mean(axis=(2, 4))
    candidates = np.argwhere(small > np.percentile(small, 70))
    near_edge = (candidates[:, 1] < 15) | (candidates[:, 1] > small.shape[1] - 15)
    near_edge = near_edge | (candidates[:, 2] < 15) | (candidates[:, 2] > small.shape[2] - 15)
    candidates = candidates[~near_edge]
    picked = candidates[random.choice(len(candidates), 3000, replace=False)]
    centres_zyx = np.vstack([picked[:, 0], picked[:, 1] * down + (down - 1) / 2,
                             picked[:, 2] * down + (down - 1) / 2]).T
    fix_index = functional_to_fix_index(centres_zyx, par, functional_to_fix)
    values = map_coordinates(fix, fix_index.T, order=1, mode='nearest')
    print('%s  functional -> fix   corr of Y_ave with the high-res stack: %.3f' %
          (name, np.corrcoef(values, small[tuple(picked.T)])[0, 1]))


if __name__ == '__main__':
    arguments = sys.argv[1:]
    check = len(arguments) > 0 and arguments[0] == '--check'
    if check:
        arguments = arguments[1:]
    for row in read_data_list():
        if len(arguments) == 2 and (row['date'], row['fish']) != (arguments[0], arguments[1]):
            continue
        if row['excluded_fish'] == 'T' or (row['date'], row['fish']) in cfg.SKIP_FISH:
            continue
        if check:
            check_fish(row)
        else:
            register_cells(row)
