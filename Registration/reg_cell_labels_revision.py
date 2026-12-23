"""Z-Brain region of every cell of a revision fish.

cell_center_registered.npy (z, y, x in atlas voxels, same rows as cell_center.npy) is looked up in the Z-Brain label volume
atlas_label_mat (170 x 1325 x 2509): every voxel has a label id, and the sparse matrix mask_mat tells which regions a label id belongs to
(a cell can be in several regions: a region and its parents).

Saved in the save_dir of the data list: cell_zbrain_regions.npz
  region_names  (294,)           Z-Brain names, e.g. 'Mesencephalon - Tecum Neuropil' (the typo "Tecum" is in the atlas)
  indptr, indices, shape         the cells x regions membership as a sparse matrix (scipy csr): cell i is in the regions indices[indptr[i]:indptr[i + 1]]
  label_id      (cells,)         label id of the voxel of the cell, -1: the cell is outside of the label volume
  inside        (cells,)         the cell is inside of the label volume

python reg_cell_labels_revision.py 20261111 fish00
In python:  from reg_cell_labels_revision import load_regions, cells_in_region
            membership, names = load_regions(save_dir);  tectum = cells_in_region(membership, names, 'tec', 'neuropil')
"""
import csv
import glob
import sys
import zipfile

import numpy as np
from scipy import sparse

CSV_PATH = '/groups/ahrens/home/weiz/Projects/Glia_analysis/Datalists/data_list_revision.csv'
ATLAS = '/nrs/ahrens/Ziqiang/Atlas/ZBrain/atlas_label_mat.npz'


def memmap_member(npz_path, name):
    """An uncompressed array of an npz file as a memory map (the 4.5 GB label volume is not loaded)."""
    info = zipfile.ZipFile(npz_path).getinfo(name + '.npy')
    with open(npz_path, 'rb') as f:
        f.seek(info.header_offset)
        header = f.read(30)
        f.seek(info.header_offset + 30 + int.from_bytes(header[26:28], 'little') + int.from_bytes(header[28:30], 'little'))
        version = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(f)
        offset = f.tell()
    return np.memmap(npz_path, dtype=dtype, mode='r', offset=offset, shape=shape, order='F' if fortran else 'C')


def save_dir_of(date, fish):
    with open(CSV_PATH, newline='') as f:
        for row in csv.DictReader(f):
            if row['date'] == date and row['fish'] == fish:
                return row['save_dir']
    raise KeyError(f'{date} {fish} is not in the data list')


def compute_regions(save_dir):
    atlas = np.load(ATLAS, allow_pickle=True)
    region_names = atlas['mask_labels']
    mask_mat = sparse.csc_matrix((atlas['mask_data'], atlas['mask_ir'], atlas['mask_jc']), shape=atlas['shape']).tocsr()   # (label ids, regions)
    volume = memmap_member(ATLAS, 'atlas_label_mat')

    registered = np.load(f'{save_dir}/cell_center_registered.npy')               # (cells, 3): z, y, x in atlas voxels
    index = np.rint(registered).astype(int)
    inside = ~np.isnan(registered).any(axis=1) & np.all((index >= 0) & (index < np.array(volume.shape)), axis=1)
    label_id = np.full(len(registered), -1, dtype=np.int64)
    where = np.where(inside)[0]
    label_id[where] = volume[index[where, 0], index[where, 1], index[where, 2]]

    unique_ids, inverse = np.unique(label_id[where], return_inverse=True)
    per_id = mask_mat[unique_ids]                                                  # regions of every label id that occurs
    membership = sparse.csr_matrix((len(registered), len(region_names)), dtype=np.uint8)
    rows = sparse.csr_matrix(per_id[inverse])                                      # one row per cell that is inside
    membership = sparse.csr_matrix((rows.data > 0, rows.indices, rows.indptr), shape=rows.shape)
    # put the rows of the cells that are inside at their cell numbers
    expand = sparse.csr_matrix((np.ones(len(where), dtype=np.uint8), (where, np.arange(len(where)))), shape=(len(registered), len(where)))
    membership = (expand @ membership.astype(np.uint8)).tocsr()
    membership.data[:] = 1
    np.savez(f'{save_dir}/cell_zbrain_regions.npz', region_names=region_names, indptr=membership.indptr, indices=membership.indices,
             shape=np.array(membership.shape), label_id=label_id, inside=inside)
    return membership, region_names, inside


def load_regions(save_dir):
    """The cells x regions membership (scipy csr, 1 = the cell is in the region) and the region names."""
    f = np.load(f'{save_dir}/cell_zbrain_regions.npz', allow_pickle=True)
    shape = tuple(f['shape'])
    membership = sparse.csr_matrix((np.ones(len(f['indices']), dtype=np.uint8), f['indices'], f['indptr']), shape=shape)
    return membership, f['region_names']


def cells_in_region(membership, region_names, *words):
    """Boolean (cells,): the cell is in a region whose name contains all the words (case ignored), e.g. 'tec', 'neuropil'."""
    wanted = [j for j, name in enumerate(region_names) if all(w.lower() in str(name).lower() for w in words)]
    return np.asarray(membership[:, wanted].sum(axis=1)).ravel() > 0


if __name__ == '__main__':
    save_dir = save_dir_of(sys.argv[1], sys.argv[2])
    membership, names, inside = compute_regions(save_dir)
    print(f'{inside.sum()} of {len(inside)} cells are inside the label volume; saved {save_dir}/cell_zbrain_regions.npz')
    counts = np.asarray(membership.sum(axis=0)).ravel()
    for j in np.argsort(counts)[::-1][:10]:
        print(f'  {counts[j]:7d}  {names[j]}')
