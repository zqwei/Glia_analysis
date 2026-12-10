"""Process one recording from raw frames to cells.

    python run_recording.py 20261027 fish01

Stages (each one is skipped if its result is already there, so a stopped run can be started again):
  1. copy        raw frames and reference stack to /scratch                     (copy_recording.py)
  2. template    reference stack -> template, brain mask, tiles to segment
  3. register    rigid 3D registration of every block of 5 frames to the template
  4. qc          bad blocks, coverage -> which plane is usable in which frame
  5. slabs       for every slab of planes: correct the frames, find the cells tile by tile
  6. combine     all cells in two files; the sparse cells and the small results are copied to save_dir
                 (the full cell_raw_dff.npz stays in the scratch folder: /nrs is nearly full)

For a quick test:  --frames 600 --slabs 4 --tiles 40   (first 600 frames, one slab, 40 tiles)
Every stage writes how long it took to run_log.txt.
"""
import argparse
import os
import shutil
import time

import numpy as np

from apply import source_planes_needed          # noqa: F401  (checked at import time)
from copy_recording import CSV_PATH, run_dir_of
from parallel import choose_n_workers, run_parallel
from prep import FULL_SHAPE, FUNC_Z_UM, PADDED_Y, imaging_rate_hz, list_volume_files, read_recording
from block_checks import check_blocks, combine_checks
from qc import coverage_per_plane, find_bad_blocks, find_bad_blocks_permissive, held_out_frames, plane_frame_validity
from registration import (BlockResults, build_template, build_template_full_resolution, make_chains,
                          params_for_frames, register_and_save_blocks, block_result_file, rigid_matrix_um, volume_center_um)
from runlog import log_stage
from stage import check_free_space
from segment import (brain_mask_from_template, combine_tiles, make_frame_chunks, segment_tile,
                     select_tiles, write_slab_chunk)

# ---- settings -------------------------------------------------------------------------------
BLOCK_SIZE = 5               # frames that are averaged for one registration
BLOCKS_PER_TASK = 2          # neighbouring blocks that one worker registers one after another (a task)
N_SLABS = 8                  # the 81 planes are cut into this many slabs (about 10 planes each)
MIN_COVERAGE = 0.9           # a plane is usable in a frame if at least this fraction of its brain was imaged
MIN_BRAIN_SIGNAL = 10.0      # template counts above the offset: a voxel with less is not brain
BASELINE_WINDOW = 600        # frames (5 min at 2 Hz) of the running 20th percentile used for detrending
DT = 3                       # cells are found on every 3rd good frame
HOLD_OUT_AFTER_DRUG_S = 300  # not used for finding the cells: from the drug on until this long after the drug off (and large z drifts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('date'); parser.add_argument('fish')
    parser.add_argument('--frames', type=int, default=None, help='use only the first N frames (test)')
    parser.add_argument('--slabs', type=str, default=None, help='only these slabs, e.g. 3,4 (test)')
    parser.add_argument('--tiles', type=int, default=None, help='only N tiles per slab (test)')
    args = parser.parse_args()

    rec = read_recording(CSV_PATH, args.date, args.fish)
    run_dir = run_dir_of(args.date, args.fish)
    test = args.frames is not None or args.slabs is not None or args.tiles is not None
    work_dir = run_dir + '/test' if test else run_dir          # a test never touches the real results
    os.makedirs(work_dir, exist_ok=True)
    results_dir = work_dir + '/cells'
    slab_dir = work_dir + '/slab_tmp'

    volume_files = list_volume_files(run_dir + '/imaging')
    if args.frames is not None:
        volume_files = volume_files[:args.frames]
    n_frames = len(volume_files)
    print(f'{args.date} {args.fish}: {n_frames} frames, work dir {work_dir}', flush=True)

    # ---- 2. template ---------------------------------------------------------------------------
    template_file = f'{run_dir}/template_ds4.npy'
    full_template_file = f'{run_dir}/template_full.npy'
    ref_files = list_volume_files(run_dir + '/ref_stack')
    if not os.path.exists(template_file):
        start = time.time()
        template, stack_params = build_template(ref_files, choose_n_workers(8, max_workers=10))
        np.save(f'{run_dir}/ref_stack_params.npy', stack_params)
        np.save(template_file, template)
        log_stage(run_dir, 'template', time.time() - start, f'{template.shape}')
    template = np.load(template_file)
    if not os.path.exists(full_template_file):
        start = time.time()
        template_full = build_template_full_resolution(ref_files, np.load(f'{run_dir}/ref_stack_params.npy'),
                                                       choose_n_workers(12, max_workers=10))
        np.save(full_template_file, template_full.astype(np.float16))
        log_stage(run_dir, 'template_full_resolution', time.time() - start, f'{template_full.shape}')
    template_full = np.load(full_template_file).astype(np.float32)
    mask_ds = brain_mask_from_template(template)
    mask_full = brain_mask_from_template(template_full)        # same rule (above the 40th percentile of the z-max image)
    selected_tiles = select_tiles(template, mask_ds)           # (81, 18, 32) bool
    brain_mask_full = np.zeros((PADDED_Y, FULL_SHAPE[2]), dtype=bool)
    brain_mask_full[:FULL_SHAPE[1]] = mask_full
    np.save(f'{work_dir}/brain_mask_full.npy', brain_mask_full)
    np.save(f'{work_dir}/selected_tiles.npy', selected_tiles)
    np.save(f'{work_dir}/brain_mask_ds.npy', mask_ds)

    # ---- 3. registration -----------------------------------------------------------------------
    results_file = f'{work_dir}/block_results.npz'
    if not os.path.exists(results_file):
        start = time.time()
        tasks = make_chains([(0, n_frames)], BLOCK_SIZE, BLOCKS_PER_TASK)
        block_dir = f'{work_dir}/registration_blocks'          # one small file per block, written when the block is done
        os.makedirs(block_dir, exist_ok=True)
        run_parallel(register_and_save_blocks, tasks, choose_n_workers(6), description='registering',
                     volume_files=volume_files, template_file=template_file, block_dir=block_dir,
                     block_size=BLOCK_SIZE, mode='independent')
        all_blocks = [BlockResults.load(block_result_file(block_dir, start)) for task in tasks for start in task]
        BlockResults.join(all_blocks).save(results_file)
        log_stage(work_dir, 'register', time.time() - start, f'{n_frames} frames, {sum(len(t) for t in tasks)} blocks')
    results = BlockResults.load(results_file)

    # ---- 4. quality control ----------------------------------------------------------------------
    center = volume_center_um(FULL_SHAPE)
    matrices = np.array([rigid_matrix_um(p, center) for p in results.params])
    if np.isnan(results.coverage).any():                       # how much of the brain is inside the imaged volume
        start = time.time()
        brain_mask_3d = mask_ds[None] & (template >= MIN_BRAIN_SIGNAL)
        results.coverage = np.array([coverage_per_plane(m, brain_mask_3d) for m in matrices])
        results.save(results_file)
        log_stage(work_dir, 'coverage', time.time() - start, f'{len(matrices)} blocks')
    # the block checks need the frames once more (one small file per block, resumable)
    checks_file = f'{work_dir}/block_checks.npz'
    if not os.path.exists(checks_file):
        start = time.time()
        block_dir = f'{work_dir}/block_checks'
        os.makedirs(block_dir, exist_ok=True)
        tasks = [list(range(i, min(i + 2, len(results.score)))) for i in range(0, len(results.score), 2)]
        run_parallel(check_blocks, tasks, choose_n_workers(4), description='block checks', volume_files=volume_files,
                     template_file=template_file, block_starts=results.block_starts, all_params=results.params,
                     check_dir=block_dir)
        own_corr, neighbour_corr, bright_corr, bright_shift = combine_checks(block_dir, results.block_starts)
        np.savez(checks_file, own_corr=own_corr, neighbour_corr=neighbour_corr, bright_corr=bright_corr,
                 bright_shift=bright_shift)
        log_stage(work_dir, 'block_checks', time.time() - start, f'{len(results.score)} blocks')
    checks = np.load(checks_file)

    # strict rules (jump, fast motion, ...): saved as post-hoc labels, not used for finding the cells
    bad_strict, reasons_strict = find_bad_blocks(results, matrices)
    valid_strict = plane_frame_validity(results.block_starts, bad_strict, results.coverage, n_frames, BLOCK_SIZE, MIN_COVERAGE)
    np.save(f'{work_dir}/bad_block_strict.npy', bad_strict)
    np.save(f'{work_dir}/bad_block_reasons_strict.npy', reasons_strict)
    np.save(f'{work_dir}/valid_plane_frame_strict.npy', valid_strict)
    # permissive rules: used for choosing the frames on which the cells are found
    bad_block, reasons = find_bad_blocks_permissive(checks['own_corr'], checks['bright_corr'][:, 0], checks['neighbour_corr'])
    valid_permissive = plane_frame_validity(results.block_starts, bad_block, results.coverage, n_frames,
                                            BLOCK_SIZE, MIN_COVERAGE)
    # the drug application, 5 minutes after it, and the large z drifts are not used for finding the cells (the traces are still computed)
    held_out = held_out_frames(n_frames, imaging_rate_hz(run_dir + '/imaging'), results.block_starts, results.params[:, 5],
                               rec.drug_start_s, rec.drug_end_s, HOLD_OUT_AFTER_DRUG_S)
    valid_plane_frame = valid_permissive & ~held_out[:, None]
    np.save(f'{work_dir}/valid_plane_frame_permissive.npy', valid_permissive)
    np.save(f'{work_dir}/held_out_frames.npy', held_out)
    np.save(f'{work_dir}/bad_block.npy', bad_block)
    np.save(f'{work_dir}/bad_block_reasons.npy', reasons)
    np.save(f'{work_dir}/valid_plane_frame.npy', valid_plane_frame)
    log_stage(work_dir, 'qc', 0.0, f'permissive: bad blocks {bad_block.sum()} of {len(bad_block)}, usable plane-frames '
              f'{valid_permissive.mean() * 100:.1f} %, held out {held_out.mean() * 100:.0f} % of the frames -> {valid_plane_frame.mean() * 100:.1f} %; strict (post-hoc): bad blocks {bad_strict.sum()}, usable plane-frames '
              f'{valid_strict.mean() * 100:.1f} %')

    # ---- 5. slabs: correct the frames and find the cells -------------------------------------------------
    params_per_frame = params_for_frames(np.arange(n_frames), results)
    chunks = make_frame_chunks(n_frames)
    slabs = np.array_split(np.arange(FULL_SHAPE[0]), N_SLABS)
    wanted = range(N_SLABS) if args.slabs is None else [int(s) for s in args.slabs.split(',')]
    for slab_number in wanted:
        planes = [int(p) for p in slabs[slab_number]]
        done_marker = f'{work_dir}/slab_{slab_number}_done.txt'
        if os.path.exists(done_marker):
            continue
        os.makedirs(slab_dir, exist_ok=True)

        start = time.time()
        run_parallel(write_slab_chunk, chunks, choose_n_workers(8), description=f'slab {slab_number} frames',
                     volume_files=volume_files, params_per_frame=params_per_frame, planes=planes, slab_dir=slab_dir)
        log_stage(work_dir, f'slab{slab_number}_correct', time.time() - start,
                  f'planes {planes[0]}-{planes[-1]}, {n_frames} frames')

        start = time.time()
        jobs = [(z, row, col) for z in planes for row, col in zip(*np.nonzero(selected_tiles[z]))]
        if args.tiles is not None:
            jobs = [jobs[i] for i in np.linspace(0, len(jobs) - 1, args.tiles).astype(int)]
        jobs = [(int(z), int(r), int(c)) for z, r, c in jobs]
        os.makedirs(results_dir, exist_ok=True)
        tile_stats = run_parallel(segment_tile, jobs, choose_n_workers(4), description=f'slab {slab_number} tiles',
                                  run_dir=work_dir, slab_dir=slab_dir, results_dir=results_dir, n_chunks=len(chunks),
                                  baseline_window=min(BASELINE_WINDOW, n_frames // 3), dt=DT,
                                  min_good_frames=min(1500, n_frames // 2))
        tile_stats = np.array(tile_stats, dtype=np.float64)           # plane, row, col, code, cells, good frames, seconds
        np.save(f'{work_dir}/tile_stats_slab{slab_number}.npy', tile_stats)
        log_stage(work_dir, f'slab{slab_number}_segment', time.time() - start,
                  f'{len(jobs)} tiles, {int(tile_stats[:, 4].sum())} cells, {int((tile_stats[:, 3] == 3).sum())} errors, '
                  f'tile time median {np.median(tile_stats[:, 6]):.0f} s')
        shutil.rmtree(slab_dir)
        open(done_marker, 'w').write('done\n')

    # ---- 6. combine and save -----------------------------------------------------------------------
    if args.slabs is None:
        start = time.time()
        n_cells, n_cells_sparse = combine_tiles(results_dir, work_dir + '/', sparse_only=True)
        log_stage(work_dir, 'combine', time.time() - start, f'{n_cells_sparse} cells (sparse file)')
        os.makedirs(rec.save_dir, exist_ok=True)
        names = ['template_ds4.npy', 'template_full.npy', 'ref_stack_params.npy', 'brain_mask_ds.npy', 'block_results.npz', 'bad_block.npy', 'bad_block_reasons.npy',
                     'valid_plane_frame.npy', 'valid_plane_frame_permissive.npy', 'held_out_frames.npy', 'bad_block_strict.npy', 'bad_block_reasons_strict.npy', 'valid_plane_frame_strict.npy',
                     'block_checks.npz', 'run_log.txt', 'cell_raw_dff_sparse.npz'] + \
                    [f'tile_stats_slab{s}.npy' for s in range(N_SLABS)]
        sources = [f'{work_dir}/{name}' if os.path.exists(f'{work_dir}/{name}') else f'{run_dir}/{name}' for name in names]
        sources = [source for source in sources if os.path.exists(source)]
        check_free_space(rec.save_dir, sum(os.path.getsize(source) for source in sources))     # stops if /nrs would get too full
        for source in sources:
            shutil.copy2(source, rec.save_dir)
        print('results copied to', rec.save_dir, flush=True)


if __name__ == '__main__':
    main()
