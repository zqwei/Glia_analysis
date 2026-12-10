"""Step 4: quality control of the registration and the choice of bad frames.

How well does a registered block match the template?
  * score          global correlation (computed in registration.py)
  * tile_ncc       correlation inside small tiles, the lowest 10 % -> local misfit
  * tile_shift_um  xy shift that is still left inside small tiles after the rigid correction
                   -> deformation that a rigid transform cannot remove
"""
import numpy as np
from scipy.ndimage import median_filter
from skimage.registration import phase_cross_correlation

from prep import FULL_SHAPE, FUNC_Z_UM, XY_DOWNSAMPLE, XY_UM

N_Z_SLABS = 3
N_TILES_Y = 4
N_TILES_X = 6
MIN_TILE_SIGNAL = 5.0   # tiles darker than this (counts above offset) are ignored


def tile_scores(template, corrected, pixel_um):
    """Compare template and corrected block in small 3D tiles.
    Returns (10th percentile of tile correlations, 90th percentile of tile xy shifts in um)."""
    z_edges = np.linspace(0, template.shape[0], N_Z_SLABS + 1).astype(int)
    y_edges = np.linspace(0, template.shape[1], N_TILES_Y + 1).astype(int)
    x_edges = np.linspace(0, template.shape[2], N_TILES_X + 1).astype(int)

    correlations = []
    shifts_um = []
    for z0, z1 in zip(z_edges[:-1], z_edges[1:]):
        for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
            for x0, x1 in zip(x_edges[:-1], x_edges[1:]):
                tile_a = template[z0:z1, y0:y1, x0:x1]
                tile_b = corrected[z0:z1, y0:y1, x0:x1]
                if tile_a.mean() < MIN_TILE_SIGNAL or tile_b.mean() < MIN_TILE_SIGNAL:
                    continue
                correlations.append(np.corrcoef(tile_a.ravel(), tile_b.ravel())[0, 1])
                # xy shift from the z-mean projections of the tile
                shift_px, _, _ = phase_cross_correlation(tile_a.mean(axis=0), tile_b.mean(axis=0),
                                                         upsample_factor=10)
                shifts_um.append(np.hypot(*shift_px) * pixel_um)

    if len(correlations) == 0:
        return np.nan, np.nan
    return np.percentile(correlations, 10), np.percentile(shifts_um, 90)


def tile_shift_vectors(template, corrected, pixel_um):
    """The xy shift (um) that is left between the template and a registered block, tile by tile.
    A rigid transform moves everything together, so a pattern in these shifts (different directions in different
    parts of the brain) means that the brain is deformed. Returns (n_z_slabs, tiles in y, tiles in x, 2) with the
    shift in y and x; NaN for tiles that are dark."""
    z_edges = np.linspace(0, template.shape[0], N_Z_SLABS + 1).astype(int)
    y_edges = np.linspace(0, template.shape[1], N_TILES_Y + 1).astype(int)
    x_edges = np.linspace(0, template.shape[2], N_TILES_X + 1).astype(int)
    shifts = np.full((N_Z_SLABS, N_TILES_Y, N_TILES_X, 2), np.nan)
    for i, (z0, z1) in enumerate(zip(z_edges[:-1], z_edges[1:])):
        for j, (y0, y1) in enumerate(zip(y_edges[:-1], y_edges[1:])):
            for k, (x0, x1) in enumerate(zip(x_edges[:-1], x_edges[1:])):
                tile_a = template[z0:z1, y0:y1, x0:x1]
                tile_b = corrected[z0:z1, y0:y1, x0:x1]
                if tile_a.mean() < MIN_TILE_SIGNAL or tile_b.mean() < MIN_TILE_SIGNAL:
                    continue
                shift_px, _, _ = phase_cross_correlation(tile_a.mean(axis=0), tile_b.mean(axis=0), upsample_factor=10)
                shifts[i, j, k] = shift_px * pixel_um
    return shifts


# ---- rules that mark a block as bad -----------------------------------------------
def robust_low(values, n_mad=6.0):
    """True where a value is far BELOW the typical value (median - n_mad * MAD)."""
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median)) * 1.4826 + 1e-6
    return values < median - n_mad * mad


def motion_jump(params, window=31, max_shift_um=5.0, max_rotation_deg=0.5):
    """True where the transform differs a lot from the running median of its neighbours.
    The window is in blocks (31 blocks of 5 frames at 2 Hz = about 77 s): short enough to follow
    the slow drift of the fish, long enough that a brief excursion (e.g. the brain moving by
    tens of um when the drug is added) does not drag the median along with it."""
    running = np.array([median_filter(params[:, i], size=window, mode='nearest')
                        for i in range(6)]).T
    rotation_deg = np.degrees(np.abs(params[:, :3] - running[:, :3])).max(axis=1)
    shift_um = np.linalg.norm(params[:, 3:] - running[:, 3:], axis=1)
    return (rotation_deg > max_rotation_deg) | (shift_um > max_shift_um)


def robust_high(values, n_mad=6.0):
    """True where a value is far ABOVE the typical value (median + n_mad * MAD).
    Used for the local shift left after registration: a few um is normal for every block
    (noise of the measurement), only a clear increase means deformation."""
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median)) * 1.4826 + 1e-6
    return values > median + n_mad * mad


def in_time_window(block_starts, block_size, rate_hz, start_s, end_s, margin_s=0.0):
    """True for blocks that overlap [start_s - margin_s, end_s + margin_s] (seconds)."""
    block_begin_s = block_starts / rate_hz
    block_end_s = (block_starts + block_size) / rate_hz
    return (block_end_s > start_s - margin_s) & (block_begin_s < end_s + margin_s)


# ---- how fast does the brain move, and how much of it is inside the imaged volume ----------
def block_speed_um(matrices):
    """How far the transform changes from one block to the next, in um at the edge of the brain.
    Averaging 5 frames and using one transform for them is only accurate if the brain hardly
    moves within a block, so a large value means that the frames of this block are blurred.

    matrices : (n_blocks, 4, 4) rigid transforms in um, of neighbouring blocks (in time order)
    """
    z, y, x = FULL_SHAPE
    extent = np.array([x * XY_UM, y * XY_UM, z * FUNC_Z_UM])
    corners = np.array([[i, j, k, 1.0] for i in (0.2, 0.8) for j in (0.2, 0.8) for k in (0.2, 0.8)])
    corners[:, :3] *= extent                                                   # 8 points inside the volume
    moved = np.einsum('bij,cj->bci', matrices, corners)[:, :, :3]               # (n_blocks, 8, 3)
    step = np.linalg.norm(np.diff(moved, axis=0), axis=2).max(axis=1)          # (n_blocks - 1,)
    speed = np.zeros(len(matrices))
    speed[1:] = step                                                           # change from the previous block
    speed[:-1] = np.maximum(speed[:-1], step)                                  # ... or to the next block
    return speed


def coverage_per_plane(matrix_um, brain_mask, pixel_step=3):
    """Fraction of the brain of every template plane that lies inside the imaged volume of the frame.

    matrix_um  : 4x4 transform of the block (template position -> position in the frame, um)
    brain_mask : (n_planes, 286, 512) True for the brain voxels of the template
    pixel_step : only every 3rd pixel in each direction is tested (faster, the fraction is the same)
    Returns one number per plane, 1 = the whole brain of that plane was imaged.
    A plane without any brain gets 1: nothing is lost there.
    """
    pixel_um = XY_UM * XY_DOWNSAMPLE
    first_center_um = (XY_DOWNSAMPLE - 1) / 2 * XY_UM
    limits_low = -0.5 * np.array([XY_UM, XY_UM, FUNC_Z_UM])                      # the imaged volume,
    limits_high = (np.array(FULL_SHAPE[::-1]) - 0.5) * np.array([XY_UM, XY_UM, FUNC_Z_UM])   # edge of the outer pixels
    coverage = np.ones(len(brain_mask))
    for plane in range(len(brain_mask)):
        rows, cols = np.nonzero(brain_mask[plane][::pixel_step, ::pixel_step])
        if len(rows) == 0:
            continue
        x_um = first_center_um + cols * pixel_step * pixel_um
        y_um = first_center_um + rows * pixel_step * pixel_um
        points = np.stack([x_um, y_um, np.full(len(x_um), plane * FUNC_Z_UM), np.ones(len(x_um))])
        source = (matrix_um @ points)[:3].T
        inside = np.all((source >= limits_low) & (source <= limits_high), axis=1)
        coverage[plane] = inside.mean()
    return coverage


def plane_frame_validity(block_starts, bad_block, coverage, n_frames, block_size, min_coverage=0.9):
    """Which plane can be used in which frame? Returns a bool array (n_frames, n_planes).
    A plane is usable if its block is not bad and at least `min_coverage` of its brain was imaged.
    Frames after the last block use the last block."""
    which_block = np.searchsorted(block_starts, np.arange(n_frames), side='right') - 1
    which_block = np.clip(which_block, 0, len(block_starts) - 1)
    usable_plane = (coverage >= min_coverage) & ~bad_block[:, None]               # (n_blocks, n_planes)
    return usable_plane[which_block]


# ---- all rules together ----------------------------------------------------------------------
RULE_NAMES = ('low correlation', 'bad tiles', 'local shift', 'jump', 'fast motion')
MAX_SPEED_UM = 4.0       # a block that moves more than this from its neighbour is blurred


def find_bad_blocks(results, matrices):
    """Mark the blocks that cannot be trusted. Returns (bad, reasons):
    bad     (n_blocks,)       True if any rule applies
    reasons (n_blocks, 5)     one column per rule, in the order of RULE_NAMES
    The blocks must be neighbours in time (one continuous range of frames)."""
    reasons = np.stack([robust_low(results.score),
                        robust_low(results.tile_ncc),
                        robust_high(results.tile_shift_um),
                        motion_jump(results.params),
                        block_speed_um(matrices) > MAX_SPEED_UM], axis=1)
    return reasons.any(axis=1), reasons


def tile_correlations(template, corrected):
    """Correlation between the template and a registered block in every tile (3 slabs x 4 x 6, like tile_shift_vectors).
    NaN for dark tiles."""
    z_edges = np.linspace(0, template.shape[0], N_Z_SLABS + 1).astype(int)
    y_edges = np.linspace(0, template.shape[1], N_TILES_Y + 1).astype(int)
    x_edges = np.linspace(0, template.shape[2], N_TILES_X + 1).astype(int)
    correlations = np.full((N_Z_SLABS, N_TILES_Y, N_TILES_X), np.nan)
    for i, (z0, z1) in enumerate(zip(z_edges[:-1], z_edges[1:])):
        for j, (y0, y1) in enumerate(zip(y_edges[:-1], y_edges[1:])):
            for k, (x0, x1) in enumerate(zip(x_edges[:-1], x_edges[1:])):
                tile_a = template[z0:z1, y0:y1, x0:x1]
                tile_b = corrected[z0:z1, y0:y1, x0:x1]
                if tile_a.mean() < MIN_TILE_SIGNAL or tile_b.mean() < MIN_TILE_SIGNAL:
                    continue
                correlations[i, j, k] = np.corrcoef(tile_a.ravel(), tile_b.ravel())[0, 1]
    return correlations


# ---- the permissive rule set (used for finding the cells) --------------------------------------------------
# Blocks are only called bad if the fit to the template drops sharply compared with the blocks around them, or if the
# neighbours' transform fits better than the block's own (a failed estimate). Fast but correctly followed movement,
# jitter inside a block, and slow drifts are NOT reasons: the corrected frames are fine then. Planes of which part of
# the brain is outside of the imaged volume are handled separately, plane by plane (coverage).
# The strict rule set (find_bad_blocks above: jump, fast motion, ...) is kept as post-hoc labels.
RULE_NAMES_PERMISSIVE = ('whole-brain correlation drop', 'bright-tile correlation drop', 'neighbours fit better')
BRIGHT_TILE_SIGNAL = 15.0     # template counts: tiles with less are dim, their estimates are unreliable
MIN_NEIGHBOUR_GAIN = 0.002    # the neighbours' transform must fit better by this much in correlation


def bright_tiles(template):
    """Which of the (3 slabs x 4 x 6) tiles of tile_shift_vectors have real signal in the template? Returns a bool array."""
    z_edges = np.linspace(0, template.shape[0], N_Z_SLABS + 1).astype(int)
    y_edges = np.linspace(0, template.shape[1], N_TILES_Y + 1).astype(int)
    x_edges = np.linspace(0, template.shape[2], N_TILES_X + 1).astype(int)
    signal = np.array([[[template[z0:z1, y0:y1, x0:x1].mean() for x0, x1 in zip(x_edges[:-1], x_edges[1:])]
                        for y0, y1 in zip(y_edges[:-1], y_edges[1:])] for z0, z1 in zip(z_edges[:-1], z_edges[1:])])
    return signal >= BRIGHT_TILE_SIGNAL


def sharp_drop(values, window=41, n_spreads=5.0):
    """True where a value is far below the running median of the blocks around it (window blocks)
    in units of the typical spread of that difference. This ignores slow drifts of the correlation."""
    difference = values - median_filter(values, size=window, mode='nearest')
    spread = 1.4826 * np.median(np.abs(difference - np.median(difference)))
    return difference < -n_spreads * spread


def find_bad_blocks_permissive(own_corr, bright_corr, neighbour_corr):
    """Returns (bad, reasons) with the columns in the order of RULE_NAMES_PERMISSIVE.
    own_corr / bright_corr : correlation with the template, whole brain / 10th percentile of the bright tiles
    neighbour_corr         : correlation when the median transform of the 3+3 neighbouring blocks is used instead
    The blocks must be neighbours in time (one continuous range of frames)."""
    reasons = np.stack([sharp_drop(own_corr), sharp_drop(bright_corr),
                        (neighbour_corr - own_corr) > MIN_NEIGHBOUR_GAIN], axis=1)
    return reasons.any(axis=1), reasons


# ---- periods that are not used for finding the cells ------------------------------------------------------------
def large_z_drift(z_shift, block_seconds=2.5, max_deviation_um=10.0, smooth_seconds=50.0, margin_seconds=30.0):
    """Blocks in which the brain is far from its usual z position (a slow excursion, not the jitter).
    z_shift : z shift of every block (um). The usual position is the median over the recording; the jitter is removed
    with a running median of smooth_seconds. Flagged blocks are extended by margin_seconds on each side."""
    window = int(smooth_seconds / block_seconds) // 2 * 2 + 1
    far = np.abs(median_filter(z_shift, size=window, mode='nearest') - np.median(z_shift)) > max_deviation_um
    margin = int(margin_seconds / block_seconds)
    return np.convolve(far.astype(float), np.ones(2 * margin + 1), mode='same') > 0


def held_out_frames(n_frames, rate_hz, block_starts, z_shift, drug_start_s, drug_end_s, after_drug_s=300.0):
    """Frames that are not used for finding the cells: the drug application and `after_drug_s` after it, and the
    periods of large z drift. Returns a bool array (n_frames,), True = held out. The traces are computed for all frames."""
    time_s = np.arange(n_frames) / rate_hz
    held_out = (time_s >= drug_start_s) & (time_s < drug_end_s + after_drug_s)
    block_of_frame = np.clip(np.searchsorted(block_starts, np.arange(n_frames), side='right') - 1, 0, len(block_starts) - 1)
    return held_out | large_z_drift(z_shift)[block_of_frame]
