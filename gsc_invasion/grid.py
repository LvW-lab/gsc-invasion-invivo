"""The x-y voxel grid (VOXEL_UM) and the per-slice cellularity metrics.

Per slice, on the grid of VOXEL_UM x VOXEL_UM columns through the imaged depth H:
    local cellularity  GSC volume in a voxel / (VOXEL_UM^2 * H)
    occupancy          area of the voxels with GSC / brain area
    cellularity        total GSC volume / (occupied area * H)
    diffuseness        occupancy / cellularity

Slices can be mirrored (x -> -x) and then rotated about their volume-weighted GSC
centroid. The transform is applied to object centroids before binning (no image
resampling); the brain outline from the saved mask gets the same transform. The
grid stays axis-aligned, so the metrics shift slightly with the angle.
"""

import glob
import os

import numpy as np
import pandas as pd

from . import config as C
from .ims import load_mask


def rotate_xy(pts_xy, angle_deg, center, mirror=False):
    """Mirror (x -> -x about center) THEN rotate N x 2 points about center.
    Positive angle = counter-clockwise as drawn (imshow origin='lower')."""
    p = np.asarray(pts_xy, dtype=float) - center
    if mirror:
        p = p * np.array([-1.0, 1.0])
    th = np.deg2rad(float(angle_deg))
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=float)
    return p @ R.T + center


def brain_mask_path(sl):
    """Saved brain mask of this slice -> .npz path or None."""
    hits = sorted(glob.glob(os.path.join(C.BRAIN_MASK_DIR,
                                         f"{sl['mouse']}_pos*_{sl['well']}.npz")))
    return hits[0] if hits else None


def brain_mask(sl):
    """-> (mask2d, x0_um, y0_um, px_um, py_um) from the saved mask, or None."""
    path = brain_mask_path(sl)
    if path:
        return load_mask(path)
    print(f"[warn] no saved mask for {sl['mouse']} {sl['well']} in {C.BRAIN_MASK_DIR}")
    return None


def brain_contours(spec):
    """Mask -> list of N x 2 outline vertex arrays in um (untransformed)."""
    if spec is None:
        return []
    import contourpy
    mask, x0, y0, px, py = spec
    k = max(int(C.MASK_DOWNSAMPLE), 1)
    if k > 1:
        mask, px, py = mask[::k, ::k], px * k, py * k
    nrows = mask.shape[0]
    z = np.pad(mask.astype(float), 1)
    lines = contourpy.contour_generator(z=z, line_type="Separate").lines(0.5)
    out = []
    for L in lines:
        col, row = L[:, 0] - 1.0, L[:, 1] - 1.0
        x = x0 + (col + 0.5) * px
        y = (y0 + (nrows - row - 0.5) * py) if C.MASK_FLIP_Y else (y0 + (row + 0.5) * py)
        v = np.column_stack([x, y])
        if np.sum(np.hypot(*np.diff(v, axis=0).T)) >= C.MIN_CONTOUR_UM:
            out.append(v)
    return out


def brain_cells(mspec, contours_rel, pivot, angle_deg, mirror, bin_um):
    """Grid cells (same transformed grid as the GSC voxels) whose centre lies in the
    brain mask: centres are mapped back to the original frame and looked up."""
    mask, x0, y0, px, py = mspec
    a = np.vstack(contours_rel) + pivot
    i = np.arange(np.floor(a[:, 0].min() / bin_um), np.floor(a[:, 0].max() / bin_um) + 1)
    j = np.arange(np.floor(a[:, 1].min() / bin_um), np.floor(a[:, 1].max() / bin_um) + 1)
    ii, jj = np.meshgrid(i, j)
    keys = np.column_stack([ii.ravel(), jj.ravel()]).astype(np.int64)
    q = (keys + 0.5) * bin_um - pivot
    th = np.deg2rad(float(angle_deg))
    c, s = np.cos(th), np.sin(th)
    q = q @ np.array([[c, -s], [s, c]])          # inverse rotation
    if mirror:
        q[:, 0] = -q[:, 0]
    q += pivot
    col = np.floor((q[:, 0] - x0) / px).astype(np.int64)
    row = np.floor((q[:, 1] - y0) / py).astype(np.int64)
    if C.MASK_FLIP_Y:
        row = mask.shape[0] - 1 - row
    ok = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
    inside = np.zeros(len(keys), bool)
    inside[ok] = mask[row[ok], col[ok]]
    return keys[inside]


def payload(sl, depth, angle_deg=0.0, mirror=False, with_brain=True):
    """Voxelise one slice -> dict with keys (voxel indices), vox_dens (local
    cellularity), occupancy, cellularity, diffuseness, centroid, and (with_brain)
    the transformed brain outline (contours) and brain voxels (brain_keys)."""
    out = dict(angle=float(angle_deg), mirror=bool(mirror), mouse=sl["mouse"],
               condition=sl["condition"], well=sl["well"], n=sl["n"],
               usable=False, contours=[])

    contours0, mspec = [], None
    if with_brain:
        mspec = brain_mask(sl)
        contours0 = brain_contours(mspec)
        if not contours0:
            print(f"[warn] no brain outline for {sl['mouse']}/{sl['well']}")

    has_gsc = sl["n"] > 0 and np.isfinite(depth) and depth > 0
    if has_gsc:
        coords = sl["coords"]
        pts = coords[["x", "y"]].to_numpy(float)
        vol = pd.to_numeric(coords["volume"], errors="coerce").fillna(0).to_numpy(float)
        pivot = np.average(pts, axis=0, weights=np.maximum(vol, 1e-9))
    elif contours0:
        pivot = np.vstack(contours0).mean(axis=0)
    else:
        return out

    out["centroid"] = pivot           # panel coordinates are relative to this
    out["contours"] = [rotate_xy(c, angle_deg, pivot, mirror) - pivot for c in contours0]
    bin_um = C.VOXEL_UM
    out["bin_um"] = bin_um
    if mspec is not None and out["contours"]:
        out["brain_keys"] = brain_cells(mspec, out["contours"], pivot, angle_deg,
                                        mirror, bin_um)
    if not has_gsc:
        return out

    xy = rotate_xy(pts, angle_deg, pivot, mirror=mirror)
    ij = np.floor(xy / bin_um).astype(np.int64)
    keys, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = np.ravel(inv)
    vox_vol = np.bincount(inv, weights=vol, minlength=len(keys))
    vox_dens = vox_vol / (bin_um * bin_um * depth)

    brain_area = sl.get("brain_area", np.nan)
    occupied_area = len(keys) * bin_um * bin_um
    occupancy = (occupied_area / brain_area
                 if np.isfinite(brain_area) and brain_area > 0 else float("nan"))
    cellularity = (float(vol.sum()) / (occupied_area * depth)
                   if occupied_area > 0 else float("nan"))
    diffuseness = (occupancy / cellularity
                   if np.isfinite(cellularity) and cellularity > 0 else float("nan"))

    out.update(usable=True, keys=keys, vox_dens=vox_dens, n_occupied=len(keys),
               occupancy=occupancy, cellularity=cellularity, diffuseness=diffuseness)
    return out


def bbox(p):
    """(xmin, xmax, ymin, ymax) of outline + GSC voxels, centroid-relative."""
    pts = list(p["contours"])
    if p["usable"]:
        b, c = p["bin_um"], p["centroid"]
        lo = p["keys"] * b - c
        pts += [lo, lo + b]
    if not pts:
        return None
    a = np.vstack(pts)
    return a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()


def voxel_counts(xy, p):
    """Points (N x 2, um) -> {voxel: count} on the grid of the unrotated payload p."""
    cnt = {}
    if len(xy):
        kk = np.floor(rotate_xy(np.asarray(xy, float), 0.0, p["centroid"], mirror=False)
                      / p["bin_um"]).astype(np.int64)
        for k in map(tuple, kk):
            cnt[k] = cnt.get(k, 0) + 1
    return cnt
