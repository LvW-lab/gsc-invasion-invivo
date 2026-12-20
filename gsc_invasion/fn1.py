"""FN1: objects from the statistics CSV and FN1 pixels from the .ims image.

FN_SOURCE = "ims" (default): the FN1 channel of the slice's .ims file (the file
its brain mask was made from) is max-projected over z and thresholded. Only bright
regions that contain an FN1 surface centroid are kept (the Imaris surfaces decide
WHAT is FN1, the image decides WHERE it extends), inside the brain mask, and by
default within FN_NEAR_GSC_UM of a GSC centroid. Threshold: FN_IMS_THRESHOLD =
"auto" takes the 5th percentile of the FN1 surfaces' "Intensity Min Ch=3", raised
to at least background + FN_IMS_BG_K x MAD. Projections are cached in
<BRAIN_MASK_DIR>/_fn1_proj.

FN_SOURCE = "surfaces": each FN1 surface counts in the voxel holding its centroid.

The GSC region of a slice = brain pixels within FN_NEAR_GSC_UM (175 um if None)
of a GSC centroid; FN1 per GSC region = summed FN1 intensity / region area.
"""

import os

import numpy as np
import pandas as pd
from scipy import ndimage

from . import config as C
from . import ims
from .grid import brain_mask, brain_mask_path, rotate_xy
from .slices import find_col, read_surface_csv

_CSV_CACHE = {}      # csv path -> FN1 table
_PROJ_CACHE = {}     # (.ims, channel) -> projection
_DEFAULT = object()  # "use the config setting"


def load(sl):
    """FN1 objects of this slice -> DataFrame x, y, z, volume, intensity, imin."""
    path = sl["path"]
    if path in _CSV_CACHE:
        return _CSV_CACHE[path]
    df = read_surface_csv(path)
    names = df["Component Name"].astype(str).str.strip()
    sub = df[names == C.FN1_SURFACE]
    if sub.empty:
        print(f"[warn] {sl['mouse']} {sl['well']}: no '{C.FN1_SURFACE}' objects "
              f"(components here: {sorted(names.unique())})")
    stat = {"max": "Intensity Max", "sum": "Intensity Sum"}.get(C.FN_INTENSITY_STAT,
                                                                "Intensity Mean")
    ch = C.FN_CHANNEL
    icol = find_col(df, f"{stat} Ch={ch} ", f"{stat} Ch={ch}", required=False)
    if icol is None and not sub.empty:
        have = [c for c in df.columns if c.startswith("Intensity")]
        print(f"[warn] no '{stat} Ch={ch}' column; intensity columns: {have}")
    num = lambda c: pd.to_numeric(sub[c], errors="coerce") if c else np.nan
    out = pd.DataFrame({
        "x": num(find_col(df, "Position X")),
        "y": num(find_col(df, "Position Y")),
        "z": num(find_col(df, "Position Z")),
        "volume": num(find_col(df, "Volume", required=False)),
        "intensity": num(icol),
        "imin": num(find_col(df, f"Intensity Min Ch={ch} ", f"Intensity Min Ch={ch}",
                             required=False)),
    }).dropna(subset=["x", "y"]).reset_index(drop=True)
    out["volume"] = out["volume"].fillna(0)
    _CSV_CACHE[path] = out
    return out


def filter_objects(sl, fn):
    """Drop FN1 artefacts: objects outside the brain mask / above the intensity cut
    (and, for FN_SOURCE "surfaces", objects far from GSC).
    -> (kept objects, n dropped as too bright, n dropped as outside)."""
    n0 = len(fn)
    if C.FN_INTENSITY_DROP_ABOVE is not None:
        fn = fn[~(fn["intensity"] > C.FN_INTENSITY_DROP_ABOVE)]
    n_bright = n0 - len(fn)
    n_out = 0
    if C.FN_ONLY_IN_BRAIN and len(fn):
        mspec = brain_mask(sl)
        if mspec is None:
            print(f"[warn] {sl['mouse']} {sl['well']}: no brain mask -> FN1 not filtered")
        else:
            inside = ims.mask_lookup(*mspec, fn[["x", "y"]].to_numpy(float),
                                     flip_y=C.MASK_FLIP_Y)
            n_out = int((~inside).sum())
            fn = fn[inside]
    if C.FN_NEAR_GSC_UM is not None and C.FN_SOURCE != "ims" and len(fn):
        from scipy.spatial import cKDTree
        g = sl["coords"][["x", "y"]].to_numpy(float)
        if len(g):
            d, _ = cKDTree(g).query(fn[["x", "y"]].to_numpy(float))
            n_out += int((d > C.FN_NEAR_GSC_UM).sum())
            fn = fn[d <= C.FN_NEAR_GSC_UM]
        else:
            n_out += len(fn)
            fn = fn.iloc[0:0]
    return fn.reset_index(drop=True), n_bright, n_out


def load_filtered(sl):
    return filter_objects(sl, load(sl))[0]


def surface_voxels(p, fn, depth, angle, mirror):
    """FN_SOURCE "surfaces": FN1 objects -> keys + per-voxel volume fraction and
    intensity, in the payload's grid (same pivot, same bins as the GSC voxels)."""
    if fn.empty or "centroid" not in p:
        return None
    b, piv = p["bin_um"], p["centroid"]
    xy = rotate_xy(fn[["x", "y"]].to_numpy(float), angle, piv, mirror=mirror)
    keys, inv = np.unique(np.floor(xy / b).astype(np.int64), axis=0, return_inverse=True)
    inv = np.ravel(inv)
    vol = fn["volume"].to_numpy(float)
    vsum = np.bincount(inv, weights=vol, minlength=len(keys))
    frac = vsum / (b * b * depth)
    it = fn["intensity"].to_numpy(float)
    ok = np.isfinite(it)
    if C.FN_INTENSITY_STAT == "max":
        inten = np.full(len(keys), -np.inf)
        np.maximum.at(inten, inv[ok], it[ok])
        inten[~np.isfinite(inten)] = np.nan
    elif C.FN_INTENSITY_STAT == "sum":
        inten = np.bincount(inv[ok], weights=it[ok], minlength=len(keys))
    else:                                   # volume-weighted mean of the object means
        w = np.where(ok, np.maximum(vol, 1e-9), 0)
        num = np.bincount(inv, weights=np.where(ok, it, 0) * w, minlength=len(keys))
        den = np.bincount(inv, weights=w, minlength=len(keys))
        inten = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
    return dict(keys=keys, volume=frac, intensity=inten, n=len(fn), vol_total=vol.sum())


def ims_projection(npz_path, ims_file):
    """FN1-channel max projection of the slice's .ims, cached in memory and on disk."""
    key = (ims_file, C.FN_IMS_CHANNEL)
    if key in _PROJ_CACHE:
        return _PROJ_CACHE[key]
    cdir = os.path.join(os.path.dirname(npz_path), "_fn1_proj")
    cfile = os.path.join(cdir, os.path.basename(npz_path)[:-4] + f"_ch{C.FN_IMS_CHANNEL}.npz")
    if os.path.exists(cfile):
        z = np.load(cfile, allow_pickle=False)
        if str(z["ims_file"]) == ims_file:
            out = (z["proj"], float(z["x0"]), float(z["y0"]), float(z["px"]), float(z["py"]))
            _PROJ_CACHE[key] = out
            return out
    import h5py
    with h5py.File(ims_file, "r") as f:
        names = dict((i, n) for n, i in ims.channels(f))
    print(f"[fn1] reading channel {C.FN_IMS_CHANNEL} "
          f"('{names.get(C.FN_IMS_CHANNEL, '?')}') of {os.path.basename(ims_file)} ...",
          flush=True)
    proj, x0, y0, px, py, _, _ = ims.projection(ims_file, channel=C.FN_IMS_CHANNEL)
    os.makedirs(cdir, exist_ok=True)
    np.savez_compressed(cfile, proj=proj, x0=x0, y0=y0, px=px, py=py, ims_file=ims_file)
    out = (proj, x0, y0, px, py)
    _PROJ_CACHE[key] = out
    return out


def pixels(sl, fn, position=None, depth=100.0, near_gsc_um=_DEFAULT):
    """FN1 pixels of the slice's .ims FN1 channel (unbinned, original image frame).
    -> dict(pos = FN1 pixel mask, proj, bmask = brain mask, near = GSC region,
    x0, y0, px, py, thresholds), or None without a brain mask.
    near_gsc_um: keep only FN1 this close to GSC; default FN_NEAR_GSC_UM, None = all."""
    if near_gsc_um is _DEFAULT:
        near_gsc_um = C.FN_NEAR_GSC_UM
    npz = brain_mask_path(sl)
    if npz is None:
        print(f"[warn] {sl['mouse']} {sl['well']}: no brain mask .npz -> no FN1 image")
        return None
    z = np.load(npz, allow_pickle=False)
    bmask = z["mask"].astype(bool)
    proj, x0, y0, px, py = ims_projection(npz, str(z["ims_file"]))
    if C.FN_IMS_SMOOTH_UM:
        proj = ndimage.gaussian_filter(proj, C.FN_IMS_SMOOTH_UM / px)
    if bmask.shape != proj.shape:               # different level: look the mask up
        rr, cc = np.mgrid[0:proj.shape[0], 0:proj.shape[1]]
        bx0, by0, bpx, bpy = (float(z[k]) for k in ("x0", "y0", "px", "py"))
        r2 = np.clip(((y0 + (rr + 0.5) * py - by0) / bpy).astype(int), 0, bmask.shape[0] - 1)
        c2 = np.clip(((x0 + (cc + 0.5) * px - bx0) / bpx).astype(int), 0, bmask.shape[1] - 1)
        bmask = bmask[r2, c2]

    per = {(str(m), str(k)): t for (m, k), t in C.FN_IMS_SLICE_THRESHOLD.items()}
    key = next((k for k in [(str(sl["mouse"]), str(position)), (str(sl["mouse"]), sl["well"])]
                if k in per), None)
    fixed = key is not None                      # per-slice cut: used as given
    thr = per[key] if fixed else C.FN_IMS_THRESHOLD
    if thr == "auto":
        thr = np.nan
        if "imin" in fn and fn["imin"].notna().any():
            thr = float(np.nanpercentile(fn["imin"], 5))
        if not np.isfinite(thr):
            v = proj[bmask & (proj > 0)]
            thr = float(np.expm1(ims.otsu(np.log1p(v)))) if v.size else np.inf
    bvals = proj[bmask & (proj > 0)]
    bg = float(np.median(bvals)) if bvals.size else 0.0
    spread = float(1.4826 * np.median(np.abs(bvals - bg))) if bvals.size else 0.0
    thr_used = float(thr)
    if C.FN_IMS_BG_K is not None and not fixed:
        thr_used = max(thr_used, bg + C.FN_IMS_BG_K * spread)
    pos = (proj > thr_used) & bmask

    nrows = proj.shape[0]
    to_row = ((lambda yy: nrows - 1 - np.floor((yy - y0) / py)) if C.MASK_FLIP_Y
              else (lambda yy: np.floor((yy - y0) / py)))

    def rc(xy_x, xy_y):
        r = to_row(xy_y).astype(int)
        c = np.floor((xy_x - x0) / px).astype(int)
        return r, c, (r >= 0) & (r < nrows) & (c >= 0) & (c < proj.shape[1])

    if C.FN_IMS_SEEDED:
        lab, _ = ndimage.label(pos, structure=np.ones((3, 3)))
        seeds = np.zeros_like(pos)
        if len(fn):
            r, c, ok = rc(fn["x"].to_numpy(float), fn["y"].to_numpy(float))
            seeds[r[ok], c[ok]] = True
        rad = max(int(round(C.FN_IMS_SEED_RADIUS_UM / px)), 0)
        if rad:
            seeds = ndimage.binary_dilation(
                seeds, structure=np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad)
        keep = np.unique(lab[seeds & pos])
        pos = np.isin(lab, keep[keep > 0])
    if C.FN_IMS_MAX_SPREAD is not None and len(fn):
        # each surface may only claim pixels within its own reach
        r, c, ok = rc(fn["x"].to_numpy(float), fn["y"].to_numpy(float))
        req = np.sqrt(np.maximum(fn["volume"].to_numpy(float), 0) / (np.pi * depth))
        reach_px = np.ceil(np.maximum(C.FN_IMS_MAX_SPREAD * req, C.FN_IMS_MIN_SPREAD_UM)
                           / px).astype(int)
        reach = np.zeros_like(pos)
        for R in np.unique(reach_px[ok]):          # one distance map per radius
            sel = ok & (reach_px == R)
            pts = np.ones(pos.shape, bool)
            pts[r[sel], c[sel]] = False
            reach |= ndimage.distance_transform_edt(pts) <= R
        pos &= reach

    n_before = int(pos.sum())
    # GSC region: brain pixels within near_gsc_um (175 um if None) of a GSC centroid
    g = sl["coords"][["x", "y"]].to_numpy(float)
    near = np.zeros_like(pos)
    if len(g):
        r, c, ok = rc(g[:, 0], g[:, 1])
        pts = np.ones(pos.shape, bool)
        pts[r[ok], c[ok]] = False
        dist = near_gsc_um if near_gsc_um is not None else 175.0
        near = ndimage.distance_transform_edt(pts, sampling=(py, px)) <= dist
    if near_gsc_um is not None:                 # only FN1 near GSC
        pos &= near
    return dict(pos=pos, proj=proj, bmask=bmask, near=near & bmask, x0=x0, y0=y0,
                px=px, py=py, threshold=thr_used, thr_surf=float(thr), bg=bg,
                bg_spread=spread, n_before=n_before)


def pixel_xy(d, rows, cols):
    """Pixel rows/cols of a pixels() result -> N x 2 positions in um."""
    nrows = d["proj"].shape[0]
    ys = d["y0"] + ((nrows - rows - 0.5) if C.MASK_FLIP_Y else (rows + 0.5)) * d["py"]
    return np.column_stack([d["x0"] + (cols + 0.5) * d["px"], ys])


def ims_voxels(sl, p, fn, angle, mirror, position=None, depth=100.0):
    """FN1 pixels binned on the payload's grid -> dict(keys, intensity (per voxel,
    FN_IMS_VOXEL_STAT of its FN1 pixels), volume (FN1 area fraction), vol_total
    (FN1 area, um^2), mean_all (over FN1 pixels), mean_region (summed intensity /
    GSC region area), region_area, ...), or None."""
    if "centroid" not in p:
        return None
    d = pixels(sl, fn, position, depth)
    if d is None:
        return None
    pos, proj, bmask, px, py = d["pos"], d["proj"], d["bmask"], d["px"], d["py"]
    region_px = int(d["near"].sum())
    rows, cols = np.nonzero(pos)
    if not rows.size:
        return None
    xy = rotate_xy(pixel_xy(d, rows, cols), angle, p["centroid"], mirror=mirror)
    b = p["bin_um"]
    keys, inv = np.unique(np.floor(xy / b).astype(np.int64), axis=0, return_inverse=True)
    inv = np.ravel(inv)
    it = proj[rows, cols].astype(float)
    cnt = np.bincount(inv, minlength=len(keys))
    if C.FN_IMS_VOXEL_STAT == "max":
        inten = np.full(len(keys), -np.inf)
        np.maximum.at(inten, inv, it)
    else:
        inten = np.bincount(inv, weights=it, minlength=len(keys)) / np.maximum(cnt, 1)
    return dict(keys=keys, volume=np.minimum(cnt * px * py / (b * b), 1.0),
                intensity=inten, n=len(fn), vol_total=rows.size * px * py,
                threshold=d["threshold"], thr_surf=d["thr_surf"], bg=d["bg"],
                bg_spread=d["bg_spread"], brain_frac=rows.size / max(int(bmask.sum()), 1),
                mean_all=float(it.mean()),
                mean_region=float(it.sum() / max(region_px, 1)),
                region_area=region_px * px * py,
                near_gsc_frac=rows.size / max(d["n_before"], 1))


def voxel_means(sl, p, position, depth):
    """{voxel: mean FN1 image intensity over the voxel} on the unrotated payload p
    (FN1 pixels x their area fraction; voxels without FN1 are absent)."""
    v = ims_voxels(sl, p, load_filtered(sl), 0.0, False, position, depth)
    if v is None:
        return {}
    return {tuple(k): float(i) * float(a)
            for k, i, a in zip(v["keys"], v["intensity"], v["volume"])}
