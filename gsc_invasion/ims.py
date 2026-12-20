"""Imaris .ims reader and brain masks from the Hoechst channel.

    mask_settings()                  the IMS_ settings, stored with every mask
    channels(h5file)                 [(channel name, index), ...]
    projection(path, channel=None)   max projection over z at the resolution level
                                     closest to IMS_TARGET_PIXEL_UM
    brain_mask(proj, px, opts=None)  brain mask; opts = per-slice overrides
    load_mask(npz)                   saved mask -> (mask, x0, y0, px, py)
    mask_lookup(...)                 which points (um) fall inside a mask
"""

import os
import re

import numpy as np
from scipy import ndimage

from . import config as C
from .errors import PipelineError

# plate well (A1..H12) between separators in an .ims file name
WELL_REGEX = r"(?:^|[_\-\s])([A-Ha-h](?:1[0-2]|[1-9]))(?=[_\-\s.])"


def well_from_name(fname):
    """'2026-06-16_plate1_D1_17.11.04_FusionStitcher_F08.ims' -> ('D1', all hits).
    ("plate1" and "F08" do not count: no separator in front / leading zero.)"""
    stem = os.path.splitext(os.path.basename(fname))[0]
    hits = [m.upper() for m in re.findall(WELL_REGEX, stem)]
    return (hits[0] if hits else None), hits


def mask_settings():
    return {"channel": C.IMS_CHANNEL, "channel_names": list(C.IMS_CHANNEL_NAMES),
            "target_pixel_um": C.IMS_TARGET_PIXEL_UM, "smooth_um": C.IMS_SMOOTH_UM,
            "threshold_scale": C.IMS_THRESHOLD_SCALE, "close_um": C.IMS_CLOSE_UM,
            "min_piece_frac": C.IMS_MIN_PIECE_FRAC}


def _attr(group, key, default=None):
    """Imaris stores attributes as arrays of single characters."""
    if key not in group.attrs:
        return default
    return "".join(x.decode() if isinstance(x, bytes) else str(x)
                   for x in np.ravel(group.attrs[key]))


def channels(f):
    out, i = [], 0
    while f"DataSetInfo/Channel {i}" in f:
        out.append((_attr(f[f"DataSetInfo/Channel {i}"], "Name", f"Channel {i}"), i))
        i += 1
    return out


def _pick_channel(f, channel=None):
    if channel is None:
        channel = C.IMS_CHANNEL
    if channel is not None:
        return int(channel)
    chans = channels(f)
    for want in C.IMS_CHANNEL_NAMES:
        for name, i in chans:
            if want.lower() in name.lower():
                return i
    raise PipelineError(f"no channel named like {C.IMS_CHANNEL_NAMES}: {chans}; "
                        f"set IMS_CHANNEL")


def projection(path, channel=None):
    """Max projection over z -> (proj float32, x0, y0, px, py, channel, level)."""
    import h5py
    with h5py.File(path, "r") as f:
        ch = _pick_channel(f, channel)
        img = f["DataSetInfo/Image"]
        x0, y0 = float(_attr(img, "ExtMin0")), float(_attr(img, "ExtMin1"))
        ext_x = float(_attr(img, "ExtMax0")) - x0
        ext_y = float(_attr(img, "ExtMax1")) - y0
        best = None
        for name in f["DataSet"]:
            g = f[f"DataSet/{name}/TimePoint 0/Channel {ch}"]
            nx, ny, nz = (int(_attr(g, k)) for k in ("ImageSizeX", "ImageSizeY", "ImageSizeZ"))
            px = ext_x / nx
            if best is None or abs(px - C.IMS_TARGET_PIXEL_UM) < abs(best[1] - C.IMS_TARGET_PIXEL_UM):
                best = (int(name.split()[-1]), px, ext_y / ny, nx, ny, nz)
        lvl, px, py, nx, ny, nz = best
        data = f[f"DataSet/ResolutionLevel {lvl}/TimePoint 0/Channel {ch}/Data"]
        proj = np.zeros((ny, nx), np.float32)
        for z in range(nz):                     # plane by plane: low memory
            np.maximum(proj, data[z, :ny, :nx], out=proj)
    return proj, x0, y0, px, py, ch, lvl


def otsu(values, nbins=256):
    hist, edges = np.histogram(values, bins=nbins)
    mids = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    return mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def _disk(um, px):
    r = max(int(round(um / px / 2)), 1)
    return r, np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r


def brain_mask(proj, px, opts=None, return_info=False):
    """Smooth -> Otsu cut on log intensity -> close -> fill holes -> drop small pieces.

    opts (per slice; missing -> the IMS_ setting): threshold (raw counts, replaces
    Otsu), threshold_scale, smooth_um, close_um, fill_gap_um (bridge outline breaks
    up to ~2x this wide), min_piece_frac, grow_um (final grow > 0 / shrink < 0),
    channel (used by the caller). return_info -> (mask, used cut, Otsu cut, log image).
    """
    opts = opts or {}
    o = lambda k, d: opts.get(k, d)
    sm = ndimage.gaussian_filter(proj, o("smooth_um", C.IMS_SMOOTH_UM) / px)
    lg = np.log1p(np.clip(sm, 0, None))
    vals = lg[sm > 0]
    cut_otsu = otsu(vals) if vals.size else np.inf
    if "threshold" in opts:
        thr = np.log1p(float(opts["threshold"]))
    else:
        thr = cut_otsu * o("threshold_scale", C.IMS_THRESHOLD_SCALE)
    mask = lg > thr
    r, disk = _disk(o("close_um", C.IMS_CLOSE_UM), px)
    mask = ndimage.binary_closing(np.pad(mask, r), structure=disk)[r:-r, r:-r]
    mask = ndimage.binary_fill_holes(mask)
    gap = o("fill_gap_um", 0)
    if gap and gap > 0:          # bridge outline breaks, fill, shrink back
        r, disk = _disk(2 * gap, px)
        big = ndimage.binary_dilation(np.pad(mask, r), structure=disk)
        big = ndimage.binary_fill_holes(big)
        big = ndimage.binary_erosion(big, structure=disk, border_value=0)[r:-r, r:-r]
        mask = ndimage.binary_fill_holes(mask | big)
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        keep = np.flatnonzero(sizes >= o("min_piece_frac", C.IMS_MIN_PIECE_FRAC) * sizes.max()) + 1
        mask = np.isin(lab, keep)
    grow = o("grow_um", 0)
    if grow:
        r, disk = _disk(2 * abs(grow), px)
        fn = ndimage.binary_dilation if grow > 0 else ndimage.binary_erosion
        mask = fn(np.pad(mask, r), structure=disk)[r:-r, r:-r]
    if return_info:
        return mask, float(np.expm1(thr)), float(np.expm1(cut_otsu)), lg
    return mask


def load_mask(path):
    """Saved .npz -> (mask, x0, y0, px, py)."""
    z = np.load(path, allow_pickle=False)
    return (z["mask"].astype(bool), float(z["x0"]), float(z["y0"]),
            float(z["px"]), float(z["py"]))


def mask_lookup(mask, x0, y0, px, py, xy, flip_y=False):
    """Boolean per point (N x 2, um): inside the mask (False outside the image)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    col = np.floor((xy[:, 0] - x0) / px).astype(np.int64)
    row = np.floor((xy[:, 1] - y0) / py).astype(np.int64)
    if flip_y:
        row = mask.shape[0] - 1 - row
    ok = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
    inside = np.zeros(len(xy), bool)
    inside[ok] = mask[row[ok], col[ok]]
    return inside


def inside_fraction(mask, x0, y0, px, py, xy):
    """Fraction of the points inside the mask."""
    return float(mask_lookup(mask, x0, y0, px, py, xy).mean()) if len(xy) else np.nan
