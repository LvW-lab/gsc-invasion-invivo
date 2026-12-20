"""pHH3 objects per slice, filtered:

  1. pHH3 and GSC objects from the slice's statistics CSV ('Component Name')
  2. PH3_GSC_FILTERS on GSC
  3. a missing 'Shortest Distance to Surfaces Surfaces=GSC' is derived from
     positions + volumes (PH3_DERIVE_METHOD, K nearest GSC, optional calibration)
  4. PH3_FILTERS on pHH3
  5. GSC proximity: distance (negative -> 0) within PH3_PROX_MIN_UM..PH3_PROX_MAX_UM

    filtered(sl) -> (pHH3 x, y, z, dist;  n raw;  n after the filters)
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import config as C
from .slices import read_surface_csv

DIST_COL = "Shortest Distance to Surfaces Surfaces=GSC"


def _col(df, prefix):
    return next((c for c in df.columns if c.startswith(prefix)), None)


def _component(df, name, extra=()):
    cols = ["x", "y", "z", "volume", "native_dist_gsc"]
    if "Component Name" not in df.columns:
        return pd.DataFrame(columns=cols)
    sub = df[df["Component Name"].astype(str).str.strip() == name]
    if sub.empty:
        return pd.DataFrame(columns=cols)

    def num(prefix):
        c = _col(df, prefix)
        return (pd.to_numeric(sub[c], errors="coerce") if c
                else pd.Series(np.nan, index=sub.index))
    out = pd.DataFrame({"x": num("Position X"), "y": num("Position Y"),
                        "z": num("Position Z"), "volume": num("Volume"),
                        "native_dist_gsc": num(DIST_COL)})
    for p in extra:
        out[p] = num(p)
    return out.dropna(subset=["x", "y", "z"]).reset_index(drop=True)


def _apply_filters(objs, filters):
    if objs.empty or not filters:
        return objs
    keep = pd.Series(True, index=objs.index)
    for f in filters:
        if f["column"] not in objs.columns:
            continue
        v = pd.to_numeric(objs[f["column"]], errors="coerce")
        ok = pd.Series(True, index=objs.index)
        if f.get("min") is not None:
            ok &= v >= float(f["min"])
        if f.get("max") is not None:
            ok &= v <= float(f["max"])
        keep &= (ok | v.isna()) if f.get("keep_missing") else (ok & v.notna())
    return objs[keep].reset_index(drop=True)


def _radius(objs):
    v = pd.to_numeric(objs["volume"], errors="coerce").fillna(0).to_numpy(float)
    return (3.0 * np.where(v > 0, v, 0.0) / (4.0 * np.pi)) ** (1.0 / 3.0)


def _derive_distance(ph3, gsc):
    if not len(ph3) or not len(gsc):
        return np.full(len(ph3), np.nan)
    k = int(min(max(C.PH3_DERIVE_K, 1), len(gsc)))
    d, idx = cKDTree(gsc[["x", "y", "z"]].to_numpy(float)).query(
        ph3[["x", "y", "z"]].to_numpy(float), k=k)
    d, idx = np.atleast_2d(d), np.atleast_2d(idx)
    if C.PH3_DERIVE_METHOD == "centroid":
        return d.min(axis=1)
    gap = d - _radius(gsc)[idx]
    if C.PH3_DERIVE_METHOD == "gap_both":
        gap = gap - _radius(ph3)[:, None]
    out = gap.min(axis=1)
    if C.PH3_DERIVE_CALIBRATION:
        a, b = C.PH3_DERIVE_CALIBRATION
        out = float(a) + float(b) * out
    return out


def filtered(sl):
    """Filtered, GSC-proximal pHH3 of one slice -> (DataFrame x, y, z, dist;
    n raw; n after the filters)."""
    df = read_surface_csv(sl["path"], cache=True)
    pre = lambda fl: tuple(sorted({f["column"] for f in fl}))
    ph3 = _component(df, C.PH3_SURFACE, pre(C.PH3_FILTERS))
    gsc = _apply_filters(_component(df, C.TARGET_SURFACE, pre(C.PH3_GSC_FILTERS)),
                         C.PH3_GSC_FILTERS)
    n_raw = len(ph3)
    if n_raw and C.PH3_DERIVE:
        nat = ph3["native_dist_gsc"].to_numpy(float)
        miss = ~np.isfinite(nat)
        if miss.any():
            der = _derive_distance(ph3, gsc)
            nat = np.where(miss & np.isfinite(der), der, nat)
            ph3["native_dist_gsc"] = nat
            if DIST_COL in ph3.columns:
                ph3[DIST_COL] = nat
    ph3 = _apply_filters(ph3, C.PH3_FILTERS)
    n_filt = len(ph3)
    if n_filt:
        dist = np.maximum(ph3["native_dist_gsc"].to_numpy(float), 0.0)
        keep = (dist >= C.PH3_PROX_MIN_UM) & (dist <= C.PH3_PROX_MAX_UM)   # NaN -> dropped
        ph3 = ph3[keep].assign(dist=dist[keep]).reset_index(drop=True)
    return ph3[["x", "y", "z"] + (["dist"] if "dist" in ph3 else [])], n_raw, n_filt
