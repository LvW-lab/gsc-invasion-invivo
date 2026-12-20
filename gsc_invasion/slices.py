"""Brain slices from the Imaris statistics CSVs.

Each slice (mouse, position) is one well of the imaging plate; its objects are
read from the "detailed" statistics CSV under <CONFOCAL_DIR>/<mouse>/<subdir>.
Wells map to positions with config.MOUSE_ORDER. Loaded slices stay in memory.

The one study-wide constant is the imaged depth H (cellularity = volume /
(area * H)): the median p1-p99 GSC z span over all slices. It is computed once
and stored in <OUTPUT_DIR>/_depth_H_cache.json (config.DEPTH_UM = a number pins it).
"""

import glob
import json
import os
import re

import numpy as np
import pandas as pd

from . import config as C
from .errors import PipelineError

_CSV_INDEX = {}      # mouse root -> {well: [csv paths]}
_SLICE_CACHE = {}    # csv path -> slice dict
_TABLE_CACHE = {}    # csv path -> full DataFrame


# ------------------------------------------------------------------ CSV reading
def _read_lines(path):
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read().splitlines(), enc
        except UnicodeDecodeError:
            continue
    with open(path, "r", encoding="latin-1") as f:
        return f.read().splitlines(), "latin-1"


def read_surface_csv(path, cache=False):
    """Imaris statistics CSV -> DataFrame (header found by 'Position X/Y').
    cache=True keeps the table in memory for later calls."""
    if path in _TABLE_CACHE:
        return _TABLE_CACHE[path]
    lines, enc = _read_lines(path)
    header_idx = next((i for i, ln in enumerate(lines)
                       if "Position X" in ln and "Position Y" in ln), None)
    if header_idx is None:
        raise ValueError(f"No 'Position X'/'Position Y' header in {path}")
    delim = max((",", "\t", ";"), key=lines[header_idx].count)
    df = pd.read_csv(path, sep=delim, skiprows=header_idx, encoding=enc, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    if cache:
        _TABLE_CACHE[path] = df
    return df


def find_col(df, *prefixes, required=True):
    """First column whose name starts with one of the prefixes."""
    for pre in prefixes:
        for c in df.columns:
            if c.startswith(pre):
                return c
    if required:
        raise KeyError(f"No column starting with {prefixes}.")
    return None


def extract_target(df, target=None):
    """Objects of one surface -> DataFrame x, y, z, volume."""
    target = C.TARGET_SURFACE if target is None else target
    if "Component Name" not in df.columns:
        raise KeyError("No 'Component Name' column.")
    sub = df[df["Component Name"].astype(str).str.strip() == target].copy()
    if sub.empty:
        return pd.DataFrame(columns=["x", "y", "z", "volume"])
    x = pd.to_numeric(sub[find_col(df, "Position X")], errors="coerce")
    y = pd.to_numeric(sub[find_col(df, "Position Y")], errors="coerce")
    z = pd.to_numeric(sub[find_col(df, "Position Z")], errors="coerce")
    vcol = find_col(df, "Volume", required=False)
    vol = (pd.to_numeric(sub[vcol], errors="coerce") if vcol
           else pd.Series(np.ones(len(sub)), index=sub.index))
    out = pd.DataFrame({"x": x, "y": y, "z": z, "volume": vol}).dropna(subset=["x", "y", "z"])
    return out.reset_index(drop=True)


def brain_xy_area(df):
    """x-y brain area (um^2) of the slice from the 'Brain' surface."""
    if "Component Name" not in df.columns:
        return float("nan")
    sub = df[df["Component Name"].astype(str).str.strip() == C.BRAIN_SURFACE]
    if sub.empty:
        return float("nan")
    if C.BRAIN_AREA_METHOD == "volume_over_thickness":
        vcol = find_col(df, "Volume", required=False)
        if vcol is None:
            return float("nan")
        total_vol = pd.to_numeric(sub[vcol], errors="coerce").fillna(0).sum()
        return float(total_vol) / C.SLICE_THICKNESS_UM if total_vol > 0 else float("nan")
    acol = find_col(df, "Area", required=False)
    if acol is None:
        return float("nan")
    total_area = pd.to_numeric(sub[acol], errors="coerce").fillna(0).sum()
    return float(total_area) / 2.0 if total_area > 0 else float("nan")   # top + bottom


# --------------------------------------------------------------- slice lookup
def resolve_position(mouse, well):
    """Position of this (mouse, well): MOUSE_ORDER, else the well's number."""
    override = C.MOUSE_ORDER.get(str(mouse))
    if override:
        for k, v in override.items():
            if k.strip().lower() == well.strip().lower():
                return v
    if C.POSITION_KEY == "well":
        return well
    m = re.search(r"\d+", well)
    return int(m.group()) if m else well


def mouse_root(mouse):
    sub = C.MOUSE_SUBDIR.get(str(mouse), C.DEFAULT_SUBDIR)
    return (os.path.join(C.CONFOCAL_DIR, str(mouse), sub) if sub
            else os.path.join(C.CONFOCAL_DIR, str(mouse)))


def wells_of(mouse):
    """-> (root, {well: [csv paths]}) for one mouse; lists files, reads none."""
    root = mouse_root(mouse)
    if root not in _CSV_INDEX:
        if not os.path.isdir(root):
            raise PipelineError(f"folder for mouse {mouse} not found: {root}")
        by_well = {}
        for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
            if not (os.path.basename(f).lower().endswith(C.FILE_SUFFIX)
                    and any(tok in f.lower() for tok in C.FOLDER_MUST_CONTAIN)):
                continue
            mt = re.search(C.SLICE_REGEX, f)
            well = mt.group(1) if mt else os.path.basename(os.path.dirname(f))
            by_well.setdefault(well, []).append(f)
        _CSV_INDEX[root] = by_well
    return root, _CSV_INDEX[root]


def pick_file(flist):
    if C.PREFER_PATH_CONTAINS:
        preferred = [f for f in flist if C.PREFER_PATH_CONTAINS.lower() in f.lower()]
        if preferred:
            return sorted(preferred)[0]
    return sorted(flist)[0]


def load_slice(mouse, position):
    """One slice -> dict(mouse, condition, well, path, coords (GSC x, y, z, volume),
    n, brain_area)."""
    mouse = str(mouse).strip()
    if mouse not in C.CONDITIONS:
        raise PipelineError(f"mouse {mouse} is not in CONDITIONS.")
    root, by_well = wells_of(mouse)
    wells = [w for w in by_well if resolve_position(mouse, w) == int(position)]
    if len(wells) != 1:
        found = ", ".join(f"{w}->pos {resolve_position(mouse, w)}"
                          for w in sorted(by_well)) or "no matching CSVs"
        raise PipelineError(f"mouse {mouse} position {position}: {len(wells)} wells "
                            f"match.\n  under {root}: {found}")
    well = wells[0]
    chosen = pick_file(by_well[well])
    if chosen in _SLICE_CACHE:
        return _SLICE_CACHE[chosen]

    print(f"[load] {mouse} pos {position} ({well}): ...{os.sep}{os.path.relpath(chosen, root)}")
    df = read_surface_csv(chosen)
    coords = extract_target(df)
    sl = {"mouse": mouse, "condition": C.CONDITIONS[mouse], "well": well,
          "path": chosen, "coords": coords, "n": len(coords),
          "brain_area": brain_xy_area(df)}
    _SLICE_CACHE[chosen] = sl
    return sl


def slice_positions(mouse):
    """Positions of a mouse that have a statistics CSV."""
    _, by_well = wells_of(mouse)
    return sorted({int(q) for q in (resolve_position(mouse, w) for w in by_well)
                   if str(q).isdigit()})


def collect_slices(fn, mice=None, exclude=()):
    """fn(mouse, position) for every slice; a slice that fails is reported and
    skipped; None results are dropped."""
    out = []
    for mouse in (mice or list(C.CONDITIONS)):
        mouse = str(mouse)
        try:
            positions = [q for q in slice_positions(mouse) if q not in exclude]
        except PipelineError as e:
            print(f"[warn] {mouse}: {str(e).splitlines()[0]}")
            continue
        for pos in positions:
            try:
                r = fn(mouse, pos)
            except Exception as e:
                print(f"[warn] {mouse} pos {pos}: skipped ({str(e).splitlines()[0]})")
                continue
            if r is not None:
                out.append(r)
    return out


# --------------------------------------------------------------- imaged depth
def scan_depth():
    """Median p1-p99 GSC z span over every slice (>= 20 objects) of every mouse."""
    spans = []
    for mouse in C.CONDITIONS:
        try:
            _, by_well = wells_of(mouse)
        except PipelineError as e:
            print(f"[warn] depth scan: {e}")
            continue
        print(f"[scan] {mouse}: {len(by_well)} slices")
        for well, flist in by_well.items():
            try:
                c = extract_target(read_surface_csv(pick_file(flist)))
            except Exception as e:
                print(f"[error] {mouse} {well}: {e}")
                continue
            if len(c) >= 20:
                z = pd.to_numeric(c["z"], errors="coerce").dropna().to_numpy(float)
                if z.size >= 20:
                    spans.append(float(np.percentile(z, 99) - np.percentile(z, 1)))
    return (float(np.median(spans)) if spans else float(C.FALLBACK_DEPTH_UM)), len(spans)


def depth_um():
    """The study-wide imaged depth H (um)."""
    if not isinstance(C.DEPTH_UM, str):
        return float(C.DEPTH_UM)
    if C.DEPTH_UM != "cache":
        raise PipelineError(f"DEPTH_UM must be 'cache' or a number, got {C.DEPTH_UM!r}")
    path = os.path.join(C.out_dir(), "_depth_H_cache.json")
    key = {"data_dir": C.CONFOCAL_DIR, "target": C.TARGET_SURFACE,
           "roots": {m: mouse_root(m) for m in sorted(C.CONDITIONS)}}
    try:
        with open(path) as f:
            saved = json.load(f)
        if saved.get("key") == key:
            return float(saved["depth_um"])
        print("[info] mice/folders changed since H was cached -> rescanning")
    except (OSError, ValueError, KeyError):
        print("[info] no cached depth H yet -> scanning all slices once")
    depth, n_spans = scan_depth()
    with open(path, "w") as f:
        json.dump({"key": key, "depth_um": depth, "n_slices": n_spans}, f, indent=1)
    print(f"[saved] {path}  (H = {depth:.1f} um from {n_spans} slices)")
    return depth


# ------------------------------------------------------- slice specifications
def _as_bool(v):
    if isinstance(v, str):
        key = v.strip().lower()
        if key not in ("true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"):
            raise PipelineError(f"mirror must be True/False, got {v!r}")
        return key in ("true", "yes", "1", "t", "y")
    return bool(v)


def read_orientation_csv(path=None):
    """Orientation CSV (mouse, position, angle_deg, mirror) -> rows."""
    path = path or C.ORIENTATION_CSV
    if not os.path.exists(path):
        raise PipelineError(f"orientation CSV not found: {path}")
    df = pd.read_csv(path, dtype=str, comment="#").dropna(how="all")
    df.columns = [c.strip().lower() for c in df.columns]
    need = ["mouse", "position", "angle_deg", "mirror"]
    if [c for c in need if c not in df.columns]:
        raise PipelineError(f"{path}: needs columns {need}, has {list(df.columns)}")
    dup = df[df.duplicated(["mouse", "position"], keep=False)]
    if len(dup):
        raise PipelineError(f"{path}: mouse/position listed twice:\n{dup}")
    return df[need].apply(lambda c: c.str.strip()).values.tolist()


def orientation_table(path=None):
    """(mouse, position) -> (angle, mirror) from the orientation CSV."""
    return {(str(m), int(q)): (float(a), _as_bool(r))
            for m, q, a, r in read_orientation_csv(path)}


def parse_specs(src=None):
    """'mouse, position, angle, mirror' lines (default config.PANEL_SLICES) or a
    list of rows -> list of dict(mouse, position, angle, mirror)."""
    src = C.PANEL_SLICES if src is None else src
    rows = []
    if isinstance(src, str):
        for ln, raw in enumerate(src.splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                raise PipelineError(f"slice line {ln}: expected 'mouse, position, "
                                    f"angle, mirror', got: {raw!r}")
            rows.append(parts)
    else:
        rows = [list(r) for r in src]
    specs = [dict(mouse=str(m).strip(), position=int(p), angle=float(a), mirror=_as_bool(r))
             for m, p, a, r in rows]
    if not specs:
        raise PipelineError("no slices given.")
    return specs
