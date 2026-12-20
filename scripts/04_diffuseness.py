"""GSC invasion: diffuseness per mouse, WT vs KO.

Per slice (on the VOXEL_UM grid, from the Imaris statistics CSVs):
    occupancy    = occupied voxel area / brain area
    cellularity  = total GSC volume / (occupied area * H)
    diffuseness  = occupancy / cellularity
                 = occupied_area^2 * H / (brain_area * GSC volume)
Per mouse: the plain mean of the per-slice diffuseness over its GSC-bearing slices,
with EXCLUDE_POSITION left out. Mice are the unit of the WT-vs-KO comparison
(Student t-test and Mann-Whitney U).

APPLY_ROTATION = False bins the untransformed coordinates. True applies each slice's
angle/mirror from the orientation CSV first, matching the panels; the grid is
axis-aligned, so diffuseness then shifts by a few % with the angle.

Figures: the main bar figure, the per-slice values along the anterior-posterior
axis, and a burden check (does the slice mean carry tumour burden with it?).

Per-slice terms are cached in <out>/diffuseness/_per_slice_terms_cache.csv (keyed by
file, file date, voxel size and orientation), so only the first run reads every CSV.

Output: <out>/diffuseness/
"""

import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, ttest_ind

from gsc_invasion import cli
from gsc_invasion import config as C
from gsc_invasion.errors import PipelineError
from gsc_invasion.grid import payload
from gsc_invasion.plotting import save_fig
from gsc_invasion.slices import (depth_um, load_slice, orientation_table, pick_file,
                                 resolve_position, wells_of)

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
APPLY_ROTATION = False       # see docstring
EXCLUDE_POSITION = 1         # None -> keep every position
MIN_OBJECTS = 0              # drop GSC-bearing slices below this object count
CROSS_CHECK = True           # report slices missing from / extra in the orientation CSV

FIGSIZE_IN = (2.2, 3.0)
ERROR = "sem"                # "sem" | "sd" | None
SIG_TEST = "t"               # "t" (Student) | "mw" (Mann-Whitney) -> asterisks
STAR_LEVELS = ((0.001, "***"), (0.01, "**"), (0.05, "*"))
SHOW_NS = True
BAR_WIDTH = 0.6
BAR_ALPHA = 0.35
ANNOTATE_MICE = False
YLABEL = "Diffuseness"
POSITIONS_FIGURE = True      # per-slice diffuseness along the AP axis
BURDEN_FIGURE = True         # is the slice mean carrying tumour burden with it?
# ----------------------------------------------------------------------------


def per_slice_terms(out_dir):
    """One row per slice on disk: the three raw terms + per-slice diffuseness."""
    H = depth_um()
    bin_um = float(C.VOXEL_UM)
    orient = {}
    if APPLY_ROTATION or CROSS_CHECK:
        try:
            orient = orientation_table()
        except PipelineError as e:
            print(f"[warn] {e}; no cross-check"
                  + (", no rotation" if APPLY_ROTATION else ""))

    cache_path = os.path.join(out_dir, "_per_slice_terms_cache.csv")
    try:
        cache = pd.read_csv(cache_path, dtype={"mouse": str, "well": str})
    except (OSError, ValueError):
        cache = pd.DataFrame()
    key_cols = ["path", "mtime_ns", "size", "bin_um", "angle", "mirror"]

    rows, n_read = [], 0
    for mouse in C.CONDITIONS:
        try:
            _, by_well = wells_of(mouse)
        except PipelineError as e:
            print(f"[warn] {e}")
            continue
        for well in sorted(by_well):
            pos = resolve_position(mouse, well)
            ang, mir = (orient.get((mouse, pos), (0.0, False)) if APPLY_ROTATION
                        else (0.0, False))
            path = pick_file(by_well[well])        # the file load_slice reads
            try:
                st = os.stat(path)
                key = {"path": path, "mtime_ns": st.st_mtime_ns, "size": st.st_size,
                       "bin_um": bin_um, "angle": ang, "mirror": mir}
                hit = cache
                for k, v in key.items():
                    hit = hit[hit[k] == v] if len(hit) and k in hit else hit.iloc[0:0]
                if len(hit):
                    rows.append(hit.iloc[0].to_dict())
                    continue
                sl = load_slice(mouse, pos)
                n_read += 1
                p = payload(sl, H, ang, mir, with_brain=False)
                vol = pd.to_numeric(sl["coords"]["volume"], errors="coerce").fillna(0)
                rows.append({**key, "mouse": mouse, "well": well, "pos": pos,
                             "n": int(sl["n"]),
                             "brain_area_um2": float(sl["brain_area"]),
                             "occupied_area_um2": (p["n_occupied"] * bin_um * bin_um
                                                   if p["usable"] else 0.0),
                             "total_gsc_volume_um3": float(vol.sum())})
            except PipelineError as e:
                print(f"[warn] {mouse} {well}: {e}")

    d = pd.DataFrame(rows)
    try:  # keep entries for other orientations / files; newest wins per key
        keep = cache if set(key_cols) <= set(cache.columns) else pd.DataFrame()
        pd.concat([keep, d], ignore_index=True).drop_duplicates(
            key_cols, keep="last").to_csv(cache_path, index=False)
    except OSError as e:
        print(f"[warn] could not write {cache_path}: {e}")

    d["condition"] = d["mouse"].map(C.CONDITIONS)
    d["imaged_depth_um"] = H
    d["occupancy"] = d["occupied_area_um2"] / d["brain_area_um2"]
    d["cellularity"] = d["total_gsc_volume_um3"] / (d["occupied_area_um2"] * H)
    d["burden_um"] = d["total_gsc_volume_um3"] / d["brain_area_um2"]
    d["diffuseness"] = d["occupancy"] / d["cellularity"]
    d.loc[~np.isfinite(d["diffuseness"]), "diffuseness"] = np.nan
    print(f"[info] {len(d)} slices ({n_read} computed, {len(d) - n_read} from the cache), "
          f"{int((d['n'] > 0).sum())} with GSC; H = {H:.1f} µm; "
          f"{'rotated' if APPLY_ROTATION else 'untransformed'}")

    if orient and CROSS_CHECK:
        on_disk = {(m, int(p)) for m, p in d.loc[d["n"] > 0, ["mouse", "pos"]].values}
        listed = set(orient)
        if on_disk - listed:
            print("[check] GSC-bearing slices NOT in the orientation CSV: "
                  + ", ".join(f"{m} pos {p}" for m, p in sorted(on_disk - listed)))
        if listed - on_disk:
            print("[check] orientation CSV slices without GSC on disk: "
                  + ", ".join(f"{m} pos {p}" for m, p in sorted(listed - on_disk)))
        if on_disk == listed:
            print(f"[check] orientation CSV matches the {len(listed)} GSC-bearing slices")
    return d


def aggregate(ps):
    """Per mouse: the slice mean of diffuseness over its GSC-bearing slices."""
    d = ps[ps["n"] > 0]
    if EXCLUDE_POSITION is not None:
        d = d[d["pos"] != EXCLUDE_POSITION]
    if MIN_OBJECTS > 0:
        d = d[d["n"] >= MIN_OBJECTS]
    rows = []
    for (mouse, cond), g in d.groupby(["mouse", "condition"], sort=False):
        v = g["diffuseness"].to_numpy(float)
        v = v[np.isfinite(v)]
        rows.append({"mouse": mouse, "condition": cond,
                     "slicemean": float(np.mean(v)) if v.size else np.nan,
                     "slice_sd": float(np.std(v, ddof=1)) if v.size > 1 else np.nan,
                     "n_slices": int(v.size),
                     "positions": ",".join(str(p) for p in sorted(g["pos"])),
                     "burden_um": float(g["total_gsc_volume_um3"].sum()
                                        / g["brain_area_um2"].sum())})
    agg = pd.DataFrame(rows)
    order = {c: i for i, c in enumerate(C.GROUPS)}
    agg["_o"] = agg["condition"].map(order).fillna(99)
    return agg.sort_values(["_o", "mouse"]).drop(columns="_o").reset_index(drop=True)


def stats_table(agg):
    rows = []
    for a, b in itertools.combinations(C.GROUPS, 2):
        va = agg.loc[agg.condition == a, "slicemean"].dropna().to_numpy(float)
        vb = agg.loc[agg.condition == b, "slicemean"].dropna().to_numpy(float)
        r = {"pair": f"{a} vs {b}", f"n_{a}": len(va), f"n_{b}": len(vb),
             f"mean_{a}": np.mean(va) if len(va) else np.nan,
             f"mean_{b}": np.mean(vb) if len(vb) else np.nan}
        if len(va) >= 2 and len(vb) >= 2:
            r["p_t"] = float(ttest_ind(va, vb).pvalue)
            r["p_mw"] = float(mannwhitneyu(va, vb, alternative="two-sided").pvalue)
        rows.append(r)
    return pd.DataFrame(rows)


def _stars(p):
    if not np.isfinite(p):
        return ""
    for thr, s in STAR_LEVELS:
        if p < thr:
            return s
    return "ns" if SHOW_NS else ""


def figure_main(agg, st, stem):
    """Bars = mean (+ SEM/SD) across mice, points = mice, bracket = WT vs KO."""
    fig, ax = plt.subplots(figsize=FIGSIZE_IN)
    rng = np.random.default_rng(7)
    top = 0.0
    for xi, cond in enumerate(C.GROUPS):
        g = agg[agg.condition == cond]
        v = g["slicemean"].to_numpy(float)
        ok = np.isfinite(v)
        if not ok.any():
            continue
        m = float(np.mean(v[ok]))
        e = np.nan
        if ok.sum() > 1 and ERROR in ("sem", "sd"):
            sd = float(np.std(v[ok], ddof=1))
            e = sd / np.sqrt(ok.sum()) if ERROR == "sem" else sd
        ax.bar(xi, m, width=BAR_WIDTH, color=C.CONDITION_COLORS.get(cond, "0.5"),
               alpha=BAR_ALPHA, edgecolor="black", lw=1.0, zorder=2)
        if np.isfinite(e):
            ax.errorbar(xi, m, yerr=e, fmt="none", ecolor="black", elinewidth=1.1,
                        capsize=5, capthick=1.1, zorder=4)
        j = rng.uniform(-0.15, 0.15, int(ok.sum()))
        ax.scatter(xi + j, v[ok], s=45, color=C.CONDITION_COLORS.get(cond, "0.5"),
                   edgecolor="black", lw=0.6, zorder=5)
        if ANNOTATE_MICE:
            for x_, y_, m_ in zip(xi + j, v[ok], g["mouse"].to_numpy()[ok]):
                ax.annotate(str(m_), (x_, y_), fontsize=6, xytext=(6, 0),
                            textcoords="offset points", va="center")
        top = max(top, float(np.max(v[ok])), m + (e if np.isfinite(e) else 0.0))
    top = top if top > 0 else 1.0

    y0, h = top * 1.07, top * 0.03
    if len(st) and len(C.GROUPS) == 2:
        p = st.iloc[0].get("p_mw" if SIG_TEST == "mw" else "p_t", np.nan)
        lab = _stars(p)
        if lab:
            ax.plot([0, 0, 1, 1], [y0, y0 + h, y0 + h, y0], lw=1.1, color="black")
            ax.text(0.5, y0 + h * 1.1, lab, ha="center", va="bottom",
                    fontsize=12 if lab != "ns" else 8)
    ax.set_xticks(range(len(C.GROUPS)))
    ax.set_xticklabels([f"{c}\n(n={int(agg.condition.eq(c).sum())})" for c in C.GROUPS])
    ax.set_xlim(-0.65, len(C.GROUPS) - 0.35)
    ax.set_ylim(0, top * 1.25)
    ax.set_ylabel(YLABEL)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save_fig(fig, stem, tight=True)


def figure_positions(ps, stem):
    """Per-slice diffuseness along the AP axis, one line per mouse; the excluded
    position is shaded, GSC-free slices are open circles at 0."""
    pos = sorted(pd.to_numeric(ps["pos"], errors="coerce").dropna().unique())
    xi = {p: i for i, p in enumerate(pos)}
    fig, ax = plt.subplots(figsize=(max(2.5, 1.2 * len(pos)), 3.0))
    if EXCLUDE_POSITION in xi:
        ax.axvspan(xi[EXCLUDE_POSITION] - 0.35, xi[EXCLUDE_POSITION] + 0.35,
                   color="0.85", alpha=0.6, zorder=0)
    for (mouse, cond), g in ps.groupby(["mouse", "condition"], sort=False):
        g = g.assign(_x=g["pos"].map(xi)).sort_values("_x")
        v, x = g["diffuseness"].to_numpy(float), g["_x"].to_numpy(float)
        ok = np.isfinite(v)
        color = C.CONDITION_COLORS.get(cond, "0.5")
        ax.plot(x[ok], v[ok], "-o", color=color, lw=1.2, ms=4.5, alpha=0.85,
                markeredgecolor="black", markeredgewidth=0.4, zorder=3)
        empty = (g["n"] == 0).to_numpy()
        if empty.any():
            ax.scatter(x[empty], np.zeros(empty.sum()), s=35, facecolor="none",
                       edgecolor=color, lw=1.1, zorder=3)
        if ok.any():
            ax.annotate(str(mouse), (x[ok][-1], v[ok][-1]), fontsize=6, xytext=(5, 0),
                        textcoords="offset points", va="center")
    ax.set_xticks(range(len(pos)))
    ax.set_xticklabels([str(int(p)) for p in pos])
    ax.set_xlabel("brain slice position")
    ax.set_ylabel("per-slice diffuseness")
    ax.set_ylim(bottom=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save_fig(fig, stem, tight=True)


def figure_burden(ps, agg, stem):
    """Left: per-slice diffuseness vs burden, with the within-mouse correlation (the
    one that matters for a slice mean). Right: mouse slice mean vs burden."""
    d = ps[ps["n"] > 0]
    if EXCLUDE_POSITION is not None:
        d = d[d["pos"] != EXCLUDE_POSITION]
    if MIN_OBJECTS > 0:
        d = d[d["n"] >= MIN_OBJECTS]
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
    x, y = d["burden_um"].to_numpy(float), d["diffuseness"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    for cond in C.GROUPS:
        m = ok & (d["condition"] == cond).to_numpy()
        axes[0].scatter(x[m], y[m], s=30, color=C.CONDITION_COLORS.get(cond, "0.5"),
                        edgecolor="black", lw=0.4, alpha=0.8, label=cond)
    if ok.sum() >= 3:
        lx, ly = np.log(x[ok]), np.log(y[ok])
        mice = d["mouse"].to_numpy()[ok]
        cx, cy = lx.copy(), ly.copy()
        for mo in np.unique(mice):              # centre within each mouse
            s = mice == mo
            if s.sum() >= 2:
                cx[s] -= cx[s].mean(); cy[s] -= cy[s].mean()
            else:
                cx[s] = np.nan; cy[s] = np.nan
        fin = np.isfinite(cx)
        txt = f"pooled r = {pearsonr(lx, ly)[0]:.2f}"
        if fin.sum() >= 3 and np.std(cx[fin]) > 0:
            txt += f"\nwithin-mouse r = {float(pearsonr(cx[fin], cy[fin])[0]):.2f}"
        axes[0].text(0.03, 0.97, txt, transform=axes[0].transAxes, va="top", fontsize=8)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("slice burden (µm)"); axes[0].set_ylabel("slice diffuseness")
    axes[0].legend(fontsize=7, loc="lower right")

    bx, by = agg["burden_um"].to_numpy(float), agg["slicemean"].to_numpy(float)
    ok2 = np.isfinite(bx) & np.isfinite(by) & (bx > 0) & (by > 0)
    for cond in C.GROUPS:
        m = ok2 & (agg["condition"] == cond).to_numpy()
        axes[1].scatter(bx[m], by[m], s=60, color=C.CONDITION_COLORS.get(cond, "0.5"),
                        edgecolor="black", lw=0.6)
    if ok2.sum() >= 3:
        axes[1].text(0.03, 0.97,
                     f"r = {pearsonr(np.log(bx[ok2]), np.log(by[ok2]))[0]:.2f}"
                     f"  ({int(ok2.sum())} mice)", transform=axes[1].transAxes,
                     va="top", fontsize=8)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("mouse burden, same slices (µm)")
    axes[1].set_ylabel("slice-mean diffuseness")
    fig.tight_layout()
    save_fig(fig, stem, tight=True)


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("diffuseness")
    ps = per_slice_terms(out_dir)
    agg = aggregate(ps)
    st = stats_table(agg)

    scope = ("all positions" if EXCLUDE_POSITION is None
             else f"position {EXCLUDE_POSITION} excluded")
    print(f"[info] slice mean over GSC-bearing slices, {scope}:")
    for _, r in agg.iterrows():
        print(f"         {r['mouse']} ({r['condition']}): {r['slicemean']:.3f} "
              f"(SD {r['slice_sd']:.3f}, {r['n_slices']} slices, pos {r['positions']})")
    for _, r in st.iterrows():
        if np.isfinite(r.get("p_t", np.nan)):
            print(f"[stats] {r['pair']}: t-test p = {r['p_t']:.3f}, "
                  f"Mann-Whitney p = {r['p_mw']:.3f}")

    tag = "_rotated" if APPLY_ROTATION else ""
    base = os.path.join(out_dir, f"diffuseness_slicemean{tag}")
    figure_main(agg, st, base)
    if POSITIONS_FIGURE:
        figure_positions(ps, base + "_positions")
    if BURDEN_FIGURE:
        figure_burden(ps, agg, base + "_burden_check")
    for df, suffix in ((ps, "per_slice"), (agg, "per_mouse"), (st, "stats")):
        p = f"{base}_{suffix}.csv"
        df.to_csv(p, index=False)
        print(f"[saved] {p}")


if __name__ == "__main__":
    main()
