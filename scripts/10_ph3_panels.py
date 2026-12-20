"""pHH3 panels, and pHH3 against local cellularity.

pHH3 objects come from gsc_invasion.ph3 (the filters are config.PH3_*); the panels
reuse the FN1 panel drawing (grey brain, muted cellularity, WT/KO frame).

PART 1  panels: one per slice in config.PANEL_SLICES, with the same rotation and
        mirror as the cellularity plots, stacked like the FN1 figure; the filtered,
        GSC-proximal pHH3 objects are drawn as dots.
PART 2  pHH3 vs local cellularity, every slice of every mouse except
        EXCLUDE_POSITIONS, on the unrotated voxel grid. Voxels go in equal-width
        bins of linear cellularity; per MOUSE (its slices pooled):
            mean         pHH3 objects per voxel
            per_gsc      pHH3 per mm³ GSC volume in the bin (relative to tumour:
                         sum pHH3 / sum GSC volume, the proliferation index per
                         cellularity bin)
            share        % of that mouse's pHH3 that falls in the bin (bins without
                         voxels or pHH3 = 0 %, so each mouse adds up to 100 %)
            enrichment   share of pHH3 / share of GSC volume in the bin: 1 = as many
                         mitoses as the tumour present there predicts. Separates
                         WHERE the tumour is from how fast it divides there.
            group_share  % of ALL pHH3 of the group (mice and slices pooled) in the
                         bin; one pooled value per group, no SEM, so mice with more
                         pHH3 weigh more.
        then mean +/- SEM of mice for WT and KO; one figure per metric.

Output: <out>/ph3/
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from gsc_invasion import cli, ph3
from gsc_invasion import config as C
from gsc_invasion.grid import bbox, payload, rotate_xy, voxel_counts
from gsc_invasion.panels import (fn1_colormaps, fn1_panel, in_panel_order,
                                 load_panel_slices, panel_size, stack_axes)
from gsc_invasion.plotting import save_fig, style_axes
from gsc_invasion.slices import collect_slices, depth_um, load_slice

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
MAKE_PANELS = True
DOT_COLOR = "#00a651"          # pHH3 dots (green: apart from grey and the blue/red frames)
DOT_SIZE = 4.0                 # points^2 in the stacked figure
DOT_EDGE = "white"
DOT_EDGE_LW = 0.25

MAKE_LINES = True
EXCLUDE_POSITIONS = (1,)
MICE = None                    # None -> all mice in config.CONDITIONS
VOXELS = "gsc"                 # "gsc": voxels with GSC; "brain": + brain voxels
                               #   without GSC (cellularity 0; needs brain masks)
LINE_METRICS = ("mean", "per_gsc", "share", "group_share", "enrichment")
LINE_BINS = 8                  # equal-width cellularity bins (pHH3 is sparse)
LINE_XMAX_Q = 0.99             # x range 0 .. this quantile of voxel cellularity
LINE_MIN_VOXELS = 5            # a mouse's bin with fewer voxels is left out
LINE_MIN_MICE = 2              # a bin is drawn when this many mice have it
FIGSIZE_IN = (2.0, 2.0)
FONTSIZE = 7
# ----------------------------------------------------------------------------

LABELS = {"mean": "pHH3 per voxel (mean)",
          "per_gsc": "pHH3 per mm³ GSC",
          "share": "% of the mouse's pHH3",
          "group_share": "% of the group's pHH3",
          "enrichment": "pHH3 enrichment\n(% pHH3 / % GSC volume)"}


# ------------------------------- PART 1 -------------------------------------
def make_panels(depth, out_dir):
    specs, slices, payloads = load_panel_slices(depth)
    pts = []
    print("\n  mouse     pos  well    pHH3 raw  after filters  GSC-proximal (drawn)")
    for sl, s, p in zip(slices, specs, payloads):
        objs, n_raw, n_filt = ph3.filtered(sl)
        xy = objs[["x", "y"]].to_numpy(float)
        if len(xy) and "centroid" in p:
            xy = rotate_xy(xy, s["angle"], p["centroid"], mirror=s["mirror"]) - p["centroid"]
        pts.append(xy)
        print(f"  {sl['mouse']:<9} {s['position']:>3}  {sl['well']:<6} {n_raw:9d} "
              f"{n_filt:14d} {len(objs):14d}")

    width, height = panel_size(bbox(p) for p in payloads)
    gsc_cmap, _ = fn1_colormaps()
    items = in_panel_order(list(zip(payloads, pts)), specs)
    fig, axes = stack_axes(len(items), width, height)
    for ax, ((p, xy), s) in zip(axes, items):
        fn1_panel(ax, p, None, s, "intensity", Normalize(0, 1), width, height,
                  gsc_cmap, gsc_cmap, title=False, frame_lw=C.STACK_FRAME_LW)
        if len(xy):
            ax.scatter(xy[:, 0], xy[:, 1], s=DOT_SIZE, color=DOT_COLOR,
                       edgecolors=DOT_EDGE, linewidths=DOT_EDGE_LW, zorder=3)
    stem = os.path.join(out_dir, "pH3_overlay_" + "_".join(
        f"{s['mouse']}p{s['position']}" for _, s in items[:6]))
    save_fig(fig, stem, dpi=600)

    cfig = plt.figure(figsize=(1.0, 2.4))
    cax = cfig.add_axes([0.2, 0.25, 0.12, 0.67])
    cb = cfig.colorbar(ScalarMappable(Normalize(C.CELLULARITY_VMIN, C.CELLULARITY_VMAX),
                                      gsc_cmap), cax=cax)
    cb.set_label(f"{C.TARGET_SURFACE} local cellularity", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    lax = cfig.add_axes([0.05, 0.02, 0.9, 0.15]); lax.axis("off")
    lax.scatter([0.15], [0.5], s=DOT_SIZE * 3, color=DOT_COLOR, edgecolors=DOT_EDGE,
                linewidths=DOT_EDGE_LW)
    lax.text(0.3, 0.5, "pHH3", va="center", fontsize=7)
    lax.set_xlim(0, 1); lax.set_ylim(0, 1)
    save_fig(cfig, f"{stem}_colorbar", tight=True)


# ------------------------------- PART 2 -------------------------------------
def slice_voxels(mouse, position, depth):
    """-> (DataFrame of voxels, pHH3 count in voxels without GSC)."""
    sl = load_slice(mouse, position)
    p = payload(sl, depth, 0.0, False, with_brain=(VOXELS == "brain"))
    if not p.get("usable"):
        return None
    objs, _, _ = ph3.filtered(sl)
    b = p["bin_um"]
    cell = {tuple(k): d for k, d in zip(p["keys"], p["vox_dens"])}
    if VOXELS == "brain":
        for k in p.get("brain_keys", []):
            cell.setdefault(tuple(k), 0.0)
    cnt = voxel_counts(objs[["x", "y"]].to_numpy(float), p)
    outside = sum(n for k, n in cnt.items() if k not in cell)
    keys = list(cell)
    df = pd.DataFrame({"mouse": str(mouse), "condition": sl["condition"],
                       "position": int(position), "well": sl["well"],
                       "ix": [k[0] for k in keys], "iy": [k[1] for k in keys],
                       "cellularity": [cell[k] for k in keys],
                       "gsc_volume_um3": [cell[k] * b * b * depth for k in keys],
                       "ph3_n": [cnt.get(k, 0) for k in keys]})
    return df, outside


def make_lines(depth, out_dir):
    parts, counts = [], []
    for d, outside in collect_slices(lambda m, q: slice_voxels(m, q, depth),
                                     MICE, EXCLUDE_POSITIONS):
        if d is None or not len(d):
            continue
        parts.append(d)
        counts.append(dict(mouse=d["mouse"].iloc[0], condition=d["condition"].iloc[0],
                           position=int(d["position"].iloc[0]),
                           ph3_in_voxels=int(d["ph3_n"].sum()),
                           ph3_outside_voxels=outside, n_voxels=len(d)))
    if not parts:
        raise SystemExit("[error] no voxels")
    vox = pd.concat(parts, ignore_index=True)
    vox.to_csv(os.path.join(out_dir, "pH3_voxels.csv"), index=False)
    cnt = pd.DataFrame(counts)
    cnt.to_csv(os.path.join(out_dir, "pH3_filter_counts.csv"), index=False)
    print(f"\n[info] {int(cnt['ph3_in_voxels'].sum())} filtered pHH3 in {VOXELS} voxels, "
          f"{int(cnt['ph3_outside_voxels'].sum())} in voxels without GSC"
          + (" (not counted)" if VOXELS == "gsc" else " / outside the brain mask")
          + f"; positions {EXCLUDE_POSITIONS} left out")

    top = float(np.quantile(vox["cellularity"], LINE_XMAX_Q))
    w = top / LINE_BINS
    vox["bin"] = np.where(vox["cellularity"] <= top,
                          np.clip(np.floor(vox["cellularity"] / w), 0, LINE_BINS - 1),
                          -1).astype(int)
    mids = (np.arange(LINE_BINS) + 0.5) * w
    v = vox[vox["bin"] >= 0]
    g = v.groupby(["condition", "mouse", "bin"]).agg(
        n_voxels=("ph3_n", "size"), ph3=("ph3_n", "sum"),
        gsc_um3=("gsc_volume_um3", "sum")).reset_index()
    tot = v.groupby("mouse")["ph3_n"].sum()
    gtot = v.groupby("mouse")["gsc_volume_um3"].sum()
    g["mean"] = g["ph3"] / g["n_voxels"]
    g["per_gsc"] = np.where(g["gsc_um3"] > 0, g["ph3"] / g["gsc_um3"] * 1e9, np.nan)
    g["share"] = 100 * g["ph3"] / g["mouse"].map(tot).replace(0, np.nan)
    g["gsc_share"] = 100 * g["gsc_um3"] / g["mouse"].map(gtot).replace(0, np.nan)
    # observed / expected: the pHH3 share over the share of tumour (GSC volume)
    g["enrichment"] = np.where(g["gsc_share"] > 0, g["share"] / g["gsc_share"], np.nan)
    few = g["n_voxels"] < LINE_MIN_VOXELS
    g.loc[few, ["mean", "per_gsc", "enrichment"]] = np.nan   # share: bins add up to 100 %
    g["cellularity_mid"] = mids[g["bin"]]
    g.to_csv(os.path.join(out_dir, "pH3_vs_cellularity_bins.csv"), index=False)

    # pooled share per group
    gs = (v.groupby(["condition", "bin"])["ph3_n"].sum().unstack("bin")
          .reindex(columns=range(LINE_BINS), fill_value=0).fillna(0))
    gs = 100 * gs.div(gs.sum(axis=1).replace(0, np.nan), axis=0)
    gs_out = gs.stack().rename("pct_of_group_pH3").reset_index()
    gs_out["cellularity_mid"] = mids[gs_out["bin"]]
    gs_out.to_csv(os.path.join(out_dir, "pH3_group_share_bins.csv"), index=False)

    fs = FONTSIZE
    col = {c: C.CONDITION_COLORS.get(c, "0.5") for c in C.GROUPS}
    for metric in LINE_METRICS:
        fig, ax = plt.subplots(figsize=FIGSIZE_IN)
        if metric == "group_share":
            for c in C.GROUPS:
                if c not in gs.index:
                    continue
                n_m = v.loc[v["condition"] == c, "mouse"].nunique()
                n_e = int(v.loc[v["condition"] == c, "ph3_n"].sum())
                ax.plot(mids, gs.loc[c].to_numpy(), color=col[c], lw=1.4, marker="o",
                        ms=2.5, label=f"{c} ({n_e} pHH3, {n_m} mice)")
        else:
            for c in C.GROUPS:
                mb = (g[g["condition"] == c].pivot(index="mouse", columns="bin",
                                                   values=metric)
                      .reindex(columns=range(LINE_BINS)))
                if metric == "share":                # no pHH3 / no voxels in a bin = 0 %
                    mb = mb.fillna(0.0)
                if mb.empty:
                    continue
                mu, se = mb.mean(), mb.sem().fillna(0)
                ok = (mb.notna().sum() >= LINE_MIN_MICE).to_numpy()
                ax.fill_between(mids[ok], (mu - se)[ok], (mu + se)[ok], color=col[c],
                                alpha=0.2, lw=0)
                ax.plot(mids[ok], mu[ok], color=col[c], lw=1.4, marker="o", ms=2.5,
                        label=f"{c} (n = {len(mb)})")
        ax.set_xlim(0, top)
        ax.set_ylim(bottom=0)
        if metric == "enrichment":
            ax.axhline(1, color="0.5", lw=0.6, ls="--")
        ax.set_xlabel("local cellularity", fontsize=fs)
        ax.set_ylabel(LABELS[metric], fontsize=fs)
        ax.legend(fontsize=fs - 1, frameon=False,
                  loc="upper right" if metric in ("group_share", "share") else "best")
        style_axes(ax, fs)
        fig.tight_layout()
        save_fig(fig, os.path.join(out_dir, f"pH3_vs_cellularity_{metric}"))

    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        mets = [m for m in LINE_METRICS if m in g.columns]
        summ = g.groupby(["condition", "bin"])[mets].agg(["mean", "sem", "count"])
        summ.insert(0, "cellularity_mid", mids[summ.index.get_level_values("bin")])
        print("\n  per cellularity bin: mean / SEM / n mice")
        print(summ.to_string())
        print("\n  % of the group's pHH3 per cellularity bin (pooled)")
        print(gs.round(1).to_string())


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("ph3")
    depth = depth_um()
    if MAKE_PANELS:
        make_panels(depth, out_dir)
    if MAKE_LINES:
        make_lines(depth, out_dir)


if __name__ == "__main__":
    main()
