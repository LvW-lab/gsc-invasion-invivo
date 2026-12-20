"""Whole-slice GSC local-cellularity panels for the representative slices.

The slices, their rotation angles and mirrors are config.PANEL_SLICES. Mirroring
(x -> -x) is applied first, then the rotation about the slice's volume-weighted GSC
centroid; the brain outline from the saved mask gets the same transform. Mirroring
destroys left/right identity, so such panels are titled in crimson "MIRRORED".
The grid stays axis-aligned, so diffuseness wobbles slightly with the angle: the
table printed per slice gives the shift against the untransformed slice.

1. One grid figure with all panels at a shared scale and a shared colour scale.
2. One tall, narrow single-bar figure per metric per slice (bars/).
3. One stacked panel of horizontal bars: diffuseness per slice, in PANEL_ORDER,
   optionally with the FN1 image intensity of the same slice as a second bar
   (the same FN1 pixels as the FN1 overlay).

Output: <out>/panels/
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from gsc_invasion import cli, fn1
from gsc_invasion import config as C
from gsc_invasion.grid import bbox, payload
from gsc_invasion.panels import (cellularity_panel, in_panel_order, load_panel_slices,
                                 panel_size)
from gsc_invasion.plotting import save_fig
from gsc_invasion.slices import depth_um

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
DRAW_BARS = True
BAR_METRICS = (("occupancy", "occupancy"),          # (payload key, y label)
               ("cellularity", "mean cellularity"),
               ("diffuseness", "diffuseness"))
BAR_FIGSIZE_IN = (0.7, 2.0)   # (width, height) of the PLOT AREA: narrow x, long y
BAR_SHARED_YLIM = True        # same y range per metric across all slices

DRAW_HPANEL = True
HPANEL_METRIC = "diffuseness"       # payload key: diffuseness/occupancy/cellularity
HPANEL_FIGSIZE_IN = (1.2, 6.0)      # EXACT saved size (width, height) in inches
HPANEL_MARGINS_IN = (0.15, 0.15, 0.35, 0.05)   # left, right, top, bottom
HPANEL_XMAX = None                  # None -> auto (max * 1.1); fix it to match figures
HPANEL_XLABEL = ""                  # e.g. "diffuseness"; drawn above the top axis
HPANEL_BAR_HEIGHT = 0.6             # fraction of each row filled by its bar
HPANEL_SHOW_IDS = False             # mouse number next to each bar (for checking)
HPANEL_SHOW_VALUES = False          # value printed at the end of each bar
HPANEL_FONTSIZE = 7
HPANEL_FN1 = True                   # second bar: FN1 image intensity, own axis below
FN1_BAR_STAT = "region"             # "region": summed FN1 intensity / GSC region area
                                    #   (no FN1 counts as 0)
                                    # "fn1": mean over the FN1 pixels only
HPANEL_FN1_XMAX = None
HPANEL_FN1_XLABEL = ""
HPANEL_FN1_COLOR = "#c000a8"
# ----------------------------------------------------------------------------


def print_table(specs, payloads, base):
    """Metrics per slice, with the shift in diffuseness against the untransformed slice."""
    print("\n  mouse     pos  well    angle  mir      c        o        D   "
          "occupied   dD vs untransformed")
    for s, p, b in zip(specs, payloads, base):
        if not p["usable"]:
            print(f"  {p['mouse']:<9} {s['position']:>3}  {p['well']:<6} "
                  f"{p['angle']:+7.1f}  {'M' if p['mirror'] else '-':^3}  (no GSC)")
            continue
        dd = ((p["diffuseness"] - b["diffuseness"]) / b["diffuseness"] * 100
              if b["usable"] and np.isfinite(b["diffuseness"]) and b["diffuseness"]
              else float("nan"))
        print(f"  {p['mouse']:<9} {s['position']:>3}  {p['well']:<6} "
              f"{p['angle']:+7.1f}  {'M' if p['mirror'] else '-':^3}  "
              f"{p['cellularity']:7.4f}  {p['occupancy']:7.4f}  "
              f"{p['diffuseness']:7.4f}  {p['n_occupied']:8d}   {dd:+6.2f}%")
    if any(p["mirror"] for p in payloads):
        print("  [note] M = mirrored: left/right identity is not preserved.")
    print()


def grid_figure(payloads, specs, width, height, stem):
    n = len(payloads)
    ncols = min(C.PANEL_NCOLS, n)
    nrows = int(np.ceil(n / ncols))
    pw = C.PANEL_WIDTH_IN
    ph = pw * height / width + 0.6          # + room for the 3-line title
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(pw * ncols + 0.9, ph * nrows + 0.6))
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, p, s in zip(axes.flat, payloads, specs):
        cellularity_panel(ax, p, s, width, height)
    fig.suptitle(f"{C.TARGET_SURFACE} local cellularity — transformed slices; "
                 f"{width:.0f}×{height:.0f} µm panels, {C.VOXEL_UM:.0f} µm voxels",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1 - 0.8 / fig.get_figwidth(), 0.96])
    cax = fig.add_axes([1 - 0.65 / fig.get_figwidth(), 0.2, 0.012, 0.6])
    cb = fig.colorbar(ScalarMappable(Normalize(C.CELLULARITY_VMIN, C.CELLULARITY_VMAX),
                                     cmap=C.CELLULARITY_CMAP), cax=cax)
    cb.set_label("local cellularity", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    save_fig(fig, stem, dpi=150, tight=True)


def bar_figures(payloads, specs, out_dir):
    """One tall, narrow single-bar figure per metric per slice."""
    bar_dir = os.path.join(out_dir, "bars")
    os.makedirs(bar_dir, exist_ok=True)
    for key, label in BAR_METRICS:
        vals = [p[key] for p in payloads if p["usable"] and np.isfinite(p[key])]
        ymax = max(vals) * 1.15 if BAR_SHARED_YLIM and vals else None
        for p, s in zip(payloads, specs):
            v = p[key] if p["usable"] else float("nan")
            # fixed-size axes in inches (no tight_layout) so every bar figure has the
            # same plot area; bbox_inches="tight" then trims the spare margin
            aw, ah = BAR_FIGSIZE_IN
            fw, fh = aw + 1.5, ah + 1.2
            fig = plt.figure(figsize=(fw, fh))
            ax = fig.add_axes([1.0 / fw, 0.6 / fh, aw / fw, ah / fh])
            if np.isfinite(v):
                ax.bar([0], [v], width=0.6,
                       color=C.CONDITION_COLORS.get(p["condition"], "0.5"),
                       edgecolor="0.15", lw=0.6)
                ax.text(0, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
            else:
                ax.text(0, 0.5, "no GSC", ha="center", va="center",
                        transform=ax.get_xaxis_transform(), fontsize=7, color="0.5")
            ax.set_xlim(-0.6, 0.6)
            ax.set_ylim(0, ymax if ymax else
                        (v * 1.15 if np.isfinite(v) and v > 0 else 1.0))
            ax.set_xticks([0])
            ax.set_xticklabels([f"{p['mouse']}\npos {s['position']}"], fontsize=7)
            ax.set_ylabel(label, fontsize=8)
            ax.tick_params(axis="y", labelsize=7)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            save_fig(fig, os.path.join(bar_dir, f"{C.TARGET_SURFACE}_{key}_"
                                                f"{p['mouse']}p{s['position']}"),
                     dpi=150, tight=True)


def fn1_bar_value(sl, p, s, depth):
    """FN1 image intensity of the slice, from the pixels the FN1 overlay draws ->
    (value, FN1 area, GSC region area) in um^2."""
    v = fn1.ims_voxels(sl, p, fn1.load_filtered(sl), s["angle"], s["mirror"],
                       s["position"], depth)
    if v is None:
        return np.nan, 0, np.nan
    return (v["mean_region"] if FN1_BAR_STAT == "region" else v["mean_all"],
            v["vol_total"], v["region_area"])


def hpanel_figure(payloads, slices, specs, depth, stem):
    """One figure, one horizontal bar per slice, value axis at the top."""
    rows = in_panel_order(list(zip(payloads, slices)), specs)
    vals = np.array([p[HPANEL_METRIC] if p["usable"] else np.nan for (p, _), _ in rows],
                    float)
    xmax = HPANEL_XMAX or (np.nanmax(vals) * 1.1 if np.isfinite(vals).any() else 1.0)

    fw, fh = HPANEL_FIGSIZE_IN
    ml, mr, mt, mb = HPANEL_MARGINS_IN
    if HPANEL_FN1 and mb < 0.3:
        mb = 0.35                                # room for the FN1 axis at the bottom
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([ml / fw, mb / fh, (fw - ml - mr) / fw, (fh - mt - mb) / fh])

    fs = HPANEL_FONTSIZE
    y = np.arange(len(rows))
    bh, dy = HPANEL_BAR_HEIGHT, 0.0
    ax2 = None
    if HPANEL_FN1:                               # two bars per row: the metric, FN1
        bh, dy = HPANEL_BAR_HEIGHT / 2, HPANEL_BAR_HEIGHT / 4
        what = ("over the whole GSC region (no FN1 = 0)" if FN1_BAR_STAT == "region"
                else "over all FN1 pixels (area-weighted)")
        print(f"\n  FN1 bar: mean FN1 image intensity {what}, as in the FN1 overlay")
        print("  mouse     pos   FN1 bar   FN1 area (mm²)   GSC region (mm²)   FN1 cover")
        fvals = []
        for (p, sl), s in rows:
            f, area, reg = fn1_bar_value(sl, p, s, depth)
            fvals.append(f)
            print(f"  {p['mouse']:<9} {s['position']:>3}  {f:8.1f}  {area / 1e6:12.3f}  "
                  f"{reg / 1e6:17.3f}   {area / reg if reg else np.nan:8.1%}")
        fvals = np.array(fvals, float)
        fmax = HPANEL_FN1_XMAX or (np.nanmax(fvals) * 1.1
                                   if np.isfinite(fvals).any() else 1.0)
        ax2 = ax.twiny()
        for yi, f in zip(y, fvals):
            if np.isfinite(f):
                ax2.barh(yi + dy, f, height=bh, color=HPANEL_FN1_COLOR,
                         edgecolor="0.15", lw=0.5)
                if HPANEL_SHOW_VALUES:
                    ax2.text(f, yi + dy, f" {f:.0f}", ha="left", va="center",
                             fontsize=fs - 1)
            else:
                ax2.text(0, yi + dy, " no FN1", ha="left", va="center",
                         fontsize=fs - 1, color="0.5")
        ax2.set_xlim(0, fmax)
        ax2.xaxis.tick_bottom()
        ax2.xaxis.set_label_position("bottom")
        ax2.tick_params(axis="x", labelsize=fs, length=2.5, pad=1.5,
                        colors=HPANEL_FN1_COLOR)
        if HPANEL_FN1_XLABEL:
            ax2.set_xlabel(HPANEL_FN1_XLABEL, fontsize=fs, labelpad=2,
                           color=HPANEL_FN1_COLOR)
        for side in ("top", "right"):
            ax2.spines[side].set_visible(False)
        ax2.spines["bottom"].set_color(HPANEL_FN1_COLOR)

    for yi, v, ((p, _), s) in zip(y, vals, rows):
        yi = yi - dy
        if np.isfinite(v):
            ax.barh(yi, v, height=bh, color=C.CONDITION_COLORS.get(p["condition"], "0.5"),
                    edgecolor="0.15", lw=0.5)
            if HPANEL_SHOW_VALUES:
                ax.text(v, yi, f" {v:.2f}", ha="left", va="center", fontsize=fs - 1)
        else:
            ax.text(0, yi, " no GSC", ha="left", va="center", fontsize=fs - 1, color="0.5")
        if HPANEL_SHOW_IDS:
            ax.text(xmax, yi, p["mouse"], ha="right", va="center", fontsize=fs - 2,
                    color="0.4")

    ax.set_ylim(len(rows) - 0.5, -0.5)          # first in the order at the top
    if ax2 is not None:
        ax2.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, xmax)
    ax.set_yticks([])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", labelsize=fs, length=2.5, pad=1.5)
    if HPANEL_XLABEL:
        ax.set_xlabel(HPANEL_XLABEL, fontsize=fs, labelpad=2)
    for side in ("bottom", "right"):
        ax.spines[side].set_visible(False)
    # no bbox 'tight' here: the figure keeps its exact size
    save_fig(fig, f"{stem}_hpanel_{HPANEL_METRIC}" + ("_FN1" if HPANEL_FN1 else ""))


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("panels")
    depth = depth_um()
    print(f"[info] depth H = {depth:.1f} µm")
    specs, slices, payloads = load_panel_slices(depth)
    base = [payload(sl, depth, 0.0, False, with_brain=False) for sl in slices]
    print_table(specs, payloads, base)

    width, height = panel_size(bbox(p) for p in payloads)
    print(f"[info] panel {width:.0f} × {height:.0f} µm, colour scale "
          f"{C.CELLULARITY_VMIN:g}-{C.CELLULARITY_VMAX:g}")
    stem_name = (f"{C.TARGET_SURFACE}_cellularity_"
                 + "_".join(f"{s['mouse']}p{s['position']}" for s in specs[:6])
                 + (f"_plus{len(specs) - 6}" if len(specs) > 6 else ""))
    stem = os.path.join(out_dir, stem_name)

    grid_figure(payloads, specs, width, height, stem)
    if DRAW_BARS:
        bar_figures(payloads, specs, out_dir)
    if DRAW_HPANEL:
        hpanel_figure(payloads, slices, specs, depth, stem)


if __name__ == "__main__":
    main()
