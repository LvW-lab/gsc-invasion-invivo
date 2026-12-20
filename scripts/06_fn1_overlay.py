"""FN1 over the GSC local cellularity, for the representative slices.

Same slices, angles and mirrors as the cellularity panels. Per slice, on the same
VOXEL_UM grid:
  * light grey   brain voxels (from the saved masks) without GSC or FN1
  * grey ramp    GSC local cellularity, muted (darker grey = more GSC)
  * magenta      voxels that contain FN1. Every voxel with FN1 is at least light
                 magenta, so presence is always visible.

MODES picks the magenta scale:
  "intensity"  FN1 channel intensity per voxel (FN_IMS_VOXEL_STAT of its FN1 pixels)
  "volume"     FN1 area fraction of the voxel ("ims"), or the FN1 volume fraction
               computed like local cellularity ("surfaces")

Colour ranges are shared by all panels of a figure. Left at None they are taken
from the data (and printed), so set them to fixed numbers to compare figures.

LAYOUT:
  "stack"  one column, panels touching so the WT/KO frames of neighbouring panels
           overlap; no titles; exact size, ready to drop into a figure. Order =
           config.PANEL_ORDER. Colour bars go to a separate file.
  "grid"   overview with titles and colour bars

Output: <out>/fn1/overlay/
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from gsc_invasion import cli, fn1
from gsc_invasion import config as C
from gsc_invasion.errors import PipelineError
from gsc_invasion.panels import (fn1_bbox, fn1_colormaps, fn1_panel, in_panel_order,
                                 load_panel_slices, panel_size, stack_axes)
from gsc_invasion.plotting import save_fig
from gsc_invasion.slices import depth_um

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
MODES = ("intensity",)          # add "volume" for the FN1 volume/area-fraction figure
VOLUME_RANGE = (0.0, None)      # None -> data p99
INTENSITY_RANGE = (None, 4000)  # None -> data p1 / p99; values above the max get the
                                # darkest magenta
LAYOUT = "stack"                # "stack" or "grid"
# ----------------------------------------------------------------------------


def fn1_voxels_of(sl, p, s, depth):
    """FN1 per voxel of one slice, by config.FN_SOURCE."""
    fn, n_bright, n_out = fn1.filter_objects(sl, fn1.load(sl))
    if C.FN_SOURCE == "ims":
        v = fn1.ims_voxels(sl, p, fn, s["angle"], s["mirror"], s["position"], depth)
        if v is not None:
            near = (f", {v['near_gsc_frac']:.0%} of FN1 is within {C.FN_NEAR_GSC_UM:g} µm "
                    f"of GSC" if C.FN_NEAR_GSC_UM is not None else "")
            print(f"  {'':<9} {'':>3}  {'':<6} image: cut {v['threshold']:.0f} "
                  f"(surfaces {v['thr_surf']:.0f}, background {v['bg']:.0f} + "
                  f"{C.FN_IMS_BG_K} x {v['bg_spread']:.0f}); FN1 area "
                  f"{v['vol_total'] / 1e6:.3f} mm² = {v['brain_frac']:.1%} of brain"
                  + near + ("   <-- check" if v["brain_frac"] > 0.3 else ""))
    else:
        v = fn1.surface_voxels(p, fn, depth, s["angle"], s["mirror"])
    return v, n_bright, n_out


def value_range(rng, allvals, lo_pct, hi_pct):
    lo, hi = rng
    v = allvals[np.isfinite(allvals)]
    if lo is None:
        lo = float(np.percentile(v, lo_pct)) if v.size else 0.0
    if hi is None:
        hi = float(np.percentile(v, hi_pct)) if v.size else 1.0
    if hi <= lo:
        hi = lo + (abs(lo) * 0.1 or 1.0)
    return lo, hi


def stack_figure(payloads, fvox, specs, mode, norm, label, width, height,
                 gsc_cmap, fn_cmap, stem):
    """Panels in one column, touching; colour bars as a separate small figure."""
    items = in_panel_order(list(zip(payloads, fvox)), specs)
    fig, axes = stack_axes(len(items), width, height)
    for ax, ((p, v), s) in zip(axes, items):
        fn1_panel(ax, p, v, s, mode, norm, width, height, gsc_cmap, fn_cmap,
                  title=False, frame_lw=C.STACK_FRAME_LW)
    print("[info] stack order (top -> bottom): "
          + ", ".join(f"{s['mouse']} p{s['position']}" for _, s in items))
    save_fig(fig, f"{stem}_stack")        # exact size, no 'tight'

    cfig = plt.figure(figsize=(1.6, 2.4))
    for k, (sm, lab) in enumerate([
            (ScalarMappable(norm, fn_cmap), label),
            (ScalarMappable(Normalize(C.CELLULARITY_VMIN, C.CELLULARITY_VMAX), gsc_cmap),
             f"{C.TARGET_SURFACE} local cellularity")]):
        cax = cfig.add_axes([0.12 + 0.5 * k, 0.08, 0.08, 0.84])
        cb = cfig.colorbar(sm, cax=cax)
        cb.set_label(lab, fontsize=7)
        cb.ax.tick_params(labelsize=6)
    save_fig(cfig, f"{stem}_colorbars", tight=True)


def grid_figure(payloads, fvox, specs, mode, norm, label, width, height,
                gsc_cmap, fn_cmap, stem):
    n = len(payloads)
    ncols = min(C.PANEL_NCOLS, n)
    nrows = int(np.ceil(n / ncols))
    pw = C.PANEL_WIDTH_IN
    ph = pw * height / width + 0.5
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(pw * ncols + 1.6, ph * nrows + 0.6))
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, p, v, s in zip(axes.flat, payloads, fvox, specs):
        fn1_panel(ax, p, v, s, mode, norm, width, height, gsc_cmap, fn_cmap)
    fig.suptitle(f"FN1 ({mode}) over {C.TARGET_SURFACE} local cellularity; "
                 f"{width:.0f}×{height:.0f} µm panels, {C.VOXEL_UM:.0f} µm voxels",
                 fontsize=10)
    W = fig.get_figwidth()
    fig.tight_layout(rect=[0, 0, 1 - 1.5 / W, 0.96])
    for k, (sm, lab) in enumerate([
            (ScalarMappable(norm, fn_cmap), label),
            (ScalarMappable(Normalize(C.CELLULARITY_VMIN, C.CELLULARITY_VMAX), gsc_cmap),
             f"{C.TARGET_SURFACE} local cellularity")]):
        cax = fig.add_axes([1 - (1.35 - 0.7 * k) / W, 0.2, 0.012, 0.6])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(lab, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    save_fig(fig, stem, dpi=150, tight=True)


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("fn1", "overlay")
    depth = depth_um()
    specs, slices, payloads = load_panel_slices(depth)

    fvox = []
    print(f"\n  mouse     pos  well    FN1 obj  FN1 vox  "
          f"{'FN1 area (µm²)' if C.FN_SOURCE == 'ims' else 'FN1 vol (µm³) '}"
          f"  FN1 vox with GSC   dropped: outside brain / too bright")
    for sl, s, p in zip(slices, specs, payloads):
        v, n_bright, n_out = fn1_voxels_of(sl, p, s, depth)
        fvox.append(v)
        drop = f"   {n_out} / {n_bright}"
        if v is None:
            print(f"  {sl['mouse']:<9} {s['position']:>3}  {sl['well']:<6}  (no FN1){drop}")
            continue
        both = (len({tuple(k) for k in v["keys"]} & {tuple(k) for k in p["keys"]})
                if p["usable"] else 0)
        print(f"  {sl['mouse']:<9} {s['position']:>3}  {sl['well']:<6} {v['n']:8d} "
              f"{len(v['keys']):8d}  {v['vol_total']:13.0f}   "
              f"{both / len(v['keys']):6.1%}{drop}")
    print()

    width, height = panel_size(fn1_bbox(p, v) for p, v in zip(payloads, fvox))
    gsc_cmap, fn_cmap = fn1_colormaps()
    stem_name = ("_".join(f"{s['mouse']}p{s['position']}" for s in specs[:6])
                 + (f"_plus{len(specs) - 6}" if len(specs) > 6 else ""))

    for mode in MODES:
        allv = np.concatenate([v[mode] for v in fvox if v is not None] or [np.array([])])
        if mode == "volume":
            lo, hi = value_range(VOLUME_RANGE, allv, 1, 99)
            label = ("FN1 area fraction per voxel" if C.FN_SOURCE == "ims"
                     else "FN1 volume fraction per voxel")
        else:
            lo, hi = value_range(INTENSITY_RANGE, allv, 1, 99)
            label = (f"FN1 image intensity ({C.FN_IMS_VOXEL_STAT} of FN1 pixels)"
                     if C.FN_SOURCE == "ims" else
                     f"FN1 {dict(max='max', sum='summed').get(C.FN_INTENSITY_STAT, 'mean')} "
                     f"intensity Ch={C.FN_CHANNEL}")
        print(f"[info] {mode}: magenta scale {lo:.4g} - {hi:.4g}  (set the range in the "
              f"settings block to fix it)")
        norm = Normalize(lo, hi)
        stem = os.path.join(out_dir, f"FN1_{mode}_{stem_name}")
        if LAYOUT == "stack":
            stack_figure(payloads, fvox, specs, mode, norm, label, width, height,
                         gsc_cmap, fn_cmap, stem)
        elif LAYOUT == "grid":
            grid_figure(payloads, fvox, specs, mode, norm, label, width, height,
                        gsc_cmap, fn_cmap, stem)
        else:
            raise PipelineError(f'LAYOUT must be "stack" or "grid", got {LAYOUT!r}')


if __name__ == "__main__":
    main()
