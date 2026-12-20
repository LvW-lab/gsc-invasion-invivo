"""Preview per-slice brain-mask settings (config.MASK_TWEAKS) before applying them.

For each slice in MASK_TWEAKS: Hoechst projection | intensity histogram with the
Otsu and used cuts | saved mask (yellow, dashed) and the mask with the tweak (cyan)
+ GSC centroids, plus the areas and % GSC inside, saved vs new.

Nothing is overwritten here: when the preview looks right, run 02_brain_masks.py,
which redoes the masks whose tweak changed.

Per-slice options (missing -> the IMS_ setting):
    threshold        cut in raw Hoechst counts; replaces Otsu (the preview prints
                     the Otsu cut in the same units: start a bit below it to
                     include dim tissue)
    threshold_scale  x the Otsu cut (on log intensity)
    smooth_um        smoothing before the cut
    close_um         closes gaps narrower than ~this before filling holes
    fill_gap_um      bridges outline breaks up to ~2x this wide
    min_piece_frac   drop pieces smaller than this x the largest one
    grow_um          final grow (> 0) or shrink (< 0) of the whole mask
    channel          channel index, if Hoechst is not found by name

Output: <out>/brain_mask_tweaks/<mouse>_pos<P>_tweak.png
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

from gsc_invasion import cli, ims
from gsc_invasion import config as C
from gsc_invasion.errors import PipelineError
from gsc_invasion.slices import load_slice, resolve_position


def resolve(mouse, key):
    """(mouse, position or well) -> (position, well, .ims path)."""
    mouse = str(mouse)
    if isinstance(key, str) and not key.isdigit():
        well = key.upper()
        pos = resolve_position(mouse, well)
    else:
        pos = int(key)
        wells = [w for w, p in C.MOUSE_ORDER.get(mouse, {}).items() if p == pos]
        if not wells:
            raise PipelineError(f"{mouse}: no well for position {pos} in MOUSE_ORDER")
        well = wells[0].upper()
    hits = [f for f in sorted(glob.glob(os.path.join(C.IMS_EXPORT_DIR, mouse, "*.ims")))
            if ims.well_from_name(f)[0] == well]
    if not hits:
        raise PipelineError(f"{mouse}: no .ims for well {well} in "
                            f"{os.path.join(C.IMS_EXPORT_DIR, mouse)}")
    return pos, well, hits[0]


def preview_figure(mouse, pos, well, opts, proj, lg, x0, y0, px, py, old, new, thr, otsu, xy):
    ny, nx = proj.shape
    ext = [x0, x0 + nx * px, y0, y0 + ny * py]
    show = np.log1p(proj)                 # log scale: dim tissue stays visible
    lo, hi = (np.percentile(show[proj > 0], (1, 99.5)) if (proj > 0).any() else (0, 1))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6),
                           gridspec_kw={"width_ratios": [1, 0.7, 1]})
    ax[0].imshow(show, origin="lower", extent=ext, cmap="gray", vmin=lo, vmax=hi)
    ax[0].set_title("Hoechst projection (log)", fontsize=9)

    v = np.expm1(lg[proj > 0])
    ax[1].hist(v, bins=np.geomspace(max(v.min(), 1), v.max(), 200), color="0.4")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].axvline(otsu, color="gold", ls="--", label=f"Otsu {otsu:.0f}")
    ax[1].axvline(thr, color="c", label=f"used {thr:.0f}")
    ax[1].legend(fontsize=8); ax[1].set_xlabel("smoothed Hoechst (counts)", fontsize=8)
    ax[1].set_title("intensity histogram", fontsize=9)

    ax[2].imshow(show, origin="lower", extent=ext, cmap="gray", vmin=lo, vmax=hi)
    gx, gy = np.linspace(ext[0], ext[1], nx), np.linspace(ext[2], ext[3], ny)
    if old is not None and old.shape == new.shape:
        ax[2].contour(gx, gy, old.astype(float), levels=[0.5], colors="gold",
                      linewidths=0.8, linestyles="--")
    ax[2].contour(gx, gy, new.astype(float), levels=[0.5], colors="c", linewidths=1.0)
    if xy is not None and len(xy):
        ax[2].scatter(xy[:, 0], xy[:, 1], s=1, color="crimson")
    ax[2].set_title("saved (yellow dashed) vs tweak (cyan)", fontsize=9)
    for a in (ax[0], ax[2]):
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{mouse} pos {pos} ({well})  {opts}", fontsize=10)
    fig.tight_layout()
    return fig


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("brain_mask_tweaks")
    if not C.MASK_TWEAKS:
        print("[info] config.MASK_TWEAKS is empty")
    for (mouse, key), opts in C.MASK_TWEAKS.items():
        mouse = str(mouse)
        pos, well, ims_file = resolve(mouse, key)
        proj, x0, y0, px, py, _, _ = ims.projection(ims_file, channel=opts.get("channel"))
        new, thr, otsu, lg = ims.brain_mask(proj, px, opts, return_info=True)
        saved = os.path.join(C.BRAIN_MASK_DIR, f"{mouse}_pos{pos}_{well}.npz")
        old = ims.load_mask(saved)[0] if os.path.exists(saved) else None

        xy = None
        try:
            xy = load_slice(mouse, pos)["coords"][["x", "y"]].to_numpy(float)
        except PipelineError as e:
            print(f"[warn] {mouse} pos {pos}: no statistics ({str(e).splitlines()[0]})")
        inside = lambda m: (ims.inside_fraction(m, x0, y0, px, py, xy)
                            if m is not None and xy is not None and len(xy) else np.nan)
        area = lambda m: m.sum() * px * py / 1e6 if m is not None else np.nan
        print(f"[tweak] {mouse} pos {pos} ({well}) {opts}\n"
              f"        Otsu cut {otsu:.0f}, used cut {thr:.0f} (raw counts)\n"
              f"        area {area(old):.2f} -> {area(new):.2f} mm², "
              f"GSC inside {inside(old):.1%} -> {inside(new):.1%}")
        fig = preview_figure(mouse, pos, well, opts, proj, lg, x0, y0, px, py,
                             old, new, thr, otsu, xy)
        fp = os.path.join(out_dir, f"{mouse}_pos{pos}_tweak.png")
        fig.savefig(fp, dpi=110)
        plt.close(fig)
        print(f"[saved] {fp}")


if __name__ == "__main__":
    main()
