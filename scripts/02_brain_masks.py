"""Brain mask for every slice from the Hoechst channel of its .ims file.

* every <IMS_EXPORT_DIR>/<mouse>/*.ims, directly in the mouse folder only
  (sub-folders can hold duplicate exports); <mouse> = a sub-folder named by a number
* well from the file name: the first A1..H12 token between separators, e.g.
      2026-06-16_plate1_D1_17.11.04_FusionStitcher_F08.ims  -> D1
* position from config.MOUSE_ORDER
* mask (ims.brain_mask, with config.MASK_TWEAKS for that slice) ->
  <BRAIN_MASK_DIR>/<mouse>_pos<P>_<well>.npz (mask, x0, y0, px, py, source file,
  settings, tweak)
* brain_masks_index.csv: one row per slice, with checks: fraction of GSC centroids
  inside the mask (should be ~1), mask area next to the CSV "Brain" area
* QC figures: <BRAIN_MASK_DIR>/_qc/<mouse>.png (Hoechst + outline + GSC centroids)

Masks already on disk with the same settings, source file and tweak are reused.
"""

import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gsc_invasion import cli, ims
from gsc_invasion import config as C
from gsc_invasion.errors import PipelineError
from gsc_invasion.slices import load_slice, resolve_position

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
OVERWRITE = False            # True: redo every mask
CHECK_GSC = True             # read each slice's statistics CSV for the GSC check
QC_FIGURES = True
# ----------------------------------------------------------------------------


def scan_ims():
    """-> list of dict(mouse, well, ims) for all top-level .ims files per mouse."""
    rows = []
    mice = sorted(d for d in os.listdir(C.IMS_EXPORT_DIR)
                  if d.isdigit() and os.path.isdir(os.path.join(C.IMS_EXPORT_DIR, d)))
    print(f"[scan] {len(mice)} mouse folders in {C.IMS_EXPORT_DIR}")
    for mouse in mice:
        files = sorted(glob.glob(os.path.join(C.IMS_EXPORT_DIR, mouse, "*.ims")))
        by_well = {}
        for f in files:
            well, hits = ims.well_from_name(f)
            if well is None:
                print(f"[warn] {mouse}: no well in '{os.path.basename(f)}', skipped")
                continue
            if len(set(hits)) > 1:
                print(f"[warn] {mouse}: several well-like tokens {hits} in "
                      f"'{os.path.basename(f)}', using {well}")
            by_well.setdefault(well, []).append(f)
        for well, fl in sorted(by_well.items()):
            if len(fl) > 1:
                print(f"[warn] {mouse} {well}: {len(fl)} .ims files, using "
                      f"'{os.path.basename(fl[0])}'")
            rows.append({"mouse": mouse, "well": well, "ims": fl[0]})
        print(f"[scan] {mouse}: {len(files)} .ims, wells {', '.join(sorted(by_well))}")
    return rows


def tweak_for(mouse, pos, well):
    """config.MASK_TWEAKS entry of this slice (keyed by position or well) or {}."""
    for (m, key), opts in C.MASK_TWEAKS.items():
        if str(m) == mouse and (str(key) == str(pos) or str(key).upper() == well):
            return opts
    return {}


def load_saved(path, settings, ims_file, tweak):
    """The saved mask if it can be reused, else None."""
    if OVERWRITE or not os.path.exists(path):
        return None
    try:
        z = np.load(path, allow_pickle=False)
        if json.loads(str(z["settings"])) != settings:
            print(f"[info] settings changed -> redoing {os.path.basename(path)}")
            return None
        if os.path.normcase(str(z["ims_file"])) != os.path.normcase(ims_file):
            print(f"[info] other .ims file than before -> redoing {os.path.basename(path)}")
            return None
        saved_tweak = str(z["tweak"]) if "tweak" in z.files else ""
        if saved_tweak != tweak:
            print(f"[info] tweak changed -> redoing {os.path.basename(path)}")
            return None
        return z
    except Exception as e:
        print(f"[warn] unreadable {path} ({e}) -> redoing")
        return None


def qc_figure(mouse, items, qc_dir):
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.0), squeeze=False)
    for ax, (pos, well, mask, (x0, y0, px, py), xy, proj) in zip(axes[0], items):
        ny, nx = mask.shape
        ext = [x0, x0 + nx * px, y0, y0 + ny * py]
        if proj is None:
            ax.imshow(mask, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=3)
        else:
            lo, hi = (np.percentile(proj[proj > 0], (1, 99.5))
                      if (proj > 0).any() else (0, 1))
            ax.imshow(proj, origin="lower", extent=ext, cmap="gray", vmin=lo, vmax=hi)
        ax.contour(np.linspace(ext[0], ext[1], nx), np.linspace(ext[2], ext[3], ny),
                   mask.astype(float), levels=[0.5], colors="gold", linewidths=0.8)
        if xy is not None and len(xy):
            ax.scatter(xy[:, 0], xy[:, 1], s=1, color="crimson")
        ax.set_title(f"pos {pos} ({well})", fontsize=8)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{mouse} ({C.CONDITIONS.get(mouse, '?')})", fontsize=10)
    fig.tight_layout()
    out = os.path.join(qc_dir, f"{mouse}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[saved] {out}")


def main():
    cli.setup(__doc__.splitlines()[0])
    os.makedirs(C.BRAIN_MASK_DIR, exist_ok=True)
    qc_dir = os.path.join(C.BRAIN_MASK_DIR, "_qc")
    if QC_FIGURES:
        os.makedirs(qc_dir, exist_ok=True)
    settings = ims.mask_settings()
    rows, qc, seen = [], {}, {}
    for r in scan_ims():
        mouse, well, ims_file = r["mouse"], r["well"], r["ims"]
        if mouse not in C.MOUSE_ORDER:
            print(f"[warn] {mouse} is not in MOUSE_ORDER: position from the well number")
        elif well.lower() not in {k.strip().lower() for k in C.MOUSE_ORDER[mouse]}:
            print(f"[warn] {mouse}: well {well} is not in MOUSE_ORDER -> position from "
                  f"the well number")
        pos = resolve_position(mouse, well)
        if (mouse, pos) in seen:
            print(f"[warn] {mouse}: wells {seen[(mouse, pos)]} and {well} both get "
                  f"position {pos} -- fix MOUSE_ORDER")
        seen[(mouse, pos)] = well
        out = os.path.join(C.BRAIN_MASK_DIR, f"{mouse}_pos{pos}_{well}.npz")
        opts = tweak_for(mouse, pos, well)
        tweak = json.dumps(opts) if opts else ""
        row = {"mouse": mouse, "condition": C.CONDITIONS.get(mouse, ""), "well": well,
               "position": pos, "ims_file": ims_file, "mask_file": out, "tweak": tweak}

        saved = load_saved(out, settings, ims_file, tweak)
        proj = None
        try:
            if saved is not None:
                mask, x0, y0, px, py = ims.load_mask(out)
                ch, lvl = int(saved["channel"]), int(saved["level"])
                print(f"[reuse] {mouse} pos {pos} ({well}): "
                      f"{mask.sum() * px * py / 1e6:.2f} mm²" + (f", tweak {tweak}" if tweak else ""))
                if QC_FIGURES:
                    proj = ims.projection(ims_file)[0]
            else:
                proj, x0, y0, px, py, ch, lvl = ims.projection(ims_file, channel=opts.get("channel"))
                mask = ims.brain_mask(proj, px, opts)
                extra = {"tweak": tweak} if tweak else {}
                np.savez_compressed(out, mask=mask, x0=x0, y0=y0, px=px, py=py,
                                    channel=ch, level=lvl, ims_file=ims_file,
                                    settings=json.dumps(settings), **extra)
                print(f"[mask] {mouse} pos {pos} ({well}): "
                      f"{mask.sum() * px * py / 1e6:.2f} mm² -> {os.path.basename(out)}")
        except Exception as e:
            print(f"[error] {mouse} {well}: {e}")
            rows.append({**row, "error": str(e)})
            continue
        edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean()
        if edge > 0.2:
            print(f"[warn] {mouse} pos {pos} ({well}): mask touches {edge:.0%} of the "
                  f"image border -- probably background included; add a MASK_TWEAKS entry")
        row.update(x0_um=x0, y0_um=y0, px_um=px, py_um=py, nx=mask.shape[1],
                   ny=mask.shape[0], mask_on_border_frac=edge, channel=ch, level=lvl,
                   mask_area_mm2=mask.sum() * px * py / 1e6)

        xy = None
        if CHECK_GSC:
            try:
                sl = load_slice(mouse, pos)
                xy = sl["coords"][["x", "y"]].to_numpy(float)
                row.update(n_gsc=int(sl["n"]),
                           csv_brain_area_mm2=sl["brain_area"] / 1e6,
                           gsc_inside_frac=(ims.inside_fraction(mask, x0, y0, px, py, xy)
                                            if len(xy) else np.nan),
                           well_in_statistics=sl["well"])
            except PipelineError as e:
                row["note"] = f"no statistics slice: {str(e).splitlines()[0]}"
        rows.append(row)
        if QC_FIGURES:
            qc.setdefault(mouse, []).append((pos, well, mask, (x0, y0, px, py), xy, proj))

    idx = pd.DataFrame(rows).sort_values(["mouse", "position"]).reset_index(drop=True)
    p = os.path.join(C.BRAIN_MASK_DIR, "brain_masks_index.csv")
    idx.to_csv(p, index=False)
    print(f"[saved] {p}  ({len(idx)} slices)")

    if "gsc_inside_frac" in idx:
        low = idx[idx["gsc_inside_frac"] < 0.95]
        if len(low):
            print("[check] slices with < 95% of GSC centroids inside the mask:")
            for _, r in low.iterrows():
                print(f"         {r['mouse']} pos {r['position']} ({r['well']}): "
                      f"{r['gsc_inside_frac']:.1%}")
        else:
            print("[check] every slice: >= 95% of GSC centroids inside its mask")
    for mouse, items in qc.items():
        qc_figure(mouse, sorted(items, key=lambda t: t[0]), qc_dir)


if __name__ == "__main__":
    main()
