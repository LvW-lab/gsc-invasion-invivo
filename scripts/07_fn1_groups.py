"""FN1 per slice for every mouse, then WT vs KO.

From the same FN1 pixels the overlay draws, per slice:
    fn1_region_mean   summed FN1 intensity / GSC region area (no FN1 = 0)
                      = the FN1 bar of the cellularity hpanel
    fn1_pixel_mean    mean intensity over the FN1 pixels only
    fn1_area_mm2      FN1 area;  region_area_mm2  GSC region area
    fn1_cover         fn1_area / region_area
The GSC region = brain within FN_NEAR_GSC_UM (175 µm if None) of a GSC centroid.
Rotation does not change these numbers, so every slice is used unrotated.

Slices in EXCLUDE_POSITIONS are left out of the comparison (they stay in the CSV);
the rest are averaged per mouse, and the MOUSE means are compared WT vs KO (mouse =
the independent unit): Welch t-test and Mann-Whitney U.

Output: <out>/fn1/groups/
"""

import os

import numpy as np
import pandas as pd

from gsc_invasion import cli, fn1
from gsc_invasion import config as C
from gsc_invasion.grid import brain_mask_path, payload
from gsc_invasion.plotting import group_bar_figure, group_stats, print_group_stats, save_fig
from gsc_invasion.slices import collect_slices, depth_um, load_slice

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
EXCLUDE_POSITIONS = (1,)         # left out of the comparison (still in the csv)
MICE = None                      # None -> all mice in config.CONDITIONS
METRICS = (                      # (column, y label): one figure each
    ("fn1_region_mean", "FN1 intensity (GSC region)"),
    # ("fn1_pixel_mean", "FN1 intensity (FN1 pixels)"),
    # ("fn1_cover", "FN1 cover of GSC region"),
)
FIGSIZE_IN = (1.4, 2.0)
FONTSIZE = 7
SHOW_SLICES = False              # small dots per slice behind the mouse dots
# ----------------------------------------------------------------------------

VALUE_COLS = ["fn1_region_mean", "fn1_pixel_mean", "fn1_area_mm2",
              "region_area_mm2", "fn1_cover"]


def slice_values(mouse, position, depth):
    sl = load_slice(mouse, position)
    row = dict(mouse=str(mouse), condition=sl["condition"], position=int(position),
               well=sl["well"], n_gsc=sl["n"])
    nan = {c: np.nan for c in VALUE_COLS}
    if brain_mask_path(sl) is None:
        print(f"[warn] {mouse} pos {position}: no brain mask -> skipped")
        return {**row, **nan, "note": "no brain mask"}
    if sl["n"] == 0:
        return {**row, **nan, "note": "no GSC"}
    p = payload(sl, depth, 0.0, False, with_brain=False)
    v = fn1.ims_voxels(sl, p, fn1.load_filtered(sl), 0.0, False, position, depth)
    if v is None:                                # mask and GSC, but no FN1 pixels
        return {**row, **nan, "fn1_region_mean": 0.0, "fn1_area_mm2": 0.0,
                "fn1_cover": 0.0, "note": "no FN1 near GSC"}
    return {**row, "fn1_region_mean": v["mean_region"], "fn1_pixel_mean": v["mean_all"],
            "fn1_area_mm2": v["vol_total"] / 1e6,
            "region_area_mm2": v["region_area"] / 1e6,
            "fn1_cover": v["vol_total"] / max(v["region_area"], 1e-9), "note": ""}


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("fn1", "groups")
    depth = depth_um()

    per_slice = pd.DataFrame(collect_slices(
        lambda m, q: slice_values(m, q, depth), MICE))
    per_slice["in_comparison"] = ~per_slice["position"].isin(EXCLUDE_POSITIONS)
    per_slice.to_csv(os.path.join(out_dir, "FN1_per_slice.csv"), index=False)

    use = per_slice[per_slice["in_comparison"]]
    per_mouse = (use.groupby(["condition", "mouse"])[VALUE_COLS].mean()
                 .join(use.groupby(["condition", "mouse"]).size().rename("n_slices"))
                 .reset_index())
    per_mouse.to_csv(os.path.join(out_dir, "FN1_per_mouse.csv"), index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.3f}".format):
        print(f"\n  FN1 per slice (positions {EXCLUDE_POSITIONS} not in the comparison)")
        print(per_slice.drop(columns=["note"]).to_string(index=False))
        print(f"\n  FN1 per mouse (mean of its slices, positions {EXCLUDE_POSITIONS} "
              f"left out)")
        print(per_mouse.to_string(index=False))

    all_st = []
    for col, ylabel in METRICS:
        st = group_stats(per_mouse, col)
        all_st.append(st)
        print_group_stats(st, label=f"{col}: ")
        fig = group_bar_figure(use, per_mouse, col, ylabel, st["welch_t_p"],
                               figsize=FIGSIZE_IN, fontsize=FONTSIZE,
                               show_slices=SHOW_SLICES)
        save_fig(fig, os.path.join(out_dir, f"FN1_WT_vs_KO_{col}"))
    pd.DataFrame(all_st).to_csv(os.path.join(out_dir, "FN1_WT_vs_KO_stats.csv"),
                                index=False)
    print(f"[saved] csv files in {out_dir}")


if __name__ == "__main__":
    main()
