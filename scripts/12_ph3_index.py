"""Overall pHH3 per mm³ GSC volume, WT vs KO (mouse = the unit).

Per slice:  index = filtered pHH3 / total GSC volume of the slice (x 1e9 -> per mm³)
Per mouse:  MOUSE_AGG = "pooled": all pHH3 of its slices / all their GSC volume
                        (slices weighted by tumour size)
                      = "mean":   the mean of its slice indices
Slices in EXCLUDE_POSITIONS are left out. WT vs KO on the mouse values: Welch
t-test and Mann-Whitney U. Bar = mean of mice +/- SEM, large dots = mice, small
dots = slices.

Output: <out>/ph3/
"""

import os

import pandas as pd

from gsc_invasion import cli, ph3
from gsc_invasion import config as C
from gsc_invasion.plotting import group_bar_figure, group_stats, print_group_stats, save_fig
from gsc_invasion.slices import collect_slices, load_slice

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
EXCLUDE_POSITIONS = ()
MICE = None                       # None -> all mice in config.CONDITIONS
MOUSE_AGG = "pooled"              # "pooled" or "mean" (see docstring)
YLABEL = "pHH3 per mm³ GSC"
FIGSIZE_IN = (1.4, 2.0)
FONTSIZE = 7
SHOW_SLICES = False
# ----------------------------------------------------------------------------


def slice_index(mouse, pos):
    sl = load_slice(mouse, pos)
    objs, n_raw, n_filt = ph3.filtered(sl)
    gvol = float(pd.to_numeric(sl["coords"]["volume"], errors="coerce").fillna(0).sum())
    if gvol <= 0:
        print(f"[warn] {mouse} pos {pos}: no GSC volume -> skipped")
        return None
    return dict(mouse=mouse, condition=sl["condition"], position=pos, well=sl["well"],
                n_pH3_raw=n_raw, n_pH3_after_filters=n_filt, n_pH3=len(objs),
                gsc_volume_mm3=gvol / 1e9, index=len(objs) / gvol * 1e9)


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("ph3")

    ps = pd.DataFrame(collect_slices(slice_index, MICE, EXCLUDE_POSITIONS))
    if ps.empty:
        raise SystemExit("[error] no slices")
    ps.to_csv(os.path.join(out_dir, "pH3_index_per_slice.csv"), index=False)

    pm = (ps.groupby(["condition", "mouse"])
          .agg(n_slices=("index", "size"), n_pH3=("n_pH3", "sum"),
               gsc_volume_mm3=("gsc_volume_mm3", "sum"), mean_of_slices=("index", "mean"))
          .reset_index())
    pm["pooled"] = pm["n_pH3"] / pm["gsc_volume_mm3"]
    pm["index"] = pm["pooled" if MOUSE_AGG == "pooled" else "mean_of_slices"]
    pm.to_csv(os.path.join(out_dir, "pH3_index_per_mouse.csv"), index=False)

    st = {"mouse_agg": MOUSE_AGG,
          **{k: v for k, v in group_stats(pm, "index").items() if k != "metric"}}
    pd.DataFrame([st]).to_csv(os.path.join(out_dir, "pH3_index_stats.csv"), index=False)

    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(f"\n  pHH3 index per slice (positions {EXCLUDE_POSITIONS} left out)")
        print(ps.to_string(index=False))
        print(f"\n  per mouse ({MOUSE_AGG})")
        print(pm.to_string(index=False))
    print_group_stats(st, label="pHH3 per mm³ GSC: ")

    fig = group_bar_figure(ps, pm, "index", YLABEL, st["welch_t_p"],
                           figsize=FIGSIZE_IN, fontsize=FONTSIZE,
                           show_slices=SHOW_SLICES)
    save_fig(fig, os.path.join(out_dir, "pH3_index_WT_vs_KO"))


if __name__ == "__main__":
    main()
