"""Is FN1 relatively higher at the brain edge (meninges), and where?

Uses the same FN1 pixels as the other FN1 analyses. Every slice is put in a common
orientation with the orientation CSV (angle + mirror; dorsal up) and turned so that
the tumour hemisphere is on the right.

Per brain pixel:
    edge distance   distance to the brain outline (µm) = distance to the meninges
    compartment     dorsal / upper lateral / lower lateral / ventral edge = within
                    EDGE_UM of the outline, split by the direction from the brain
                    centre (dorsal = within SECTOR_DEG of straight up, ventral = of
                    straight down, the rest lateral: above / below the centre;
                    directions are taken on the brain scaled to a circle);
                    midline = deeper than EDGE_UM and within MIDLINE_UM of the
                    midline (middle of the left-right extent); interior = the rest.

FN1 only occurs where there is tumour, so FN1 is normalised to the GSC region of
the same compartment / band:
    fn1_density     summed FN1 intensity / GSC region area (no FN1 = 0)
    fn1_cover       FN1 area / GSC region area
    fn1_pixel_mean  mean intensity of the FN1 pixels only ("is FN1 brighter there")
    log2_enrich     log2(fn1_density of the compartment / of the whole slice): > 0 =
                    more FN1 than the tumour present there predicts. A pseudo-count
                    (LOG_PSEUDO x the average) keeps compartments with tumour but no
                    FN1 in, at a floor of -3.5, instead of dropping them.
With FN1_NEAR_GSC = False all FN1 in the brain is used and normalised to brain area
instead (that also picks up meningeal FN1 away from the tumour).

Per mouse the slices (positions in EXCLUDE_POSITIONS left out) are pooled (areas and
intensities summed, then the ratios); mice are the unit:
    edge vs interior   log2(edge density / deep density) per mouse, one-sample t-test
                       and Wilcoxon against 0 (all mice and per group), WT vs KO Welch
    per compartment    log2_enrich, the same tests

Check FN1_edge_QC.png first: it shows the orientation and the compartments of every
slice. Note that the dorsal edge also contains the injection site, so the two cannot
be separated here.

Output: <out>/fn1/edge/
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from scipy import ndimage, stats

from gsc_invasion import cli, fn1
from gsc_invasion import config as C
from gsc_invasion.grid import rotate_xy
from gsc_invasion.plotting import save_fig, style_axes
from gsc_invasion.slices import (collect_slices, depth_um, load_slice, orientation_table)

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
EXCLUDE_POSITIONS = (1, 4, 5)   # left out of the per-mouse pooling (still in the csv)
MICE = None                     # None -> all mice in config.CONDITIONS
EDGE_UM = 250.0                 # "edge / meninges" = within this distance of the outline
MIDLINE_UM = 500.0              # midline strip: |x - midline| <= this (below the edge)
SECTOR_DEG = 45.0               # dorsal / ventral edge = within this angle of up / down
BANDS_UM = (0, 100, 250, 500, 750, 1000, 1500, 2000, 3000)   # edge-distance bands
FN1_NEAR_GSC = True             # True: FN1 near GSC, per GSC region area
                                # False: all FN1 in the brain, per brain area
MIN_AREA_MM2 = 0.02             # per mouse: a compartment/band with less area -> NaN
LOG_PSEUDO = 0.1                # log2 ratios: + this x the mouse's average FN1 density
                                # on top and bottom, so "no FN1" gives a finite floor
                                # (log2(0.1 / 1.1) = -3.5) instead of -infinity
MAP_BINS = 40                   # map grid (bins across the brain width)
MAP_MIN_SLICES = 3              # a map bin is shown when this many slices have region there
QC_FIGURE = True
FONTSIZE = 7
# ----------------------------------------------------------------------------

COMPARTMENTS = ("dorsal edge", "upper lateral edge", "lower lateral edge",
                "ventral edge", "midline", "interior")
EDGE_SET = COMPARTMENTS[:4]
COMP_COLORS = ["#d9c27a", "#9cc3a5", "#5f9e8f", "#8fb1d6", "#c9a3c9", "#e6e6e6"]


def slice_compartments(mouse, position, orient, depth):
    """One slice -> dict(rows = per compartment / band sums, map = oriented sums, qc)."""
    sl = load_slice(mouse, position)
    if sl["n"] == 0:
        return None
    if (sl["mouse"], int(position)) not in orient:
        print(f"[warn] {mouse} pos {position}: not in the orientation CSV -> skipped")
        return None
    angle, mirror = orient[(sl["mouse"], int(position))]
    d = fn1.pixels(sl, fn1.load_filtered(sl), position, depth,
                   **({} if FN1_NEAR_GSC else {"near_gsc_um": None}))
    if d is None:
        return None
    bmask, pos, near, proj = d["bmask"], d["pos"], d["near"], d["proj"]
    px, py = d["px"], d["py"]

    # distance to the outline (padded: a mask touching the image border is an edge too)
    dist = ndimage.distance_transform_edt(np.pad(bmask, 1), sampling=(py, px))[1:-1, 1:-1]

    # oriented coordinates of every brain pixel: dorsal up, tumour hemisphere right
    rows, cols = np.nonzero(bmask)
    xy = fn1.pixel_xy(d, rows, cols)
    ctr = xy.mean(axis=0)
    o = rotate_xy(xy, angle, ctr, mirror=mirror) - ctr
    lo, hi = np.percentile(o, [1, 99], axis=0)
    mid = 0.5 * (lo + hi)                      # middle of the left-right / up-down extent
    half = np.maximum(0.5 * (hi - lo), 1.0)
    o = o - mid
    g = sl["coords"][["x", "y"]].to_numpy(float)
    vol = pd.to_numeric(sl["coords"]["volume"], errors="coerce").fillna(0).to_numpy(float)
    go = rotate_xy(g, angle, ctr, mirror=mirror) - ctr - mid
    flip = np.average(go[:, 0], weights=np.maximum(vol, 1e-9)) < 0
    if flip:                                   # put the tumour on the right
        o[:, 0] *= -1
    u, v = o[:, 0] / half[0], o[:, 1] / half[1]

    de = dist[rows, cols]
    theta = np.degrees(np.arctan2(v, u))       # 90 = up (dorsal)
    comp = np.full(rows.size, 5)               # interior
    comp[np.abs(o[:, 0]) <= MIDLINE_UM] = 4
    edge = de <= EDGE_UM
    comp[edge] = np.where(v[edge] >= 0, 1, 2)  # upper / lower lateral
    comp[edge & (np.abs(theta - 90) <= SECTOR_DEG)] = 0
    comp[edge & (np.abs(theta + 90) <= SECTOR_DEG)] = 3
    band = np.digitize(de, BANDS_UM[1:])       # 0 .. len(bands) - 1

    is_fn = pos[rows, cols].astype(float)
    inten = np.where(is_fn > 0, proj[rows, cols].astype(float), 0.0)
    reg = (near[rows, cols] if FN1_NEAR_GSC else np.ones(rows.size, bool)).astype(float)
    a = px * py / 1e6                          # mm2 per pixel

    # GSC volume per compartment (nearest brain pixel of each GSC centroid)
    r = np.floor((g[:, 1] - d["y0"]) / py).astype(int)
    if C.MASK_FLIP_Y:
        r = proj.shape[0] - 1 - r
    c = np.floor((g[:, 0] - d["x0"]) / px).astype(int)
    lut = np.full(bmask.shape, -1)
    lut[rows, cols] = np.arange(rows.size)
    ok = (r >= 0) & (r < bmask.shape[0]) & (c >= 0) & (c < bmask.shape[1])
    idx = np.full(len(g), -1)
    idx[ok] = lut[r[ok], c[ok]]
    gin = idx >= 0

    base = dict(mouse=sl["mouse"], condition=sl["condition"], position=int(position),
                well=sl["well"], angle=angle, mirror=mirror, flipped=bool(flip))
    out = []

    def add(kind, labels, code):
        n = len(labels)
        sums = dict(
            brain_mm2=np.bincount(code, minlength=n) * a,
            region_mm2=np.bincount(code, weights=reg, minlength=n) * a,
            fn1_mm2=np.bincount(code, weights=is_fn, minlength=n) * a,
            fn1_int=np.bincount(code, weights=inten, minlength=n) * a,
            gsc_vol=np.bincount(code[idx[gin]], weights=vol[gin], minlength=n))
        for k, lab in enumerate(labels):
            out.append({**base, "kind": kind, "label": lab, "order": k,
                        **{key: float(val[k]) for key, val in sums.items()}})

    add("compartment", COMPARTMENTS, comp)
    bl = [f"{BANDS_UM[k]:g}-{BANDS_UM[k + 1]:g}" for k in range(len(BANDS_UM) - 1)]
    add("band", bl + [f">{BANDS_UM[-1]:g}"], band)

    # oriented map sums (u, v in brain half-widths)
    e = np.linspace(-1.1, 1.1, MAP_BINS + 1)
    h = lambda w: np.histogram2d(v, u, bins=[e, e], weights=w)[0]
    mp = dict(region=h(reg * a), fn1=h(inten * a), brain=h(np.full(rows.size, a)))
    k = max(rows.size // 60000, 1)             # QC: thinned pixels
    qc = dict(u=u[::k], v=v[::k], comp=comp[::k], fu=u[is_fn > 0], fv=v[is_fn > 0],
              title=f"{sl['mouse']} {sl['condition']} p{position}")
    return dict(rows=out, map=mp, qc=qc, condition=sl["condition"], position=int(position))


def add_metrics(df, by=("mouse", "kind")):
    """Add the metrics; the slice/mouse totals (for the enrichment) are summed over `by`."""
    den = df["region_mm2"] if FN1_NEAR_GSC else df["brain_mm2"]
    ok = den >= MIN_AREA_MM2
    df["fn1_density"] = np.where(ok, df["fn1_int"] / den, np.nan)
    df["fn1_cover"] = np.where(ok, df["fn1_mm2"] / den, np.nan)
    df["fn1_pixel_mean"] = np.where(df["fn1_mm2"] > 0, df["fn1_int"] / df["fn1_mm2"], np.nan)
    grp = [df[k] for k in by]
    tot = df["fn1_int"].groupby(grp).transform("sum")
    totden = den.groupby(grp).transform("sum")
    df["overall_density"] = tot / totden
    pc = LOG_PSEUDO * df["overall_density"]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["log2_enrich"] = np.log2((df["fn1_density"] + pc) / (df["overall_density"] + pc))
    df.loc[~np.isfinite(df["log2_enrich"]), "log2_enrich"] = np.nan
    df["fn1_share"] = df["fn1_int"] / tot
    df["region_share"] = den / totden
    return df


def tests(vals, label):
    """vals: DataFrame condition, value (one per mouse) -> rows of test results."""
    rows = []
    for name, x in [("all", vals)] + [(gr, vals[vals["condition"] == gr]) for gr in C.GROUPS]:
        x = x["value"].dropna().to_numpy()
        r = dict(test=label, mice=name, n=len(x), mean=x.mean() if len(x) else np.nan,
                 sem=x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan,
                 one_sample_t_p=np.nan, wilcoxon_p=np.nan)
        if len(x) >= 3:
            r["one_sample_t_p"] = float(stats.ttest_1samp(x, 0).pvalue)
            r["wilcoxon_p"] = float(stats.wilcoxon(x).pvalue)
        rows.append(r)
    a = vals.loc[vals["condition"] == C.GROUPS[0], "value"].dropna()
    b = vals.loc[vals["condition"] == C.GROUPS[1], "value"].dropna()
    welch = (float(stats.ttest_ind(a, b, equal_var=False).pvalue)
             if min(len(a), len(b)) >= 2 else np.nan)
    for r in rows:
        r["WT_vs_KO_welch_p"] = welch
    return rows


def profile_figure(pm):
    """FN1 vs distance from the brain edge: mice (thin) + group mean +/- SEM."""
    bands = pm[pm["kind"] == "band"]
    labels = bands.sort_values("order")["label"].unique()
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3))
    ylabs = ("FN1 per GSC region area\n(intensity, no FN1 = 0)" if FN1_NEAR_GSC
             else "FN1 per brain area", "FN1 intensity of FN1 pixels")
    for ax, col, ylab in zip(axes, ("fn1_density", "fn1_pixel_mean"), ylabs):
        for gi, gr in enumerate(C.GROUPS):
            color = C.CONDITION_COLORS.get(gr, "0.5")
            wide = (bands[bands["condition"] == gr]
                    .pivot(index="mouse", columns="order", values=col))
            xs = np.arange(wide.shape[1]) + (gi - 0.5) * 0.12
            for _, row in wide.iterrows():
                ax.plot(xs, row.to_numpy(), color=color, lw=0.6, alpha=0.35)
            m, s = wide.mean(), wide.std(ddof=1) / np.sqrt(wide.notna().sum())
            ax.errorbar(xs, m.to_numpy(), yerr=s.to_numpy(), color=color, lw=1.6,
                        marker="o", ms=3, capsize=2, label=f"{gr} (n = {len(wide)})")
        ax.axvspan(-0.5, np.searchsorted(BANDS_UM[1:], EDGE_UM, side="right") - 0.5,
                   color="0.92", zorder=0, lw=0)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=FONTSIZE - 1)
        ax.set_xlabel("distance from brain edge (µm)", fontsize=FONTSIZE)
        ax.set_ylabel(ylab, fontsize=FONTSIZE)
        ax.set_ylim(bottom=0)
        style_axes(ax, FONTSIZE)
    axes[0].legend(fontsize=FONTSIZE - 1, frameon=False)
    axes[0].set_title("grey = edge band", fontsize=FONTSIZE - 1, loc="left", color="0.4")
    fig.tight_layout()
    return fig


def compartment_figure(pm):
    """log2 FN1 enrichment per compartment, WT vs KO."""
    comp = pm[pm["kind"] == "compartment"]
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    rng = np.random.default_rng(0)
    for gi, gr in enumerate(C.GROUPS):
        color = C.CONDITION_COLORS.get(gr, "0.5")
        for k, lab in enumerate(COMPARTMENTS):
            x = comp.loc[(comp["condition"] == gr) & (comp["label"] == lab),
                         "log2_enrich"].dropna()
            xc = k + (gi - 0.5) * 0.36
            if not len(x):
                continue
            ax.bar(xc, x.mean(), width=0.32, color=color, alpha=0.35, edgecolor=color,
                   lw=0.8)
            if len(x) > 1:
                ax.errorbar(xc, x.mean(), yerr=x.std(ddof=1) / np.sqrt(len(x)),
                            color="0.15", capsize=2, lw=0.8)
            ax.scatter(xc + rng.uniform(-0.08, 0.08, len(x)), x, s=12, color=color,
                       edgecolor="white", lw=0.5, zorder=3, label=gr if k == 0 else None)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(range(len(COMPARTMENTS)))
    ax.set_xticklabels(COMPARTMENTS, rotation=30, ha="right", fontsize=FONTSIZE)
    ax.set_ylabel("FN1 enrichment, log2\n(vs the tumour present there)", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 1, frameon=False)
    style_axes(ax, FONTSIZE)
    fig.tight_layout()
    return fig


def map_figure(maps):
    """Average oriented maps per group: GSC region, FN1 density, FN1 enrichment."""
    fn_cmap = LinearSegmentedColormap.from_list("fn1", ["#ffffff"] + C.FN_MAGENTA)
    div = plt.get_cmap("PuOr_r")
    fig, axes = plt.subplots(len(C.GROUPS), 3, figsize=(6.6, 2.2 * len(C.GROUPS)),
                             squeeze=False)
    ext = [-1.1, 1.1, -1.1, 1.1]
    dens_all = {}
    for gr in C.GROUPS:
        mm = maps.get(gr)
        if not mm:
            continue
        reg = np.sum([m["region"] for m in mm], axis=0)
        fn1_sum = np.sum([m["fn1"] for m in mm], axis=0)
        nsl = np.sum([m["region"] > 0 for m in mm], axis=0)
        dens = np.where(nsl >= MAP_MIN_SLICES, fn1_sum / np.maximum(reg, 1e-12), np.nan)
        freq = np.mean([m["region"] / np.maximum(m["brain"], 1e-12) for m in mm], axis=0)
        inside = np.mean([m["brain"] > 0 for m in mm], axis=0) >= 0.5
        freq[~inside] = np.nan
        dens_all[gr] = (freq, dens, fn1_sum.sum() / max(reg.sum(), 1e-12), len(mm))
    vmax = (np.nanpercentile(np.concatenate([d[1][np.isfinite(d[1])]
                                             for d in dens_all.values()]), 98)
            if dens_all else 1)
    for gi, gr in enumerate(C.GROUPS):
        if gr not in dens_all:
            continue
        freq, dens, overall, n = dens_all[gr]
        with np.errstate(divide="ignore", invalid="ignore"):
            enr = np.log2((dens + LOG_PSEUDO * overall) / ((1 + LOG_PSEUDO) * overall))
        enr[~np.isfinite(enr)] = np.nan
        panels = [(freq, plt.get_cmap("Greys"), dict(vmin=0, vmax=1),
                   "GSC region (fraction of slices)"),
                  (dens, fn_cmap, dict(vmin=0, vmax=vmax), "FN1 per GSC region area"),
                  (np.clip(enr, -3, 3), div, dict(norm=TwoSlopeNorm(0, -3, 3)),
                   "FN1 enrichment, log2")]
        for ax, (img, cm, kw, title) in zip(axes[gi], panels):
            im = ax.imshow(img, origin="lower", extent=ext, cmap=cm,
                           interpolation="nearest", **kw)
            ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.5, ls=":", color="0.5"))
            ax.axvline(0, lw=0.5, ls=":", color="0.5")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(C.CONDITION_COLORS.get(gr, "0.5"))
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=FONTSIZE - 1)
            if gi == 0:
                ax.set_title(title, fontsize=FONTSIZE)
        axes[gi, 0].set_ylabel(f"{gr} ({n} slices)\ndorsal ↑   tumour side →",
                               fontsize=FONTSIZE)
    fig.tight_layout()
    return fig


def qc_figure(qcs):
    """Every slice: compartments + FN1 pixels. Check the orientation here first."""
    ncols = 6
    nrows = int(np.ceil(len(qcs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, 1.5 * nrows),
                             squeeze=False)
    cmap = ListedColormap(COMP_COLORS)
    for ax in axes.flat:
        ax.axis("off")
    for ax, q in zip(axes.flat, qcs):
        ax.scatter(q["u"], q["v"], c=q["comp"], cmap=cmap, vmin=-0.5,
                   vmax=len(COMP_COLORS) - 0.5, s=0.3, lw=0, rasterized=True)
        ax.scatter(q["fu"], q["fv"], color="#a0008c", s=0.3, lw=0, rasterized=True)
        ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal")
        ax.set_title(q["title"], fontsize=6)
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=lab)
               for c, lab in zip(COMP_COLORS + ["#a0008c"], COMPARTMENTS + ("FN1",))]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=7, frameon=False)
    fig.suptitle("Compartments per slice (dorsal up, tumour side right) — "
                 "check orientation", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    return fig


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("fn1", "edge")
    depth = depth_um()
    orient = orientation_table()
    res = collect_slices(lambda m, q: slice_compartments(m, q, orient, depth), MICE)
    if not res:
        raise SystemExit("[error] no slices")

    per_slice = pd.DataFrame([r for x in res for r in x["rows"]])
    per_slice["in_comparison"] = ~per_slice["position"].isin(EXCLUDE_POSITIONS)
    flipped = per_slice.drop_duplicates(["mouse", "position"]).query("flipped")
    if len(flipped):
        print("[info] tumour was on the left after the orientation CSV -> mirrored for: "
              + ", ".join(f"{m} p{q}" for m, q in zip(flipped["mouse"], flipped["position"])))
    add_metrics(per_slice, by=("mouse", "position", "kind"))
    per_slice.to_csv(os.path.join(out_dir, "FN1_edge_per_slice.csv"), index=False)

    keys = ["condition", "mouse", "kind", "label", "order"]
    sums = ["brain_mm2", "region_mm2", "fn1_mm2", "fn1_int", "gsc_vol"]
    use = per_slice[per_slice["in_comparison"]]
    pm = use.groupby(keys)[sums].sum().join(use.groupby(keys).size().rename("n_slices"))
    pm = add_metrics(pm.reset_index()).sort_values(["kind", "condition", "mouse", "order"])
    pm.to_csv(os.path.join(out_dir, "FN1_edge_per_mouse.csv"), index=False)

    # edge vs deep, per mouse (pooled)
    comp = pm[pm["kind"] == "compartment"].copy()
    comp["zone"] = np.where(comp["label"].isin(EDGE_SET), "edge", "deep")
    z = comp.groupby(["condition", "mouse", "zone"])[sums].sum().reset_index()
    z = add_metrics(z.assign(kind="zone"))
    area_col = "region_mm2" if FN1_NEAR_GSC else "brain_mm2"
    z["fn1_cover_avg"] = (z.groupby("mouse")["fn1_mm2"].transform("sum")
                          / z.groupby("mouse")[area_col].transform("sum"))
    w = z.pivot(index=["condition", "mouse"], columns="zone",
                values=["fn1_density", "fn1_pixel_mean", "fn1_cover"])
    avg = z.groupby(["condition", "mouse"])[["overall_density", "fn1_cover_avg"]].first()
    pseudo = {"fn1_density": LOG_PSEUDO * avg["overall_density"],
              "fn1_cover": LOG_PSEUDO * avg["fn1_cover_avg"], "fn1_pixel_mean": 0.0}
    st_rows = []
    for col in ("fn1_density", "fn1_cover", "fn1_pixel_mean"):
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.log2((w[(col, "edge")] + pseudo[col]) / (w[(col, "deep")] + pseudo[col]))
        vals = val.replace([np.inf, -np.inf], np.nan).rename("value").reset_index()
        st_rows += tests(vals, f"log2 edge/deep {col}")
    for lab in COMPARTMENTS:
        vals = (comp[comp["label"] == lab][["condition", "log2_enrich"]]
                .rename(columns={"log2_enrich": "value"}))
        st_rows += tests(vals, f"log2 enrichment {lab}")
    st = pd.DataFrame(st_rows)
    st.to_csv(os.path.join(out_dir, "FN1_edge_stats.csv"), index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:.3g}".format):
        print(f"\n  Edge = within {EDGE_UM:g} µm of the outline; positions "
              f"{EXCLUDE_POSITIONS} left out; FN1 "
              + ("near GSC, per GSC region area" if FN1_NEAR_GSC
                 else "all, per brain area"))
        print("\n  Per mouse, edge vs deep:")
        print(w.round(4).to_string())
        print("\n  Share of the FN1 signal vs share of the GSC region, per compartment "
              "(mean of mice):")
        print(comp.groupby(["condition", "label"], sort=False)[
            ["fn1_share", "region_share", "fn1_density", "fn1_pixel_mean", "log2_enrich"]]
            .mean().to_string())
        print("\n  Tests (mice = unit; one-sample = is the log2 ratio different from 0):")
        print(st.to_string(index=False))

    save_fig(profile_figure(pm), os.path.join(out_dir, "FN1_edge_profile"))
    save_fig(compartment_figure(pm), os.path.join(out_dir, "FN1_edge_compartments"))
    maps = {}
    for x in res:
        if x["position"] not in EXCLUDE_POSITIONS:
            maps.setdefault(x["condition"], []).append(x["map"])
    save_fig(map_figure(maps), os.path.join(out_dir, "FN1_edge_maps"))
    if QC_FIGURE:
        save_fig(qc_figure([x["qc"] for x in res]), os.path.join(out_dir, "FN1_edge_QC"),
                 formats=("png",))


if __name__ == "__main__":
    main()
