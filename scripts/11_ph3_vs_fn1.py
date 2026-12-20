"""Are pHH3 events more frequent in FN1-enriched voxels, WT vs KO?

For every slice of every mouse (positions in EXCLUDE_POSITIONS left out) this builds
a voxel table: the GSC voxels on the unrotated grid with their cellularity and GSC
volume, the FN1 per voxel exactly as the FN1 overlay draws it (voxel mean, no FN1 =
0), and the filtered pHH3 count.

FN1-enriched voxel: FN1 above FN1_CUT ("any" = any FN1 in the voxel, a number in
image counts, or "qNN" = that percentile of the FN1-positive voxels, pooled).

The unit compared is a RATE: pHH3 per mm³ GSC volume, so a voxel with more tumour
does not count as "more proliferative". Per MOUSE (slices pooled):
  rate_fn1pos, rate_fn1neg   pHH3 / GSC volume in FN1+ and FN1- voxels
  log2_ratio                 log2(rate_fn1pos / rate_fn1neg)
  log2_adj                   the same, corrected for cellularity: FN1 goes with
                             cellularity and the pHH3 rate depends on cellularity, so
                             FN1+ voxels are compared with FN1- voxels OF THE SAME
                             CELLULARITY. Voxels go in N_STRATA cellularity strata
                             (quantiles, pooled); expected pHH3 in FN1+ = sum over
                             strata of FN1+ GSC volume x the FN1- rate of that
                             stratum (indirect standardisation); log2(observed /
                             expected).
  > 0 = pHH3 is enriched in FN1 voxels. Tested against 0 per group (one-sample t on
  mice) and WT vs KO (Welch + Mann-Whitney on mice).

Also, with statsmodels, a Poisson GEE on voxels clustered by mouse:
  ph3_n ~ fn1_pos * condition + C(cellularity stratum), offset log(GSC volume)
  -> "fn1_pos" = the rate ratio in WT, "fn1_pos:condition[T.KO]" = how much the KO
     rate ratio differs (both printed as rate ratios with 95% CI).

Output: <out>/ph3/
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from gsc_invasion import cli, fn1, ph3
from gsc_invasion import config as C
from gsc_invasion.grid import brain_mask_path, payload, voxel_counts
from gsc_invasion.plotting import save_fig, style_axes
from gsc_invasion.slices import collect_slices, depth_um, load_slice

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
EXCLUDE_POSITIONS = (1,)
MICE = None                  # None -> all mice in config.CONDITIONS
FN1_CUT = "any"              # "any", a number (counts) or e.g. "q50"
N_STRATA = 4                 # cellularity strata for the adjusted ratio / GEE
N_FN1_LEVELS = 3             # FN1+ voxels split in this many intensity levels
FONTSIZE = 7
# ----------------------------------------------------------------------------


def slice_voxels(mouse, position, depth):
    """GSC voxels of one slice with cellularity, GSC volume, FN1 and pHH3."""
    sl = load_slice(mouse, position)
    if brain_mask_path(sl) is None:
        print(f"[warn] {mouse} pos {position}: no brain mask -> skipped")
        return None
    p = payload(sl, depth, 0.0, False, with_brain=False)
    if not p.get("usable"):
        return None
    b = p["bin_um"]
    keys = [tuple(k) for k in p["keys"]]
    f1 = fn1.voxel_means(sl, p, position, depth)
    objs, _, _ = ph3.filtered(sl)
    cnt = voxel_counts(objs[["x", "y"]].to_numpy(float), p)
    return pd.DataFrame({
        "mouse": str(mouse), "condition": sl["condition"], "position": int(position),
        "well": sl["well"], "ix": [k[0] for k in keys], "iy": [k[1] for k in keys],
        "cellularity": p["vox_dens"], "gsc_volume_um3": p["vox_dens"] * b * b * depth,
        "fn1": [f1.get(k, 0.0) for k in keys], "ph3_n": [cnt.get(k, 0) for k in keys]})


def fn1_cut_value(v):
    if FN1_CUT == "any":
        return 0.0
    if isinstance(FN1_CUT, str) and FN1_CUT.lower().startswith("q"):
        pos = v.loc[v["fn1"] > 0, "fn1"]
        return float(np.percentile(pos, float(FN1_CUT[1:]))) if len(pos) else np.inf
    return float(FN1_CUT)


def poisson_gee(v):
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        print("[info] statsmodels not installed -> no GEE")
        return None
    d = v.copy()
    d["fn1_pos"] = d["fn1_pos"].astype(int)
    d["condition"] = pd.Categorical(d["condition"], categories=list(C.GROUPS))
    d["off"] = np.log(d["gsc_volume_um3"] / 1e9)
    # as a string the stratum is categorical to patsy on its own, so no C() wrapper
    # is needed (and C would resolve to this module's `config as C` import)
    d["stratum"] = "s" + d["stratum"].astype(str)
    try:
        res = smf.gee("ph3_n ~ fn1_pos * condition + stratum", groups="mouse", data=d,
                      family=sm.families.Poisson(), offset=d["off"],
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
    except Exception as e:
        print(f"[warn] GEE failed: {e}")
        return None
    ci = res.conf_int()
    print("\n  Poisson GEE (voxels, clustered by mouse), rate ratios:")
    for k in res.params.index:
        if k.startswith("fn1_pos") or k.startswith("condition"):
            print(f"    {k:<28} RR {np.exp(res.params[k]):6.2f}  "
                  f"(95% CI {np.exp(ci.loc[k, 0]):.2f}-{np.exp(ci.loc[k, 1]):.2f}), "
                  f"p = {res.pvalues[k]:.3g}")
    print("    fn1_pos = the FN1+/FN1- rate ratio in WT; fn1_pos:condition[T.KO] = the KO "
          "ratio / the WT ratio\n    (with few mice, the robust SEs are approximate)")
    return res


def main():
    cli.setup(__doc__.splitlines()[0])
    out_dir = C.out_dir("ph3")
    depth = depth_um()

    parts = [d for d in collect_slices(lambda m, q: slice_voxels(m, q, depth),
                                       MICE, EXCLUDE_POSITIONS) if len(d)]
    if not parts:
        raise SystemExit("[error] no voxels")
    v = pd.concat(parts, ignore_index=True)
    print(f"[info] {len(v)} GSC voxels from {v.groupby(['mouse', 'position']).ngroups} "
          f"slices, {int(v['ph3_n'].sum())} filtered pHH3 in them")

    v = v[v["condition"].isin(C.GROUPS) & (v["gsc_volume_um3"] > 0)].copy()
    cut = fn1_cut_value(v)
    v["fn1_pos"] = v["fn1"] > cut
    edges = np.unique(np.quantile(v["cellularity"], np.linspace(0, 1, N_STRATA + 1)))
    v["stratum"] = np.clip(np.searchsorted(edges, v["cellularity"], side="right") - 1,
                           0, len(edges) - 2)
    v.to_csv(os.path.join(out_dir, "pH3_FN1_voxels.csv"), index=False)
    print(f"[info] FN1-enriched voxel = FN1 > {cut:.0f} ({FN1_CUT}); "
          + ", ".join(f"{g}: {v.loc[v['condition'] == g, 'fn1_pos'].mean():.0%} of voxels, "
                      f"{v.loc[(v['condition'] == g) & v['fn1_pos'], 'ph3_n'].sum()} of "
                      f"{v.loc[v['condition'] == g, 'ph3_n'].sum()} pHH3 in them"
                      for g in C.GROUPS))

    rows = []
    for (c, m), d in v.groupby(["condition", "mouse"]):
        pos, neg = d[d["fn1_pos"]], d[~d["fn1_pos"]]
        r_pos = pos["ph3_n"].sum() / pos["gsc_volume_um3"].sum() * 1e9 if len(pos) else np.nan
        r_neg = neg["ph3_n"].sum() / neg["gsc_volume_um3"].sum() * 1e9 if len(neg) else np.nan
        # indirect standardisation over the cellularity strata
        sr = neg.groupby("stratum").apply(
            lambda s: s["ph3_n"].sum() / s["gsc_volume_um3"].sum(), include_groups=False)
        pv = pos.groupby("stratum")["gsc_volume_um3"].sum()
        common = pv.index.intersection(sr.index)
        exp = float((pv.loc[common] * sr.loc[common]).sum())
        obs = float(pos.loc[pos["stratum"].isin(common), "ph3_n"].sum())
        ok = lambda a, b: np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0
        rows.append(dict(
            condition=c, mouse=m, n_voxels=len(d), n_fn1pos=len(pos),
            ph3_fn1pos=int(pos["ph3_n"].sum()), ph3_fn1neg=int(neg["ph3_n"].sum()),
            rate_fn1pos=r_pos, rate_fn1neg=r_neg,
            log2_ratio=np.log2(r_pos / r_neg) if ok(r_pos, r_neg) else np.nan,
            ph3_observed=obs, ph3_expected=exp,
            log2_adj=np.log2(obs / exp) if ok(obs, exp) else np.nan))
    pm = pd.DataFrame(rows)
    pm.to_csv(os.path.join(out_dir, "pH3_FN1_per_mouse.csv"), index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.4g}".format):
        print("\n  per mouse (pHH3 per mm³ GSC; ratio FN1+ / FN1-)")
        print(pm.to_string(index=False))
    print("  (a mouse with 0 pHH3 in FN1+ or FN1- voxels gets no ratio)")

    a, b = C.GROUPS
    st = {}
    for col in ("log2_ratio", "log2_adj"):
        xa = pm.loc[pm["condition"] == a, col].dropna()
        xb = pm.loc[pm["condition"] == b, col].dropna()
        both = len(xa) > 1 and len(xb) > 1
        p0 = {g: (stats.ttest_1samp(x, 0).pvalue if len(x) > 1 else np.nan)
              for g, x in ((a, xa), (b, xb))}
        pw = stats.ttest_ind(xa, xb, equal_var=False).pvalue if both else np.nan
        pu = (stats.mannwhitneyu(xa, xb, alternative="two-sided").pvalue
              if both else np.nan)
        st[col] = (p0, pw, pu)
        print(f"\n  {col}: {a} {xa.mean():+.2f} (x{2 ** xa.mean():.2f}, n = {len(xa)}, "
              f"vs 0 p = {p0[a]:.3g})   {b} {xb.mean():+.2f} (x{2 ** xb.mean():.2f}, "
              f"n = {len(xb)}, vs 0 p = {p0[b]:.3g})\n        {a} vs {b}: Welch p = "
              f"{pw:.3g}, Mann-Whitney p = {pu:.3g}")
    pd.DataFrame([{f"{k}_{n}": val for k, (p0, pw, pu) in st.items()
                   for n, val in [(f"{a}_vs0_p", p0[a]), (f"{b}_vs0_p", p0[b]),
                                  ("welch_p", pw), ("mannwhitney_p", pu)]}]
                 ).to_csv(os.path.join(out_dir, "pH3_FN1_stats.csv"), index=False)
    poisson_gee(v)

    fs = FONTSIZE
    col = {g: C.CONDITION_COLORS.get(g, "0.5") for g in C.GROUPS}

    # paired FN1- / FN1+ per mouse
    fig, axs = plt.subplots(1, 2, figsize=(2.6, 2.0), sharey=True)
    for ax, g in zip(axs, C.GROUPS):
        d = pm[pm["condition"] == g]
        for _, r in d.iterrows():
            ax.plot([0, 1], [r["rate_fn1neg"], r["rate_fn1pos"]], color=col[g], lw=0.8,
                    marker="o", ms=3, alpha=0.8)
        ax.plot([0, 1], [d["rate_fn1neg"].mean(), d["rate_fn1pos"].mean()], color="0.1",
                lw=1.6, zorder=5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["FN1−", "FN1+"], fontsize=fs)
        ax.set_xlim(-0.4, 1.4)
        ax.set_title(g, fontsize=fs, color=col[g])
        style_axes(ax, fs)
    axs[0].set_ylabel("pHH3 per mm³ GSC", fontsize=fs)
    axs[0].set_ylim(bottom=0)
    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, "pH3_FN1_paired"))

    # log2 ratios, crude and cellularity-adjusted
    fig, axs = plt.subplots(1, 2, figsize=(2.8, 2.0), sharey=True)
    rng = np.random.default_rng(0)
    for ax, col_, ttl in zip(axs, ("log2_ratio", "log2_adj"),
                             ("crude", "cellularity-adj.")):
        for i, g in enumerate(C.GROUPS):
            x = pm.loc[pm["condition"] == g, col_].dropna()
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=18, color=col[g],
                       edgecolor="white", lw=0.6, zorder=4)
            if len(x):
                ax.hlines(x.mean(), i - 0.25, i + 0.25, color="0.15", lw=1.2, zorder=5)
        ax.axhline(0, color="0.6", lw=0.6, ls="--")
        ax.set_xticks(range(len(C.GROUPS)))
        ax.set_xticklabels(C.GROUPS, fontsize=fs)
        ax.set_xlim(-0.6, len(C.GROUPS) - 0.4)
        pw = st[col_][1]
        ax.set_title(f"{ttl}\nWelch p = {pw:.2g}" if np.isfinite(pw) else ttl, fontsize=fs)
        style_axes(ax, fs)
    axs[0].set_ylabel("log2 pHH3 rate FN1+ / FN1−", fontsize=fs)
    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, "pH3_FN1_ratio"))

    # rate by FN1 level
    pos = v["fn1"] > cut
    q = (np.quantile(v.loc[pos, "fn1"], np.linspace(0, 1, N_FN1_LEVELS + 1))
         if pos.any() else [0])
    v["level"] = 0
    v.loc[pos, "level"] = 1 + np.clip(
        np.searchsorted(q, v.loc[pos, "fn1"], side="right") - 1, 0, N_FN1_LEVELS - 1)
    labs = ["FN1−"] + [f"{q[i]:.0f}–{q[i + 1]:.0f}" for i in range(N_FN1_LEVELS)]
    lv = (v.groupby(["condition", "mouse", "level"])[["ph3_n", "gsc_volume_um3"]].sum()
          .reset_index())
    lv["rate"] = lv["ph3_n"] / lv["gsc_volume_um3"] * 1e9
    lv.to_csv(os.path.join(out_dir, "pH3_FN1_levels.csv"), index=False)
    fig, ax = plt.subplots(figsize=(2.2, 2.0))
    for k, g in enumerate(C.GROUPS):
        mb = (lv[lv["condition"] == g].pivot(index="mouse", columns="level", values="rate")
              .reindex(columns=range(N_FN1_LEVELS + 1)))
        x = np.arange(N_FN1_LEVELS + 1) + (k - 0.5) * 0.12
        ax.errorbar(x, mb.mean(), yerr=mb.sem(), color=col[g], marker="o", ms=3.5,
                    lw=1.2, capsize=2, label=f"{g} (n = {len(mb)})")
    ax.set_xticks(range(N_FN1_LEVELS + 1))
    ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=fs - 1)
    ax.set_xlabel("voxel FN1 intensity", fontsize=fs)
    ax.set_ylabel("pHH3 per mm³ GSC", fontsize=fs)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=fs - 1, frameon=False)
    style_axes(ax, fs)
    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, "pH3_FN1_levels"))


if __name__ == "__main__":
    main()
