"""Does FN1 go with local cellularity, and does that differ WT vs KO?

Unit of analysis = the VOXEL_UM voxel of the cellularity plots. For every voxel of
every slice (positions in EXCLUDE_POSITIONS left out):
    cellularity   GSC volume / voxel volume (the local cellularity of the plots)
    fn1           mean FN1 image intensity over the voxel, no FN1 = 0 (the same
                  pixels as the overlay; needs FN_IMS_VOXEL_STAT = "mean")
    fn1_pos       the voxel has any FN1
VOXELS = "gsc" keeps only voxels with GSC; "brain" also keeps the brain voxels
without GSC (cellularity 0).

Three readouts:
1. Per slice: Spearman rho(cellularity, FN1) over its voxels. rho is averaged per
   mouse (Fisher z), then tested against 0 per group (one-sample t on mice) and
   WT vs KO (Welch t + Mann-Whitney on mice).
2. Binned curve: voxels in N_BINS cellularity bins (quantiles of all voxels), mean
   FN1 per bin per mouse, then mean +/- SEM of mice per group. Also a mean-FN1 line
   over equal-width cellularity bins.
3. Mixed model (needs statsmodels):
       log1p(FN1) ~ z(cellularity) * condition, random intercept per mouse and per
       slice within mouse
   The "z(cellularity):condition" term tests whether the slope differs WT vs KO.

Voxels within a slice are not independent, so use 1 and 3, not a pooled voxel
correlation, for the conclusion.

Output: <out>/fn1/vs_cellularity/
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from gsc_invasion import cli, fn1
from gsc_invasion import config as C
from gsc_invasion.grid import brain_mask_path, payload
from gsc_invasion.plotting import save_fig, style_axes
from gsc_invasion.slices import collect_slices, depth_um, load_slice

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
EXCLUDE_POSITIONS = (1,)
MICE = None                   # None -> all mice in config.CONDITIONS
VOXELS = "gsc"                # "gsc" or "brain" (see docstring)
N_BINS = 5                    # cellularity bins for the quantile curve
LINE_BINS = 15                # mean-FN1 line: equal-width cellularity bins
LINE_XMAX_Q = 0.99            # line x range: 0 .. this quantile of cellularity
LINE_MIN_VOXELS = 10          # bins with fewer voxels (per group) are not drawn
MIN_VOXELS = 5                # slices with fewer voxels get no rho
FIGSIZE_IN = (2.0, 2.0)
FONTSIZE = 7
# ----------------------------------------------------------------------------


def slice_voxels(mouse, position, depth):
    """-> DataFrame, one row per voxel, or None."""
    sl = load_slice(mouse, position)
    if brain_mask_path(sl) is None:
        print(f"[warn] {mouse} pos {position}: no brain mask -> skipped")
        return None
    p = payload(sl, depth, 0.0, False, with_brain=(VOXELS == "brain"))
    if not p.get("usable"):
        return None
    cell = {tuple(k): d for k, d in zip(p["keys"], p["vox_dens"])}
    if VOXELS == "brain":
        for k in p.get("brain_keys", []):
            cell.setdefault(tuple(k), 0.0)
    f1 = fn1.voxel_means(sl, p, position, depth)       # no FN1 = absent
    keys = list(cell)
    df = pd.DataFrame({"ix": [k[0] for k in keys], "iy": [k[1] for k in keys],
                       "cellularity": [cell[k] for k in keys],
                       "fn1": [f1.get(k, 0.0) for k in keys]})
    df["fn1_pos"] = df["fn1"] > 0
    df.insert(0, "position", int(position))
    df.insert(0, "condition", sl["condition"])
    df.insert(0, "mouse", str(mouse))
    return df


def mixed_model(vox):
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        print("[info] statsmodels not installed -> no mixed model")
        return None
    import warnings
    d = vox[vox["condition"].isin(C.GROUPS)].copy()
    d["y"] = np.log1p(d["fn1"])
    d["zc"] = (d["cellularity"] - d["cellularity"].mean()) / d["cellularity"].std()
    d["condition"] = pd.Categorical(d["condition"], categories=list(C.GROUPS))
    # a string column is categorical to patsy on its own, so no C() wrapper is
    # needed (and C would resolve to this module's `config as C` import)
    d["slice"] = d["mouse"].astype(str) + "_" + d["position"].astype(str)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:   # random intercept per mouse + per slice within mouse
            res = smf.mixedlm("y ~ zc * condition", d, groups=d["mouse"],
                              re_formula="1",
                              vc_formula={"slice": "0 + slice"}).fit(reml=True,
                                                                     method="lbfgs")
        except Exception as e:
            print(f"[warn] mixed model failed: {e}")
            return None
    if any("converge" in str(x.message).lower() or "singular" in str(x.message).lower()
           for x in w):
        print("[warn] mixed model: the fit is at a boundary / did not fully converge "
              "(often: almost no variation between mice) -- read its p-values with care")
    print("\n  Mixed model: log1p(FN1) ~ z(cellularity) * condition "
          "+ (1 | mouse) + (1 | slice in mouse)")
    print(res.summary().tables[1].to_string())
    return res


def main():
    cli.setup(__doc__.splitlines()[0])
    if C.FN_IMS_VOXEL_STAT != "mean":
        print('[warn] FN_IMS_VOXEL_STAT is not "mean": voxel FN1 is then max x area, '
              'not the voxel mean')
    out_dir = C.out_dir("fn1", "vs_cellularity")
    depth = depth_um()

    parts = [d for d in collect_slices(lambda m, q: slice_voxels(m, q, depth),
                                       MICE, EXCLUDE_POSITIONS) if len(d)]
    if not parts:
        raise SystemExit("[error] no voxels")
    vox = pd.concat(parts, ignore_index=True)
    vox.to_csv(os.path.join(out_dir, "FN1_vs_cellularity_voxels.csv"), index=False)

    # 1. Spearman per slice -> per mouse (Fisher z) -> groups
    rows = []
    for (m, c, q), g in vox.groupby(["mouse", "condition", "position"]):
        ok = (len(g) >= MIN_VOXELS and g["fn1"].nunique() > 1
              and g["cellularity"].nunique() > 1)
        rho = stats.spearmanr(g["cellularity"], g["fn1"]).statistic if ok else np.nan
        rows.append(dict(mouse=m, condition=c, position=q, n_voxels=len(g), rho=rho,
                         fn1_pos_frac=g["fn1_pos"].mean(), mean_fn1=g["fn1"].mean(),
                         mean_cellularity=g["cellularity"].mean()))
    per_slice = pd.DataFrame(rows)
    per_slice.to_csv(os.path.join(out_dir, "FN1_vs_cellularity_per_slice.csv"), index=False)
    z = np.arctanh(per_slice["rho"].clip(-0.999, 0.999))
    per_mouse = (per_slice.assign(z=z).groupby(["condition", "mouse"])
                 .agg(rho_z=("z", "mean"), n_slices=("rho", "count"),
                      n_voxels=("n_voxels", "sum")).reset_index())
    per_mouse["rho"] = np.tanh(per_mouse["rho_z"])
    per_mouse.to_csv(os.path.join(out_dir, "FN1_vs_cellularity_per_mouse.csv"), index=False)

    st = {}
    a, b = C.GROUPS
    za = per_mouse.loc[per_mouse["condition"] == a, "rho_z"].dropna()
    zb = per_mouse.loc[per_mouse["condition"] == b, "rho_z"].dropna()
    for g, x in ((a, za), (b, zb)):
        st[f"{g}_n_mice"] = len(x)
        st[f"{g}_rho"] = float(np.tanh(x.mean())) if len(x) else np.nan
        st[f"{g}_rho_vs0_p"] = float(stats.ttest_1samp(x, 0).pvalue) if len(x) > 1 else np.nan
    both = len(za) > 1 and len(zb) > 1
    st["rho_welch_p"] = float(stats.ttest_ind(za, zb, equal_var=False).pvalue) if both else np.nan
    st["rho_mannwhitney_p"] = (float(stats.mannwhitneyu(za, zb, alternative="two-sided").pvalue)
                               if both else np.nan)

    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(f"\n  Spearman rho(cellularity, FN1) per slice, {VOXELS} voxels, "
              f"positions {EXCLUDE_POSITIONS} left out")
        print(per_slice.to_string(index=False))
        print("\n  per mouse (Fisher-z mean of its slices)")
        print(per_mouse.to_string(index=False))
    print(f"\n  rho {a} {st[f'{a}_rho']:.2f} (n = {st[f'{a}_n_mice']} mice, vs 0 p = "
          f"{st[f'{a}_rho_vs0_p']:.3g})   {b} {st[f'{b}_rho']:.2f} "
          f"(n = {st[f'{b}_n_mice']}, vs 0 p = {st[f'{b}_rho_vs0_p']:.3g})\n"
          f"  {a} vs {b}: Welch p = {st['rho_welch_p']:.3g}, "
          f"Mann-Whitney p = {st['rho_mannwhitney_p']:.3g}")

    res = mixed_model(vox)
    if res is not None:
        for k in res.params.index:
            st[f"lmm_{k}_coef"] = float(res.params[k])
            st[f"lmm_{k}_p"] = float(res.pvalues[k])
    pd.DataFrame([st]).to_csv(os.path.join(out_dir, "FN1_vs_cellularity_stats.csv"),
                              index=False)

    fs = FONTSIZE
    col = {g: C.CONDITION_COLORS.get(g, "0.5") for g in C.GROUPS}

    # 2a. quantile-binned curve: mean FN1 per bin, mean +/- SEM of mice
    edges = np.unique(np.quantile(vox["cellularity"], np.linspace(0, 1, N_BINS + 1)))
    vox["bin"] = np.clip(np.searchsorted(edges, vox["cellularity"], side="right") - 1,
                         0, len(edges) - 2)
    mids = vox.groupby("bin")["cellularity"].median()
    fig, ax = plt.subplots(figsize=FIGSIZE_IN)
    curve = []
    for g in C.GROUPS:
        mb = (vox[vox["condition"] == g].groupby(["mouse", "bin"])["fn1"].mean()
              .unstack("bin"))
        if mb.empty:
            continue
        mu, se = mb.mean(), mb.sem()
        x = mids.loc[mu.index]
        ax.errorbar(x, mu, yerr=se, color=col[g], marker="o", ms=3.5, lw=1.2, capsize=2,
                    label=f"{g} (n = {len(mb)})")
        curve.append(pd.DataFrame({"condition": g, "bin": mu.index,
                                   "cellularity_median": x.values,
                                   "fn1_mean": mu.values, "fn1_sem": se.values}))
    if curve:
        pd.concat(curve).to_csv(os.path.join(out_dir, "FN1_vs_cellularity_curve.csv"),
                                index=False)
    ax.set_xlabel("local cellularity", fontsize=fs)
    ax.set_ylabel("FN1 intensity (voxel mean)", fontsize=fs)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=fs - 1, frameon=False)
    style_axes(ax, fs, x_nbins=3)
    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, "FN1_vs_cellularity_curve"))

    # 1b. rho per mouse
    fig, ax = plt.subplots(figsize=(1.4, 2.0))
    rng = np.random.default_rng(0)
    for i, g in enumerate(C.GROUPS):
        s = per_slice.loc[per_slice["condition"] == g, "rho"].dropna()
        m = per_mouse.loc[per_mouse["condition"] == g, "rho"].dropna()
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(s)), s, s=5, color=col[g],
                   alpha=0.45, lw=0)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(m)), m, s=18, color=col[g],
                   edgecolor="white", lw=0.6, zorder=4)
        if len(m):
            ax.hlines(np.tanh(np.arctanh(m.clip(-.999, .999)).mean()), i - 0.25, i + 0.25,
                      color="0.15", lw=1.2, zorder=5)
    ax.axhline(0, color="0.6", lw=0.6, ls="--")
    ax.set_ylim(-1, 1)
    ax.set_ylabel("Spearman ρ (cellularity, FN1)", fontsize=fs)
    if np.isfinite(st["rho_welch_p"]):
        ax.set_title(f"Welch p = {st['rho_welch_p']:.3g}", fontsize=fs)
    style_axes(ax, fs, x_nbins=3)
    ax.set_xticks(range(len(C.GROUPS)))
    ax.set_xticklabels(C.GROUPS, fontsize=fs)
    ax.set_xlim(-0.6, len(C.GROUPS) - 0.4)
    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, "FN1_vs_cellularity_rho"))

    # 2b. mean FN1 over linear cellularity (equal-width bins), mean +/- SEM of mice
    top = float(np.quantile(vox["cellularity"], LINE_XMAX_Q))
    le = np.linspace(0, top, LINE_BINS + 1)
    vb = np.clip(np.floor(vox["cellularity"] / (top / LINE_BINS)).astype(int),
                 0, LINE_BINS - 1)
    vox["lbin"] = np.where(vox["cellularity"] <= top, vb, -1)
    mids = (le[:-1] + le[1:]) / 2
    fig, ax = plt.subplots(figsize=FIGSIZE_IN)
    lines = []
    for g in C.GROUPS:
        d = vox[(vox["condition"] == g) & (vox["lbin"] >= 0)]
        n = d.groupby("lbin").size().reindex(range(LINE_BINS), fill_value=0)
        mb = (d.groupby(["mouse", "lbin"])["fn1"].mean().unstack("lbin")
              .reindex(columns=range(LINE_BINS)))
        mu, se = mb.mean(), mb.sem().fillna(0)
        ok = (n >= LINE_MIN_VOXELS).to_numpy() & mu.notna().to_numpy()
        ax.fill_between(mids[ok], (mu - se)[ok], (mu + se)[ok], color=col[g],
                        alpha=0.2, lw=0)
        ax.plot(mids[ok], mu[ok], color=col[g], lw=1.4, label=f"{g} (n = {len(mb)})")
        lines.append(pd.DataFrame({"condition": g, "cellularity_mid": mids,
                                   "n_voxels": n.values, "fn1_mean": mu.values,
                                   "fn1_sem": se.values}))
    pd.concat(lines).to_csv(os.path.join(out_dir, "FN1_vs_cellularity_line.csv"),
                            index=False)
    ax.set_xlim(0, top)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("local cellularity", fontsize=fs)
    ax.set_ylabel("FN1 intensity (voxel mean)", fontsize=fs)
    ax.legend(fontsize=fs - 1, frameon=False)
    style_axes(ax, fs, x_nbins=3)
    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, "FN1_vs_cellularity_line"))
    print(f"[saved] csv files in {out_dir}")


if __name__ == "__main__":
    main()
