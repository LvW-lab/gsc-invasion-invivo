"""Figure saving, axis style, WT-vs-KO statistics and the group bar figure."""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from . import config as C


def save_fig(fig, stem, formats=None, dpi=300, tight=False):
    """Save <stem>.<ext> for every format, then close the figure."""
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    kw = {"bbox_inches": "tight"} if tight else {}
    for ext in formats or C.FORMATS:
        fp = f"{stem}.{ext}"
        fig.savefig(fp, dpi=dpi if ext == "png" else None, **kw)
        print(f"[saved] {fp}")
    plt.close(fig)


def style_axes(ax, fontsize=7, x_nbins=None):
    if x_nbins:
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(x_nbins))
    ax.tick_params(labelsize=fontsize, width=0.6, length=2.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def group_stats(per_mouse, col, groups=None):
    """Mean +/- SEM per group of the mouse values, Welch t-test and Mann-Whitney U."""
    groups = groups or C.GROUPS
    a = per_mouse.loc[per_mouse["condition"] == groups[0], col].dropna().to_numpy()
    b = per_mouse.loc[per_mouse["condition"] == groups[1], col].dropna().to_numpy()
    out = dict(metric=col)
    for g, x in zip(groups, (a, b)):
        out.update({f"{g}_n_mice": len(x), f"{g}_mean": x.mean() if len(x) else np.nan,
                    f"{g}_sem": x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan})
    out[f"ratio_{groups[1]}_{groups[0]}"] = out[f"{groups[1]}_mean"] / out[f"{groups[0]}_mean"]
    if len(a) >= 2 and len(b) >= 2:
        out["welch_t_p"] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        out["mannwhitney_p"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    else:
        out["welch_t_p"] = out["mannwhitney_p"] = np.nan
    return out


def print_group_stats(st, groups=None, label=""):
    a, b = groups or C.GROUPS
    print(f"\n  {label}{a} {st[f'{a}_mean']:.4g} ± {st[f'{a}_sem']:.2g} "
          f"(n = {st[f'{a}_n_mice']} mice)  vs  {b} {st[f'{b}_mean']:.4g} ± "
          f"{st[f'{b}_sem']:.2g} (n = {st[f'{b}_n_mice']})  "
          f"{b}/{a} = {st[f'ratio_{b}_{a}']:.2f}\n"
          f"        Welch t-test p = {st['welch_t_p']:.3g}, "
          f"Mann-Whitney p = {st['mannwhitney_p']:.3g}   (mean ± SEM of mice)")


def group_bar_figure(per_slice, per_mouse, col, ylabel, p, groups=None,
                     figsize=(1.4, 2.0), fontsize=7, show_slices=False):
    """Bar = mean of mice +/- SEM, large dots = mice, small dots = slices (optional)."""
    groups = groups or C.GROUPS
    fig, ax = plt.subplots(figsize=figsize)
    rng = np.random.default_rng(0)
    for i, g in enumerate(groups):
        color = C.CONDITION_COLORS.get(g, "0.5")
        m = per_mouse.loc[per_mouse["condition"] == g, col].dropna()
        if len(m):
            sem = m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else 0
            ax.bar(i, m.mean(), width=0.6, color=color, alpha=0.35, edgecolor=color, lw=0.8)
            ax.errorbar(i, m.mean(), yerr=sem, color="0.15", capsize=3, lw=0.8)
        if show_slices:
            s = per_slice.loc[per_slice["condition"] == g, col].dropna()
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(s)), s, s=5, color=color,
                       alpha=0.45, lw=0, zorder=3)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(m)), m, s=18, color=color,
                   edgecolor="white", lw=0.6, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=fontsize)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    style_axes(ax, fontsize)
    ax.set_ylim(bottom=0)
    if np.isfinite(p):
        ax.set_title(f"Welch p = {p:.3g}", fontsize=fontsize)
    fig.tight_layout()
    return fig
