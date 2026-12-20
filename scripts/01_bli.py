"""BLI (IVIS total flux) per week, WT vs KO.

1. Growth curves, raw and relative to the first week; three views each: one line
   per animal coloured by condition, one colour per animal, mean +/- SEM per condition.
2. Cumulative incidence of reaching the BLI threshold. Event = first week with total
   flux >= EVENT_THRESHOLD; a mouse that never crosses is censored at its own last
   measured week (also covers mice that left the study early). Kaplan-Meier
   (1 - survival) or Nelson-Aalen cumulative hazard; log-rank test WT vs KO.

Output: <out>/bli/
"""

import os

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, NelsonAalenFitter
from lifelines.statistics import logrank_test

from gsc_invasion import cli
from gsc_invasion import config as C

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
BLI_COLORS = {"WT": "tab:blue", "KO": "tab:red"}
EVENT_THRESHOLD = 1e8          # BLI total flux (p/s) defining the event
CURVE_TYPE = "incidence"       # "incidence" (1 - Kaplan-Meier) or "hazard" (Nelson-Aalen)
SHOW_CENSOR_MARKS = True
# ----------------------------------------------------------------------------


def load_bli(path):
    """-> (DataFrame, week column names, weeks as int). Columns: Animal, Condition, weeks."""
    df = pd.read_csv(path, sep="\t")
    df["Animal"] = df["Animal"].astype(str)
    week_cols = list(df.columns[2:])
    return df, week_cols, [int(w) for w in week_cols]


def plot_growth(data, week_cols, weeks, view, ylabel, title, out_png, baseline=False):
    """view: "condition", "animal" or "mean" (mean +/- SEM per condition)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    if view == "condition":
        seen = set()
        for _, row in data.iterrows():
            cond = row["Condition"]
            ax.plot(weeks, row[week_cols].values.astype(float), "-o",
                    color=BLI_COLORS[cond], alpha=0.8, markersize=4,
                    label=None if cond in seen else cond)
            seen.add(cond)
        legend = dict(title="Condition")
    elif view == "animal":
        colors = cm.tab20(np.linspace(0, 1, len(data)))
        for (_, row), color in zip(data.iterrows(), colors):
            ax.plot(weeks, row[week_cols].values.astype(float), "-o", color=color,
                    alpha=0.9, markersize=4, label=f"{row['Animal']} ({row['Condition']})")
        legend = dict(title="Animal ID", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    else:
        for cond, color in BLI_COLORS.items():
            sub = data[data["Condition"] == cond][week_cols].astype(float)
            mean = sub.mean(axis=0, skipna=True).values
            n = sub.count(axis=0).values            # mice still measured that week
            sem = sub.std(axis=0, skipna=True).values / np.sqrt(n)
            ax.errorbar(weeks, mean, yerr=sem, fmt="-o", color=color, capsize=4,
                        markersize=5, linewidth=2, label=f"{cond} (n={n[0]}→{n[-1]})")
        legend = dict(title="Condition")
    if baseline:
        ax.axhline(100, color="gray", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("Week")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(**legend)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[saved] {out_png}")


def event_time_and_status(row, week_cols, weeks, threshold):
    """First week with signal >= threshold (event), else censored at the mouse's
    last observed week. No observed week -> (NaN, False)."""
    vals = row[week_cols].astype(float)
    observed = [(w, v) for w, v in zip(weeks, vals) if pd.notna(v)]
    if not observed:
        return np.nan, False
    for w, v in observed:
        if v >= threshold:
            return w, True
    return observed[-1][0], False


def survival_table(df, week_cols, weeks, threshold):
    out = df.copy()
    te = [event_time_and_status(r, week_cols, weeks, threshold) for _, r in df.iterrows()]
    out["event_time"] = [t for t, _ in te]
    out["event_observed"] = [e for _, e in te]
    n_dropped = out["event_time"].isna().sum()
    if n_dropped:
        print(f"[warn] {n_dropped} mice without any observed week were dropped.")
    return out.dropna(subset=["event_time"]).copy()


def plot_cumulative(surv, out_png):
    fig, ax = plt.subplots(figsize=(9, 6))
    groups = {}
    for cond, color in BLI_COLORS.items():
        sub = surv[surv["Condition"] == cond]
        if sub.empty:
            continue
        groups[cond] = sub
        label = f"{cond} (n={len(sub)}, events={int(sub['event_observed'].sum())})"
        censor = dict(show_censors=SHOW_CENSOR_MARKS, censor_styles={"marker": "|", "ms": 8})
        if CURVE_TYPE == "hazard":
            f = NelsonAalenFitter().fit(sub["event_time"], sub["event_observed"], label=label)
            f.plot_cumulative_hazard(ax=ax, color=color, **censor)
        else:
            f = KaplanMeierFitter().fit(sub["event_time"], sub["event_observed"], label=label)
            f.plot_cumulative_density(ax=ax, color=color, **censor)

    p = np.nan
    if "WT" in groups and "KO" in groups:
        p = logrank_test(groups["WT"]["event_time"], groups["KO"]["event_time"],
                         event_observed_A=groups["WT"]["event_observed"],
                         event_observed_B=groups["KO"]["event_observed"]).p_value
        p_str = "< 0.0001" if p < 0.0001 else f"= {p:.4f}"
        ax.text(0.03, 0.96, f"log-rank p {p_str}", transform=ax.transAxes,
                va="top", ha="left", fontsize=11,
                bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.85))
        print(f"[stats] log-rank WT vs KO: p = {p:.4g}")

    what = "hazard" if CURVE_TYPE == "hazard" else "incidence"
    ax.set_xlabel("Week")
    ax.set_ylabel(f"Cumulative {what} (BLI ≥ {EVENT_THRESHOLD:.0e} p/s)")
    ax.set_title(f"Cumulative {what} of reaching BLI threshold")
    if CURVE_TYPE != "hazard":
        ax.set_ylim(0, 1.02)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(title="Condition", loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[saved] {out_png}")


def main():
    cli.setup(__doc__.splitlines()[0])
    out = C.out_dir("bli")
    bli, week_cols, weeks = load_bli(C.IVIS_FILE)
    norm = bli.copy()                         # % of each animal's first week
    norm[week_cols] = bli[week_cols].div(bli[week_cols[0]], axis=0) * 100

    for data, ylab, ttl, stem, base in (
            (bli, "Total flux (p/s)", "IVIS bioluminescence", "ivis", False),
            (norm, f"Signal (% of week {week_cols[0]})",
             f"IVIS growth relative to week {week_cols[0]}", "ivis_growth", True)):
        for view, suffix, t in (("condition", "by_condition", f"{ttl} by condition"),
                                ("animal", "by_animal", f"{ttl} by animal"),
                                ("mean", "mean_sem_by_condition",
                                 f"{ttl}: mean ± SEM by condition")):
            plot_growth(data, week_cols, weeks, view, ylab, t,
                        os.path.join(out, f"{stem}_{suffix}.png"), base)

    surv = survival_table(bli, week_cols, weeks, EVENT_THRESHOLD)
    print(surv[["Animal", "Condition", "event_time", "event_observed"]].to_string(index=False))
    surv[["Animal", "Condition", "event_time", "event_observed"]].to_csv(
        os.path.join(out, "ivis_threshold_events.csv"), index=False)
    plot_cumulative(surv, os.path.join(out, f"ivis_cumulative_{CURVE_TYPE}.png"))


if __name__ == "__main__":
    main()
