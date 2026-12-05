# -*- coding: utf-8 -*-
"""Fig 27: PhysioMotion ground-truth duel (online vs batch ICA scored on
annotated channels, no decomposition in the outcome).

Source: results/physiomotion_gt_duel/gt_duel_summary.csv (six arms),
gt_duel_costmatched.csv (cost-matched oracle). No rerun.

A  M = 20-45 Hz power on annotated channels, cued EMG event / nearest quiet
   window (1 = event no longer visible). Log axis.
B  broadband power retained in quiet windows, relative to ASR (cost).
C  same M during cued head movements (negative control).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from pm_common import FIGS, RESULTS  # noqa: E402

RES = RESULTS / "physiomotion_gt_duel"
OUT_DIR = FIGS
C_BATCH, C_ONLINE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"

# key, label, colour, filled
ARMS = [
    ("iir", "IIR", MUTED, True),
    ("asr", "ASR", MUTED, True),
    ("batch_label", "batch ICA,\nlabel-only", C_BATCH, True),
    ("batch_p07", "batch ICA,\np ≥ 0.7", C_BATCH, True),
    ("online", "online\npipeline", C_ONLINE, True),
    ("oracle_cm", "batch\noracle,\ncost-matched", C_BATCH, False),
    ("batch_oracle", "batch\noracle,\nfree", C_BATCH, False),
]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9.5)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def strip(ax, cols, arms, fmt):
    rng = np.random.default_rng(0)
    for k, (key, lab, col, filled) in enumerate(arms):
        v = cols[key].dropna().values
        x = k + rng.uniform(-0.16, 0.16, len(v))
        ax.scatter(x, v, s=20, facecolor=col if filled else "white",
                   edgecolor=col if not filled else "white", lw=0.9,
                   alpha=0.9, zorder=3)
        m = np.median(v)
        ax.plot([k - 0.3, k + 0.3], [m, m], color=INK, lw=2.2, zorder=4,
                solid_capstyle="round")
        ax.annotate(fmt.format(m), (k + 0.33, m), fontsize=9, color=INK,
                    va="center", ha="left", zorder=5)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([a[1] for a in arms], fontsize=8.6)
    ax.set_xlim(-0.6, len(arms) - 0.1)


def main():
    s = pd.read_csv(RES / "gt_duel_summary.csv")
    cm = pd.read_csv(RES / "gt_duel_costmatched.csv")
    s = s.merge(cm[["subject", "M_oracle_costmatched",
                    "cost_oracle_costmatched"]], on="subject")
    M = {a[0]: s[f"M_{a[0]}"] for a in ARMS if a[0] != "oracle_cm"}
    M["oracle_cm"] = s["M_oracle_costmatched"]
    cost = {a[0]: s[f"cost_{a[0]}"] for a in ARMS
            if a[0] not in ("oracle_cm", "iir")}
    cost["oracle_cm"] = s["cost_oracle_costmatched"]
    mot_arms = [a for a in ARMS if a[0] in ("asr", "online", "batch_oracle")]
    Mmot = {a[0]: s[f"Mmot_{a[0]}"] for a in mot_arms}

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6),
                             gridspec_kw={"width_ratios": [1.45, 1.25, 0.7]})
    ax = axes[0]
    strip(ax, M, ARMS, "{:.2f}")
    ax.set_yscale("log")
    ax.axhline(1, color=MUTED, lw=0.9, ls=(0, (3, 3)))
    ax.text(-0.55, 1.04, "1 = event not visible", fontsize=8.6, color=MUTED,
            va="bottom")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.set_ylabel("M: 20–45 Hz power, cued EMG event / quiet\n"
                  "(annotated channels, log scale)", fontsize=10.5)
    ax.set_title("A  Cued facial EMG remaining after each route",
                 fontsize=11.5, loc="left", pad=8)
    style(ax)

    ax = axes[1]
    strip(ax, cost, [a for a in ARMS if a[0] != "iir"], "{:.2f}")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("broadband power kept in quiet windows\n(relative to ASR)",
                  fontsize=10.5)
    ax.set_title("B  Cost: how much quiet-window signal is kept",
                 fontsize=11.5, loc="left", pad=8)
    style(ax)

    ax = axes[2]
    strip(ax, Mmot, mot_arms, "{:.2f}")
    ax.set_yscale("log")
    ax.axhline(1, color=MUTED, lw=0.9, ls=(0, (3, 3)))
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.set_ylabel("M during cued head movement", fontsize=10.5)
    ax.set_title("C  Control: cued head movement", fontsize=11.5, loc="left", pad=8)
    style(ax)

    fig.tight_layout(rect=(0, 0.085, 1, 0.88))
    n_mot = int(Mmot["online"].notna().sum())
    note = ("PhysioMotion, 30 subjects, 24 channels, one run each; cued EMG events that "
            "overlap no other annotation (median 4 per subject). Dot = one "
            "subject; black bar and number = median across subjects. Filled "
            "blue = batch ICA with a fixed rejection rule;\nopen blue = batch "
            "oracle that selects components using the annotations "
            "(cost-matched: must keep at least as much quiet-window power as "
            "the online pipeline in that subject). All routes start from the "
            f"same ASR output. Panel C: {n_mot} subjects with head-movement "
            "events in the analysed run.")
    fig.text(0.012, 0.012, note, fontsize=8.6, color=MUTED, va="bottom")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "physiomotion_gt_duel.png"
    fig.savefig(out.with_name(out.stem + "_PAPER.png"), dpi=150,
                facecolor="white")
    fig.suptitle("Scored on annotated channels without any decomposition: "
                 "the online pipeline removes cued EMG beyond ASR and matches "
                 "batch ICA under the same rule;\nonly a batch solution "
                 "selected with the annotations does better at equal cost",
                 fontsize=13, color=INK, x=0.012, ha="left", y=0.985)
    fig.savefig(out, dpi=150, facecolor="white")
    print("saved", out)

    print("\nmedians (n subjects):")
    for key, lab, *_ in ARMS:
        line = f"  {key:13} M {np.nanmedian(M[key]):6.2f} (n={M[key].notna().sum()})"
        if key in cost:
            line += f"   cost {np.nanmedian(cost[key]):.3f}"
        if key in Mmot:
            line += f"   Mmot {np.nanmedian(Mmot[key]):.2f} (n={Mmot[key].notna().sum()})"
        print(line)
    for a, b in (("online", "asr"), ("online", "batch_p07"),
                 ("oracle_cm", "online"), ("batch_oracle", "online")):
        print(f"  Wilcoxon {a} vs {b}: p={wilcoxon(M[a], M[b]).pvalue:.2e}")
    ok = Mmot["online"].notna()
    print(f"  Wilcoxon Mmot online vs asr: "
          f"p={wilcoxon(Mmot['online'][ok], Mmot['asr'][ok]).pvalue:.2e}")


if __name__ == "__main__":
    main()
