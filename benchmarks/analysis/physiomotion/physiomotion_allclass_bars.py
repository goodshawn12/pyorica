# -*- coding: utf-8 -*-
"""PhysioMotion all-class grouped bar chart, exactly parallel to the
paper's driving/laparoscopy figures (Wendeng's Fig.6/7 format):
bars = across-subject MEAN of subject-level per-class medians,
error bars = SD; blue = ASR vs IIR, orange = full pipeline vs IIR.
Legend wording follows the 10/2 TP feedback (precise stage names).

Input: physiomotion_primary/pm_retention_ics.csv (30 subjects)
Output: report_figures/20_physiomotion_allclass_bars.png (+paper)
"""
import csv
from pathlib import Path

import numpy as np

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from pm_common import FIGS, RESULTS  # noqa: E402

SRC = RESULTS / "physiomotion_primary" / "pm_retention_ics.csv"
FIG = FIGS / "physiomotion_allclass_bars.png"
PAPER = FIGS / "physiomotion_allclass_bars_PAPER.png"

CLASSES = ["brain", "muscle", "eye", "heart", "line_noise",
           "channel_noise", "other"]
PRETTY = {"brain": "brain", "muscle": "muscle artifact",
          "eye": "eye blink", "heart": "heart beat",
          "line_noise": "line noise", "channel_noise": "channel noise",
          "other": "other"}
C_ASR, C_FULL = "#5b8db8", "#f29b38"
INK, MUTED = "#0b0b0b", "#898781"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = {}
    with open(SRC, newline="") as fh:
        for r in csv.DictReader(fh):
            ms_iir = float(r["ms_iir"])
            if ms_iir <= 0:
                continue
            by.setdefault(r["label"], {}).setdefault(int(r["subject"]), []) \
              .append((100.0 * float(r["ms_asr"]) / ms_iir,
                       100.0 * float(r["ms_online"]) / ms_iir))

    stats = {}
    for c in CLASSES:
        subj_map = by.get(c, {})
        a = np.array([np.median([v[0] for v in vals])
                      for vals in subj_map.values() if vals])
        o = np.array([np.median([v[1] for v in vals])
                      for vals in subj_map.values() if vals])
        if len(a):
            stats[c] = (a, o)
            print(f"{PRETTY[c]:14} n={len(a):2d}  "
                  f"ASR {a.mean():5.1f}\u00b1{a.std(ddof=0):4.1f}  "
                  f"full {o.mean():5.1f}\u00b1{o.std(ddof=0):4.1f}")

    fig, ax = plt.subplots(figsize=(11.8, 5.6), facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.2)
    xs, labels = [], []
    for k, c in enumerate([c for c in CLASSES if c in stats]):
        a, o = stats[c]
        ax.bar(k - 0.19, a.mean(), width=0.36, color=C_ASR, alpha=0.9,
               zorder=2)
        ax.bar(k + 0.19, o.mean(), width=0.36, color=C_FULL, alpha=0.9,
               zorder=2)
        ax.errorbar([k - 0.19, k + 0.19], [a.mean(), o.mean()],
                    yerr=[a.std(ddof=0), o.std(ddof=0)], fmt="none",
                    ecolor=INK, elinewidth=1.3, capsize=4, zorder=3)
        xs.append(k)
        labels.append(f"{PRETTY[c]}\n(n={len(a)} subj)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=10.5, color=INK, rotation=20,
                       ha="right")
    ax.set_ylabel("% energy retained vs IIR (lower = more removed)",
                  fontsize=11, color=INK)
    ax.set_ylim(0, 112)
    ax.axhline(100, color=MUTED, lw=0.9, ls="--")
    ax.tick_params(colors=INK)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", lw=0.7)
    ax.set_axisbelow(True)
    import matplotlib.patches as mpatches
    ax.legend(handles=[
        mpatches.Patch(color=C_ASR, label="ASR vs IIR"),
        mpatches.Patch(color=C_FULL, label="ASR+ORICA+ICLabel vs IIR")],
        fontsize=10.5, frameon=True, framealpha=1.0, edgecolor="white",
        loc="upper right")

    fig.suptitle(
        "PhysioMotion (30 subjects): energy retained per IC class \u2014 "
        "same format as the driving / laparoscopy figures",
        fontsize=13.5, color=INK, x=0.03, ha="left")
    fig.text(0.03, 0.012,
             "PhysioMotion ds006386, one run per subject, 24 channels shared with the driving "
             "montage; bars = across-subject mean of subject-level "
             "per-class medians, error bars = SD;\nenergies after min 8 "
             "(convergence excluded). Rare classes (heart/line/channel) "
             "are descriptive \u2014 few subjects contribute.",
             fontsize=8.5, color=MUTED)

    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150, facecolor="white")
    for t_ in list(fig.texts):
        t_.remove()
    PAPER.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"saved {FIG}\nsaved {PAPER}")


if __name__ == "__main__":
    main()
