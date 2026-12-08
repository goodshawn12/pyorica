# -*- coding: utf-8 -*-
"""Yuan 2019 dry-electrode dataset: Pz difference wave by pipeline stage.

Source: <results>/yuan2019_primary_first120/yuan_p300.csv + yuan_p300_waves.npz
(yuan2019_p300.py). Pz, target-minus-standard difference
wave, baseline -200..0 ms, amplitude window 274-374 ms fixed from the sitting
IIR grand average. In the motion blocks every movement cue is an oddball tone.

Row 1: across-subject median difference wave per condition, three stages.
Row 2: (left) per-subject window amplitude, paired across stages;
       (right) single-trial SD of the window mean over target trials.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from yuan2019_qc import RESULTS  # noqa: E402

RUN = RESULTS / "yuan2019_primary_first120"
OUT = RESULTS / "yuan2019_figures" / "erp_diff_Pz.png"
CONDS = ["odd", "shh", "shv", "wlk"]
COND_LAB = {"odd": "sitting", "shh": "head shake", "shv": "head nod",
            "wlk": "walking"}
STAGES = ["iir", "asr", "output"]
LBL = {"iir": "IIR", "asr": "ASR", "output": "ASR+ORICA+ICLabel"}
COL = {"iir": "#898781", "asr": "#2a78d6", "output": "#eb6834"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
WIN = (274, 374)
YW = 9.0          # wave panels y-limit (uV)
YA = (-9.0, 14.0)  # amplitude panel y-limit (uV)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9.5)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RUN / "yuan_p300.csv")
    z = np.load(RUN / "yuan_p300_waves.npz")
    t = z["t"] * 1000.0
    keys = [k.split("|") for k in z["keys"]]
    W = z["waves"]

    fig = plt.figure(figsize=(16.5, 9.2), facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.42,
                          wspace=0.22, left=0.055, right=0.985, top=0.86,
                          bottom=0.135)

    # ---- row 1: difference waves -----------------------------------------
    for j, cond in enumerate(CONDS):
        ax = fig.add_subplot(gs[0, j])
        ax.axvspan(*WIN, color=GRID, alpha=0.7, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        n = 0
        for stage in STAGES:
            idx = [i for i, k in enumerate(keys)
                   if k[1] == cond and k[2] == stage]
            n = len(idx)
            med = np.median(W[idx], axis=0)
            off = np.abs(med) > YW
            ax.plot(t, np.clip(med, -YW, YW), color=COL[stage],
                    lw=1.6 if stage == "iir" else 2.0,
                    label=LBL[stage], zorder=2 if stage == "iir" else 3)
            if stage == "iir" and off.any():
                ax.text(0.98, 0.04, "IIR exceeds axis range", fontsize=8.5,
                        color=MUTED, ha="right", transform=ax.transAxes)
        ax.set_xlim(-200, 800)
        ax.set_ylim(-YW, YW)
        ax.set_title(f"{'ABCD'[j]}  {COND_LAB[cond]}  (n = {n})",
                     fontsize=11.5, color=INK, loc="left", pad=6)
        ax.set_xlabel("time from tone onset (ms)", fontsize=10, color=INK)
        if j == 0:
            ax.set_ylabel("target − standard at Pz (µV)", fontsize=10.5,
                          color=INK)
            ax.text(np.mean(WIN), -YW * 0.92, "amplitude\nwindow",
                    fontsize=8.5, color=MUTED, ha="center", va="bottom")
        if j == 3:
            ax.legend(frameon=False, fontsize=9.5, loc="upper right",
                      borderaxespad=0.2)
        style(ax)

    # ---- row 2 left: per-subject amplitude -------------------------------
    ax = fig.add_subplot(gs[1, :2])
    rng = np.random.default_rng(0)
    offs = {"iir": -0.25, "asr": 0.0, "output": 0.25}
    for k, cond in enumerate(CONDS):
        piv = df[df.cond == cond].pivot(index="subject", columns="stage",
                                        values="p300_uV")[STAGES]
        xs = {s: k + offs[s] + rng.uniform(-0.03, 0.03, len(piv))
              for s in STAGES}
        v = piv.clip(*YA)
        for i in range(len(piv)):
            ax.plot([xs[s][i] for s in STAGES], v.iloc[i].values,
                    color=GRID, lw=0.9, zorder=1)
        for s in STAGES:
            clipped = (piv[s] < YA[0]) | (piv[s] > YA[1])
            ax.scatter(xs[s][~clipped], v[s][~clipped], s=24, color=COL[s],
                       edgecolor="white", lw=0.6, zorder=3,
                       label=LBL[s] if k == 0 else None)
            ax.scatter(xs[s][clipped], v[s][clipped], s=34, color=COL[s],
                       marker="^", edgecolor="white", lw=0.6, zorder=3)
            m = np.median(piv[s])
            ax.plot([k + offs[s] - 0.1, k + offs[s] + 0.1], [m, m],
                    color=COL[s], lw=2.6, zorder=4, solid_capstyle="round")
            ax.text(k + offs[s], YA[0] + 0.5, f"{m:.1f}", fontsize=9,
                    color=INK, ha="center")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels([COND_LAB[c] for c in CONDS], fontsize=10.5)
    ax.set_ylim(*YA)
    ax.set_ylabel("target − standard, 274–374 ms (µV)", fontsize=10.5,
                  color=INK)
    ax.set_title("E  Per-subject amplitude (numbers = across-subject median; "
                 "triangles = beyond axis range)", fontsize=11.5, color=INK,
                 loc="left", pad=6)
    style(ax)

    # ---- row 2 right: single-trial SD ------------------------------------
    ax = fig.add_subplot(gs[1, 2:])
    for k, cond in enumerate(CONDS):
        piv = df[df.cond == cond].pivot(index="subject", columns="stage",
                                        values="trial_sd_uV")[STAGES]
        xs = {s: k + offs[s] + rng.uniform(-0.03, 0.03, len(piv))
              for s in STAGES}
        for i in range(len(piv)):
            ax.plot([xs[s][i] for s in STAGES], piv.iloc[i].values,
                    color=GRID, lw=0.9, zorder=1)
        for s in STAGES:
            ax.scatter(xs[s], piv[s], s=24, color=COL[s], edgecolor="white",
                       lw=0.6, zorder=3)
            m = np.median(piv[s])
            ax.plot([k + offs[s] - 0.1, k + offs[s] + 0.1], [m, m],
                    color=COL[s], lw=2.6, zorder=4, solid_capstyle="round")
            ax.text(k + offs[s], 2.25, f"{m:.0f}", fontsize=9, color=INK,
                    ha="center")
    ax.set_yscale("log")
    ax.set_ylim(2, 1500)
    ax.set_yticks([3, 10, 30, 100, 300, 1000])
    ax.set_yticklabels(["3", "10", "30", "100", "300", "1000"])
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels([COND_LAB[c] for c in CONDS], fontsize=10.5)
    ax.set_ylabel("single-trial SD of window mean,\ntarget trials "
                  "(µV, log scale)", fontsize=10.5, color=INK)
    ax.set_title("F  Trial-to-trial variability (numbers = across-subject "
                 "median)", fontsize=11.5, color=INK, loc="left", pad=6)
    style(ax)

    note = ("Dry-electrode cued-artifact dataset (Yuan 2019, unpublished), "
            "10 subjects (walking: 9, one subject's walk blocks excluded for "
            "signal collapse); reference configuration, calibration = first "
            "120 s. Auditory oddball, 20% targets;\nper subject 36 / 24 / 24 "
            "/ 48 target trials (sitting / shake / nod / walk); in the motion "
            "blocks each movement cue is an oddball tone. No trial rejection. "
            "A–D: across-subject median wave. Window fixed from the sitting "
            "IIR grand average.")
    fig.text(0.012, 0.012, note, fontsize=8.8, color=MUTED, va="bottom")
    fig.savefig(OUT.with_name(OUT.stem + "_PAPER.png"), dpi=150,
                facecolor="white")
    fig.suptitle("The oddball response at Pz survives the cleaning: sitting "
                 "amplitude is unchanged through the pipeline, and during "
                 "head motion\nASR brings trial-to-trial variability down to "
                 "the sitting level while a smaller target-minus-standard "
                 "positivity remains", fontsize=13, color=INK, x=0.012, ha="left",
                 y=0.985)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
