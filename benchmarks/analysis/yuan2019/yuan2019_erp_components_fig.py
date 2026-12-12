# -*- coding: utf-8 -*-
"""Companions to yuan2019_erp_waves_fig.py (Yuan 2019 oddball ERPs).

erp_waves_{Cz,Pz}_annot.png : the waveforms with the component windows shaded
    and labelled.
erp_components.png : per-subject mean amplitude in those windows at each
    pipeline stage (dot = subject, lines pair stages, bar = median), with the
    number of subjects showing the expected polarity. Table:
    <results>/yuan2019_primary_first120/yuan_erp_components.csv
Windows are centred on the peaks of the seated-condition grand average (WIN).
Descriptive only, no test. Reuses the epoching of yuan2019_erp_waves_fig.py.
Usage: python benchmarks/analysis/yuan2019/yuan2019_erp_components_fig.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import yuan2019_erp_waves_fig as F  # noqa: E402

# peak of the seated grand average (full pipeline) +-30 ms (N1 116 ms, P2
# 184 ms at Cz, standards) or +-50 ms (P3 324 ms at Pz, targets)
WIN = {"N1": (86, 146, -1), "P2": (154, 214, +1), "P3": (274, 374, +1)}
SHOW = {"Cz": ["N1", "P2"], "Pz": ["P3"]}
ROWS = [
    ("Cz", "N1", "odd_0",
     "N1 at Cz, standard tones\n(86-146 ms; expected negative)"),
    ("Cz", "P2", "odd_0",
     "P2 at Cz, standard tones\n(154-214 ms; expected positive)"),
    ("Pz", "P3", "odd_1",
     "P3 at Pz, target tones\n(274-374 ms; expected positive)"),
    ("Pz", "P3", "odd_0",
     "same window at Pz, standard tones\n(no P3 expected)"),
]
ST_LAB = ["IIR\nonly", "ASR", "ASR+ORICA\n+ICLabel"]
ST_COL = ["#898781", "#3E7CB1", "#E8A33D"]
YL = 10.0


def annotated(ch, acc, t):
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 9.6), facecolor="white",
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.115,
                        hspace=0.2, wspace=0.08)
    for r, stage in enumerate(F.STAGES):
        for c, cond in enumerate(F.CONDS):
            ax = axes[r, c]
            for nm in SHOW[ch]:
                a, b, _ = WIN[nm]
                ax.axvspan(a, b, color="#f1e9c9", alpha=0.75, lw=0, zorder=0)
                if r == 0:
                    ax.text((a + b) / 2, F.YL * 0.97, nm, ha="center",
                            va="top", fontsize=10.5, fontweight="bold",
                            color="#7a6a1c")
            ax.axhline(0, color=F.MUTED, lw=0.8)
            ax.axvline(0, color=F.MUTED, lw=0.8, ls=(0, (3, 3)))
            if F.SOA[cond] * 1000 < 800:
                ax.axvline(F.SOA[cond] * 1000, color=F.MUTED, lw=0.8,
                           ls=(0, (1, 2)))
                if r == 0:
                    ax.text(F.SOA[cond] * 1000 - 8, -F.YL * 0.7, "next tone",
                            fontsize=8, color=F.MUTED, ha="right")
            clipped = False
            for lb, col, name in (
                    ("odd_0", F.C_STD, "standard (frequent tone)"),
                    ("odd_1", F.C_TGT, "target (rare tone)")):
                W = acc[(ch, cond, stage, lb)]
                m = W.mean(0)
                se = W.std(0, ddof=1) / np.sqrt(len(W))
                clipped |= bool((np.abs(m) > F.YL).any())
                ax.fill_between(t, np.clip(m - se, -F.YL, F.YL),
                                np.clip(m + se, -F.YL, F.YL), color=col,
                                alpha=0.18, lw=0)
                ax.plot(t, np.clip(m, -F.YL, F.YL), color=col, lw=1.9,
                        label=name)
            if clipped:
                ax.text(0.98, 0.04, "exceeds axis range", fontsize=8.5,
                        color=F.MUTED, ha="right", transform=ax.transAxes)
            ax.set_xlim(-200, 800)
            ax.set_ylim(-F.YL, F.YL)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.yaxis.grid(True, color=F.GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=9.5)
            if r == 0:
                n = len(acc[(ch, cond, stage, "odd_1")])
                ax.set_title(f"{F.COND_LAB[cond]}  (n = {n})", fontsize=12,
                             loc="left", pad=6)
            if c == 0:
                ax.set_ylabel(f"{F.LBL[stage]}\n\n{ch} (µV)", fontsize=10.5)
            if r == 2:
                ax.set_xlabel("time from tone onset (ms)", fontsize=10)
    axes[2, 0].legend(frameon=False, fontsize=9.5, loc="lower left")
    wins = ", ".join(f"{k} {WIN[k][0]}-{WIN[k][1]} ms" for k in SHOW[ch])
    fig.text(0.012, 0.012,
             "Dry-electrode cued-artifact dataset (Yuan 2019, unpublished), 10 "
             "subjects (walking: 9). Tone onset at 0 ms. Standard = frequent "
             "tone (about 80%), target = rare tone (about 20%). Line = mean "
             "across subjects of the subject average, band = SEM.\n"
             f"Shaded = component windows ({wins}), set from the seated "
             "condition. Baseline -200..0 ms, no trial rejection, positive up. "
             "In the motion conditions every tone is also the movement cue.",
             fontsize=8.8, color=F.MUTED, va="bottom")
    fig.suptitle(f"Auditory ERPs at {ch} with component windows marked",
                 fontsize=13.5, x=0.012, ha="left", y=0.975)
    F.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = F.OUT_DIR / f"erp_waves_{ch}_annot.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("saved", out)


def components(acc, t):
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(len(ROWS), 4, figsize=(15, 12.5), sharey=True,
                             facecolor="white")
    fig.subplots_adjust(left=0.2, right=0.985, top=0.915, bottom=0.085,
                        hspace=0.32, wspace=0.08)
    rows = []
    for r, (ch, comp, lb, lab) in enumerate(ROWS):
        a, b, sg = WIN[comp]
        w = (t >= a) & (t <= b)
        for c, cond in enumerate(F.CONDS):
            ax = axes[r, c]
            V = np.stack([acc[(ch, cond, st, lb)][:, w].mean(1)
                          for st in F.STAGES])           # (3, n_subj)
            ax.axhline(0, color="#555555", lw=0.9)
            lo, hi = (0, YL * 1.15) if sg > 0 else (-YL * 1.05, 0)
            ax.axhspan(lo, hi, color="#e9f1e4", alpha=0.6, lw=0, zorder=0)
            Vc = np.clip(V, -YL, YL)
            for j in range(V.shape[1]):
                ax.plot([0, 1, 2], Vc[:, j], color="#cfcdc6", lw=0.8, zorder=1)
            for i in range(3):
                jit = rng.uniform(-0.07, 0.07, V.shape[1])
                inr = np.abs(V[i]) <= YL
                ax.scatter(i + jit[inr], V[i][inr], s=24, color=ST_COL[i],
                           edgecolor="white", linewidth=0.5, zorder=3)
                for x, y in zip(i + jit[~inr], V[i][~inr]):
                    ax.scatter(x, np.clip(y, -YL, YL), s=38, zorder=3,
                               marker="v" if y < 0 else "^", color=ST_COL[i],
                               edgecolor="black", linewidth=0.6)
                med = float(np.median(V[i]))
                k = int((sg * V[i] > 0).sum())
                ax.hlines(np.clip(med, -YL, YL), i - 0.26, i + 0.26,
                          color="black", lw=2.2, zorder=4)
                ax.text(i, -YL * 1.33, f"{med:.1f} µV\n{k}/{V.shape[1]}",
                        ha="center", va="center", fontsize=8.8)
                rows.append({"channel": ch, "component": comp,
                             "tone": "standard" if lb == "odd_0" else "target",
                             "condition": F.COND_LAB[cond],
                             "stage": F.LBL[F.STAGES[i]], "median_uV": med,
                             "n_expected_sign": k, "n": V.shape[1],
                             "n_off_scale": int((~inr).sum())})
            ax.set_ylim(-YL * 1.6, YL * 1.15)
            ax.set_yticks([-10, -5, 0, 5, 10])
            ax.set_xlim(-0.5, 2.5)
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(ST_LAB if r == len(ROWS) - 1 else [],
                               fontsize=9)
            ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 0:
                ax.set_title(f"{F.COND_LAB[cond]}  (n = {V.shape[1]})",
                             fontsize=12, loc="left")
            if c == 0:
                ax.set_ylabel(lab + "\n\nmean amplitude (µV)", fontsize=9.8)
    fig.suptitle("Oddball ERP components per subject, by condition and "
                 "pipeline stage", fontsize=13.5, x=0.012, ha="left", y=0.975)
    fig.text(0.012, 0.01,
             "Dry-electrode cued-artifact dataset (Yuan 2019, unpublished). "
             "Dot = one subject (mean amplitude in the window of that "
             "subject's average response), grey lines pair the stages within "
             "a subject, bar = median across subjects.\nUnder each column: "
             "median and number of subjects on the expected side (green "
             "half; the bottom row has no expected component and is counted "
             "as positive). Triangles = values beyond ±10 µV.\nWindows set "
             "from the seated condition; no trial rejection; descriptive, no "
             "test.",
             fontsize=8.6, color="#666666", va="bottom")
    out = F.OUT_DIR / "erp_components.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(F.RUN / "yuan_erp_components.csv", index=False)
    print("saved", out)


if __name__ == "__main__":
    acc, t = F.collect(["Cz", "Pz"])
    for ch in ("Cz", "Pz"):
        annotated(ch, acc, t)
    components(acc, t)
