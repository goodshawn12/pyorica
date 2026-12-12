# -*- coding: utf-8 -*-
"""Yuan 2019 MOTION recording, oddball ERPs: grand-average response to
standard and to target tones, by condition (columns) and pipeline stage (rows),
at one channel.

No pipeline rerun: reads <results>/yuan2019_primary_first120/{subj}_stages.npz
(written by yuan2019_primary.py). Tone onsets are placed with the recorded EEG
time stamps (see marker_samples), not with the nominal sampling rate. Epochs
-200..800 ms around tone onset, baseline -200..0 ms, no trial rejection;
subject average per tone type, then mean +- SEM across subjects. s08 walk
excluded. Positive is plotted upward. All stages include the pipeline's causal
1-50 Hz IIR band-pass, so latencies carry its group delay.

The markers are odd_0 (80% of tones) and odd_1 (20%); they are called
"standard" and "target" here from that ratio only. In the motion blocks every
tone is also the movement cue.

Data: set PYORICA_YUAN2019_DATA (see yuan2019_qc.py). The dataset is
unpublished and not part of this repository.
Output: <results>/yuan2019_figures/erp_waves_{ch}.png (+ _PAPER.png)
Usage: python benchmarks/analysis/yuan2019/yuan2019_erp_waves_fig.py [Pz|Cz ...]
       (default: Pz Cz)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from yuan2019_qc import RESULTS, SUBJECTS, blocks, load  # noqa: E402

RUN = RESULTS / "yuan2019_primary_first120"
OUT_DIR = RESULTS / "yuan2019_figures"
CONDS = ["odd", "shh", "shv", "wlk"]
COND_LAB = {"odd": "sitting", "shh": "head shake", "shv": "head nod",
            "wlk": "walking"}
SOA = {"odd": 1.0, "shh": 1.0, "shv": 1.0, "wlk": 0.667}
STAGES = ["iir", "asr", "output"]
LBL = {"iir": "IIR only", "asr": "ASR", "output": "ASR+ORICA+ICLabel"}
C_STD, C_TGT = "#898781", "#d1495b"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
T_PRE, T_POST = 0.2, 0.8
YL = 8.0


def marker_samples(subj, sf):
    """Sample index (at rate sf) of every marker, from the EEG time stamps.

    The amplifier runs at about 500.02 Hz, not the nominal 500 Hz, so
    round(t * sf) drifts by up to 60 ms over the 21-min recording. The index is
    therefore read off the recorded time stamps. Cached next to the stage
    files (same order as marker_t in {subj}_stages.npz)."""
    f = RUN / f"{subj}_marker_samples.npy"
    if f.exists():
        return np.load(f)
    d = load(subj, "motion")
    ts = d["ts"] - d["ts"][0]
    mt = np.array([m[0] for m in d["markers"]])
    i_raw = np.interp(mt, ts, np.arange(len(ts)))
    idx = np.round(i_raw * sf / d["sfreq"]).astype(int)
    np.save(f, idx)
    return idx


def collect(chs):
    """-> {(ch, cond, stage, type): array (n_subj, n_samp)}, t axis (ms)."""
    acc, t_ax = {}, None
    for subj in SUBJECTS:
        st = np.load(RUN / f"{subj}_stages.npz")
        sf = float(st["sfreq"])
        names = list(st["ch_names"])
        mt, ml = st["marker_t"], st["marker_label"]
        blks = [b for b in blocks(list(zip(mt.tolist(), ml.tolist())))
                if b[0] in CONDS and np.isfinite(b[2])]
        pre, post = int(T_PRE * sf), int(T_POST * sf)
        t_ax = np.arange(-pre, post) / sf * 1000
        n = st["iir"].shape[1]
        ms = marker_samples(subj, sf)
        assert len(ms) == len(mt), f"{subj}: marker count mismatch"
        ev = {}
        for t, lb, i in zip(mt, ml, ms):
            if lb not in ("odd_0", "odd_1"):
                continue
            cond = next((nm for nm, a, b in blks if a <= t < b), None)
            i = int(i)
            if cond is None or i - pre < 0 or i + post >= n:
                continue
            if subj == "s08" and cond == "wlk":
                continue
            ev.setdefault((cond, lb), []).append(i)
        for stage in STAGES:
            X = st[stage]
            for ch in chs:
                x = X[names.index(ch)].astype(float)
                for (cond, lb), idx in ev.items():
                    e = np.stack([x[i - pre:i + post] for i in idx])
                    e = e - e[:, :pre].mean(axis=1, keepdims=True)
                    acc.setdefault((ch, cond, stage, lb), []).append(e.mean(0))
    return {k: np.array(v) for k, v in acc.items()}, t_ax


def draw(ch, acc, t):
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 9.6), facecolor="white",
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.115,
                        hspace=0.2, wspace=0.08)
    for r, stage in enumerate(STAGES):
        for c, cond in enumerate(CONDS):
            ax = axes[r, c]
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)))
            if SOA[cond] * 1000 < 800:
                ax.axvline(SOA[cond] * 1000, color=MUTED, lw=0.8,
                           ls=(0, (1, 2)))
                if r == 0:
                    ax.text(SOA[cond] * 1000 - 8, YL * 0.93, "next tone",
                            fontsize=8, color=MUTED, ha="right", va="top")
            clipped = False
            for lb, col, name in (("odd_0", C_STD, "standard"),
                                  ("odd_1", C_TGT, "target")):
                W = acc[(ch, cond, stage, lb)]
                m = W.mean(0)
                se = W.std(0, ddof=1) / np.sqrt(len(W))
                clipped |= bool((np.abs(m) > YL).any())
                ax.fill_between(t, np.clip(m - se, -YL, YL),
                                np.clip(m + se, -YL, YL), color=col,
                                alpha=0.18, lw=0)
                ax.plot(t, np.clip(m, -YL, YL), color=col, lw=1.9,
                        label=name)
            if clipped:
                ax.text(0.98, 0.04, "exceeds axis range", fontsize=8.5,
                        color=MUTED, ha="right", transform=ax.transAxes)
            ax.set_xlim(-200, 800)
            ax.set_ylim(-YL, YL)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(MUTED)
            ax.yaxis.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK, labelsize=9.5)
            if r == 0:
                n = len(acc[(ch, cond, stage, "odd_1")])
                ax.set_title(f"{COND_LAB[cond]}  (n = {n})", fontsize=12,
                             color=INK, loc="left", pad=6)
            if c == 0:
                ax.set_ylabel(f"{LBL[stage]}\n\n{ch} (µV)", fontsize=10.5,
                              color=INK)
            if r == 2:
                ax.set_xlabel("time from tone onset (ms)", fontsize=10,
                              color=INK)
    axes[0, 0].legend(frameon=False, fontsize=10, loc="upper left")
    note = ("Dry-electrode cued-artifact dataset (Yuan 2019, unpublished), "
            "10 subjects (walking: 9); reference configuration, calibration = "
            "first 120 s. Line = mean across subjects of the subject-average "
            "response, band = SEM. Baseline -200..0 ms, no trial rejection,\n"
            "positive up. Per subject 36 / 24 / 24 / 48 target and about 4x as "
            "many standard trials (sitting / shake / nod / walk). All stages "
            "include the pipeline's 1-50 Hz band-pass. Tones every 1 s "
            "(walking: 0.67 s, dotted line = next tone).")
    fig.text(0.012, 0.012, note, fontsize=8.8, color=MUTED, va="bottom")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"erp_waves_{ch}.png"
    fig.savefig(out.with_name(out.stem + "_PAPER.png"), dpi=150,
                facecolor="white")
    fig.suptitle(f"Auditory ERPs at {ch}: response to standard and to target "
                 "tones, by condition and pipeline stage", fontsize=13.5,
                 color=INK, x=0.012, ha="left", y=0.975)
    fig.savefig(out, dpi=150, facecolor="white")
    print("saved", out)


def main():
    chs = [a for a in sys.argv[1:] if not a.startswith("-")] or ["Pz", "Cz"]
    acc, t = collect(chs)
    for ch in chs:
        draw(ch, acc, t)
        for cond in CONDS:           # peak read-out on the cleaned stage
            for lb in ("odd_0", "odd_1"):
                m = acc[(ch, cond, "output", lb)].mean(0)
                w = (t >= 50) & (t <= 500)
                print(f"  {ch} {cond} {lb} full: min {m[w].min():5.1f} uV @ "
                      f"{t[w][m[w].argmin()]:.0f} ms, max {m[w].max():5.1f} uV"
                      f" @ {t[w][m[w].argmax()]:.0f} ms")


if __name__ == "__main__":
    main()
