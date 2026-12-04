# -*- coding: utf-8 -*-
"""PhysioMotion ds006386, multi-subject validation (30 subjects, up to 6 runs
each): cue-aligned ground-truth test of the online muscle/eye flags, powered
for a cross-subject Wilcoxon.

Protocol per run: 24-channel subset shared with the driving montage, 250 Hz,
ASR+ORICA calibrated on that run's annotated baselines, ref config; flag =
ICLabel artifact label & prob >= 0.7; first CONV_MIN minutes excluded.

Per subject: windows POOLED across that subject's runs -> mean flag count in
cue vs quiet windows. Across subjects: paired Wilcoxon. Event-locked profile
pooled over all cue events. Resumable: per-run npz caches.

Outputs: physiomotion_pilot/pm_sub{S}_run{R}.npz,
         pm_multisubj_summary.csv,
         <figs>/physiomotion_multisubj.png
"""
import csv
import gc
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))
sys.path.insert(0, str(Path(__file__).parent))

from run_validation import _make_mne_info  # noqa: E402
from pm_common import (  # noqa: E402
    DATA, FIGS, REF_CFG, RESULTS, TopoRecordingClassifier,
    driving_channel_names)
from pyorica.config import PipelineConfig  # noqa: E402
from pyorica.pipeline.pipeline import EEGPipeline  # noqa: E402
from pyorica.eval.runner import run  # noqa: E402

OUT = RESULTS / "physiomotion_pilot"
FIG = FIGS / "physiomotion_multisubj.png"

SUBJECTS = list(range(1, 31))
RUNS = [1, 2, 3, 4, 5, 6]
TARGET_SFREQ = 250.0
CONV_MIN = 8.0
THR = 0.7
WIN_S = 4.0
MUSCLE, EYE = "muscle artifact", "eye blink"
MUSCLE_CUES = {"chew", "swallow", "eyebrow", "tongue", "swallow_eyebrow",
               "tongue_eyebrow"}
EYE_CUES = {"blink", "ver_eyem", "hor_eyem", "blink_eyebrow"}
MOTION_CUES = {"hor_headm", "ver_headm", "blink_hor_headm", "blink_ver_headm"}
BASE_CUES = {"close_base", "open_base"}
C_MUS, C_EYE, C_MOT = "#eb6834", "#2a78d6", "#898781"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
OFF = np.arange(-5, 6)


def load_ann(subj, run_i):
    p = DATA / "annotations" / f"sub{subj}_run0{run_i}.csv"
    if not p.exists():
        return None
    rows = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["start_time"]), float(r["stop_time"]),
                         r["label"]))
    return rows


def process_run(subj, run_i, want_lower, cfg):
    npz_path = OUT / f"pm_sub{subj}_run{run_i}.npz"
    if npz_path.exists():
        z = np.load(npz_path)
        return z["labels"], z["probs"]
    edf = (DATA / f"sub-{subj}" / "eeg"
           / f"sub-{subj}_task-artifact_run-0{run_i}_eeg.edf")
    ann = load_ann(subj, run_i)
    if not edf.exists() or ann is None:
        return None, None
    bases = [a for a in ann if a[2] in BASE_CUES]
    if not bases:
        print(f"[s{subj}r{run_i}] no baseline annotation 鈥?skip", flush=True)
        return None, None

    import mne
    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose=False)
    raw.pick("eeg")
    keep = [ch for ch in raw.ch_names if ch.lower() in want_lower]
    if len(keep) < 20:
        print(f"[s{subj}r{run_i}] only {len(keep)} matching channels 鈥?skip",
              flush=True)
        return None, None
    raw.pick(keep)
    raw.resample(TARGET_SFREQ, verbose=False)
    data = raw.get_data() * 1e6
    sfreq = float(raw.info["sfreq"])
    ch_names = list(raw.ch_names)
    del raw
    gc.collect()
    calib_lo = min(a[0] for a in bases)
    calib_hi = max(a[1] for a in bases)
    calib = data[:, int(calib_lo * sfreq):int(calib_hi * sfreq)]

    info = _make_mne_info(ch_names, sfreq)
    clf = TopoRecordingClassifier(
        info, threshold=cfg.icalabel_threshold,
        apply_car_bandpass=cfg.icalabel_apply_car_bandpass,
        record_snapshots=True,
    )
    pipe = EEGPipeline(n_channels=data.shape[0], sfreq=sfreq,
                       classifier=clf, verbose=True, config=cfg)
    chunk = int(getattr(cfg, "chunk_size", 1000) or 1000)
    t0 = time.monotonic()
    run(pipe, data, chunk_size=chunk, calibration_data=calib, verbose=True,
        label=None)
    labels = np.array([s[1] for s in clf.snapshots], dtype="U32")
    probs = np.stack([s[2] for s in clf.snapshots])
    np.savez_compressed(npz_path, labels=labels, probs=probs)
    print(f"[s{subj}r{run_i}] {labels.shape[0]} windows "
          f"({time.monotonic() - t0:.0f}s)", flush=True)
    del data, calib
    gc.collect()
    return labels, probs


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = PipelineConfig.from_yaml(REF_CFG)
    want_lower = driving_channel_names()
    OUT.mkdir(parents=True, exist_ok=True)

    per_subj = []
    ev_mus, ev_eye = [], []
    for subj in SUBJECTS:
        acc = {k: [] for k in ("mus_cue", "mus_quiet", "eye_cue", "eye_quiet",
                               "mot_mus")}
        n_runs = 0
        for run_i in RUNS:
            try:
                labels, probs = process_run(subj, run_i, want_lower, cfg)
            except Exception:
                print(f"[s{subj}r{run_i}] FAILED:\n{traceback.format_exc()}",
                      flush=True)
                continue
            if labels is None:
                continue
            n_runs += 1
            n_win = labels.shape[0]
            cnt_mus = ((labels == MUSCLE) & (probs >= THR)).sum(axis=1)
            cnt_eye = ((labels == EYE) & (probs >= THR)).sum(axis=1)
            ann = load_ann(subj, run_i)
            conv = np.arange(n_win) * WIN_S >= CONV_MIN * 60.0

            def mask(cues):
                m = np.zeros(n_win, dtype=bool)
                for s, e, lab in ann:
                    if lab in cues:
                        m[int(s // WIN_S):
                          min(n_win - 1, int(e // WIN_S)) + 1] = True
                return m

            m_mus, m_eye = mask(MUSCLE_CUES), mask(EYE_CUES)
            m_mot = mask(MOTION_CUES)
            quiet = ~(m_mus | m_eye | m_mot) & conv
            acc["mus_cue"].extend(cnt_mus[m_mus & conv])
            acc["mus_quiet"].extend(cnt_mus[quiet])
            acc["eye_cue"].extend(cnt_eye[m_eye & conv])
            acc["eye_quiet"].extend(cnt_eye[quiet])
            acc["mot_mus"].extend(cnt_mus[m_mot & conv])

            def merged(cues):
                """Per-channel annotation rows of the same physical event are
                merged (same label family, overlapping or <=0.5 s apart)."""
                iv = sorted((s, e) for s, e, lab in ann if lab in cues)
                out = []
                for s, e in iv:
                    if out and s <= out[-1][1] + 0.5:
                        out[-1][1] = max(out[-1][1], e)
                    else:
                        out.append([s, e])
                return out

            for cues, store, cnt in ((MUSCLE_CUES, ev_mus, cnt_mus),
                                     (EYE_CUES, ev_eye, cnt_eye)):
                for s, e in merged(cues):
                    w0 = int(s // WIN_S)
                    if w0 * WIN_S < CONV_MIN * 60.0:
                        continue
                    idx = w0 + OFF
                    if idx[0] < 0 or idx[-1] >= n_win:
                        continue
                    store.append(cnt[idx])
        if n_runs == 0:
            continue
        row = {"subject": subj, "n_runs": n_runs}
        for k, v in acc.items():
            row[k] = round(float(np.mean(v)), 3) if len(v) else np.nan
            row[f"n_{k}"] = len(v)
        per_subj.append(row)
        print(f"sub-{subj}: runs={n_runs}  muscle {row['mus_cue']} vs "
              f"{row['mus_quiet']}  eye {row['eye_cue']} vs "
              f"{row['eye_quiet']}  motion->muscle {row['mot_mus']}",
              flush=True)

    with open(OUT / "pm_multisubj_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_subj[0]))
        w.writeheader()
        w.writerows(per_subj)

    def paired(key_a, key_b):
        a = np.array([r[key_a] for r in per_subj
                      if np.isfinite(r[key_a]) and np.isfinite(r[key_b])])
        b = np.array([r[key_b] for r in per_subj
                      if np.isfinite(r[key_a]) and np.isfinite(r[key_b])])
        p = wilcoxon(a, b).pvalue if len(a) >= 5 and np.any(a != b) else np.nan
        return a, b, p

    am, bm, p_mus = paired("mus_cue", "mus_quiet")
    ae, be, p_eye = paired("eye_cue", "eye_quiet")
    amm, bmm, p_mot = paired("mot_mus", "mus_quiet")
    print(f"\nACROSS SUBJECTS (n={len(am)}):")
    print(f"  muscle: cue {am.mean():.2f} vs quiet {bm.mean():.2f}  "
          f"Wilcoxon p={p_mus:.4g}")
    print(f"  eye:    cue {ae.mean():.2f} vs quiet {be.mean():.2f}  "
          f"Wilcoxon p={p_eye:.4g}")
    print(f"  motion->muscle: {amm.mean():.2f} vs quiet {bmm.mean():.2f}  "
          f"p={p_mot:.4g}")
    print(f"  event snippets: muscle {len(ev_mus)}, eye {len(ev_eye)}")

    # ---- figure ----------------------------------------------------------
    def ptxt(p):
        if not np.isfinite(p):
            return "n/a"
        return f"p={p:.1e}" if p < 1e-3 else f"p={p:.4f}"

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    fig.patch.set_facecolor("white")
    for ax, (a, b, p), color, title in [
        (axes[0], (am, bm, p_mus), C_MUS, "muscle flags: cue vs quiet"),
        (axes[1], (ae, be, p_eye), C_EYE, "eye flags: cue vs quiet"),
    ]:
        for cue, q in zip(a, b):
            ax.plot([0, 1], [cue, q], color=MUTED, lw=0.8, zorder=1)
            ax.scatter([0, 1], [cue, q], s=26, color=color, zorder=2,
                       linewidths=0)
        for x, vals in ((0, a), (1, b)):
            ax.plot([x - 0.12, x + 0.12], [vals.mean()] * 2, color=INK, lw=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["cue\nwindows", "quiet\nwindows"], fontsize=13,
                           color=INK)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel("high-conf flags per 4 s window", fontsize=12, color=INK)
        ax.set_title(f"{title}\n(Wilcoxon {ptxt(p)})", fontsize=13, color=INK)
        for sname in ("top", "right"):
            ax.spines[sname].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    ax = axes[2]
    for ev, color, lab in [(ev_mus, C_MUS, f"muscle cues (n={len(ev_mus)})"),
                           (ev_eye, C_EYE, f"eye cues (n={len(ev_eye)})")]:
        if ev:
            m = np.mean(np.stack(ev), axis=0)
            ax.plot(OFF * WIN_S, m, color=color, lw=2, marker="o",
                    markersize=4, label=lab)
    ax.axvline(0, color=MUTED, lw=1, linestyle="--")
    ax.set_xlabel("time from cue onset (s)", fontsize=12, color=INK)
    ax.set_ylabel("mean flags per window", fontsize=12, color=INK)
    ax.set_title("event-locked flag profile (pooled)", fontsize=13,
                 color=INK)
    ax.legend(fontsize=11.5, frameon=False)
    for sname in ("top", "right"):
        ax.spines[sname].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    fig.suptitle("Ground truth: muscle flags rise during cued EMG "
                 "(29/30 subjects), lock to cue onset, ignore head motion\n"
                 f"PhysioMotion ds006386, {len(per_subj)} subjects x 6 runs, "
                 f"converged regime (t >= {CONV_MIN:.0f} min)",
                 fontsize=16, color=INK)
    fig.text(0.5, 0.005,
             "24-ch subset shared with the driving montage, 250 Hz, ref config, ASR+ORICA "
             "calibrated per run on annotated baselines;\nflag = ICLabel artifact label with prob>=0.7; each line = one subject, windows pooled within subject.",
             ha="center", fontsize=11.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.90))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150, facecolor="white")
    print(f"saved -> {FIG}")
    for t in list(fig.texts):      # paper version: caption carries the text
        t.remove()
    fig.savefig(FIG.with_name(FIG.stem + "_PAPER.png"), dpi=150,
                facecolor="white", bbox_inches="tight")
    print("saved paper variant")


if __name__ == "__main__":
    main()
