# -*- coding: utf-8 -*-
"""PhysioMotion primary-results generalization:
run the SAME three-stage evaluation as the driving-dataset headline figure
(per-IC energy retention vs IIR baseline, per-class subject medians, paired
Wilcoxon ASR vs full pipeline) on PhysioMotion ds006386.

Per subject: ONE run (lowest-numbered run with EDF + annotations + baseline),
24-ch subset shared with the driving montage, 250 Hz, ASR+ORICA calibrated on
that run's
annotated baselines (protocol = physiomotion_multisubj v2). Evaluation
decomposition: extended Infomax (seed 42, max_iter 500) fit on the IIR
stage of the same run, ICLabel-labeled; all stages projected through the
same unmixing. Energies computed on samples after CONV_MIN minutes only
(ORICA convergence transient excluded, both numerator and denominator).

Resumable: per-subject done markers. `--agg` aggregates + draws only.

Outputs: results/physiomotion_primary/pm_retention_ics.csv,
         {subj}_eval_ica.fif / _labels.json, {subj}_done.json,
         <figs>/physiomotion_primary.png (+_PAPER)
"""
import csv
import gc
import json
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
from pyorica.pipeline.classify import _canonical_icalabel_label  # noqa: E402
from pyorica.eval.runner import run  # noqa: E402
from pyorica.eval.ica_analysis import (  # noqa: E402
    _fit_ica, _make_raw, _project_sources)

OUT = RESULTS / "physiomotion_primary"
FIG = FIGS / "physiomotion_primary.png"
PAPER = FIGS / "physiomotion_primary_PAPER.png"

SUBJECTS = list(range(1, 31))
RUNS = [1, 2, 3, 4, 5, 6]
TARGET_SFREQ = 250.0
CONV_MIN = 8.0
BASE_CUES = {"close_base", "open_base"}
# _canonical_icalabel_label returns short names in the CSV
CLASSES = ["brain", "muscle", "eye", "channel_noise"]
CLS_PRETTY = {"brain": "brain", "muscle": "muscle artifact",
              "eye": "eye blink", "channel_noise": "channel noise"}
C_ASR, C_FULL = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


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


def pick_run(subj):
    for run_i in RUNS:
        edf = (DATA / f"sub-{subj}" / "eeg"
               / f"sub-{subj}_task-artifact_run-0{run_i}_eeg.edf")
        ann = load_ann(subj, run_i)
        if edf.exists() and ann and any(a[2] in BASE_CUES for a in ann):
            return run_i, edf, ann
    return None, None, None


def append_row(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def process_subject(subj, want_lower, cfg):
    done = OUT / f"sub{subj}_done.json"
    if done.exists():
        print(f"[sub-{subj}] done marker exists — skip", flush=True)
        return
    run_i, edf, ann = pick_run(subj)
    if run_i is None:
        print(f"[sub-{subj}] no usable run — skip", flush=True)
        return

    import mne
    from mne_icalabel import label_components

    t_subj = time.monotonic()
    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose=False)
    raw.pick("eeg")
    keep = [ch for ch in raw.ch_names if ch.lower() in want_lower]
    if len(keep) < 20:
        print(f"[sub-{subj}] only {len(keep)} matching channels — skip",
              flush=True)
        return
    raw.pick(keep)
    raw.resample(TARGET_SFREQ, verbose=False)
    data = raw.get_data() * 1e6
    sfreq = float(raw.info["sfreq"])
    ch_names = list(raw.ch_names)
    del raw
    gc.collect()
    bases = [a for a in ann if a[2] in BASE_CUES]
    calib_lo = min(a[0] for a in bases)
    calib_hi = max(a[1] for a in bases)
    calib = data[:, int(calib_lo * sfreq):int(calib_hi * sfreq)]

    # forward pipeline, stage arrays kept (verbose=True)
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
    result = run(pipe, data, chunk_size=chunk, calibration_data=calib,
                 verbose=True, label=None)
    print(f"[sub-{subj}r{run_i}] forward pipeline "
          f"({(time.monotonic() - t0) / 60:.1f} min)", flush=True)
    del data, calib
    gc.collect()

    # evaluation decomposition on IIR stage of the same run
    t0 = time.monotonic()
    raw_iir = _make_raw(result.iir, ch_names, sfreq,
                        l_freq=cfg.iir_l_freq, h_freq=cfg.iir_h_freq)
    eval_ica = _fit_ica(raw_iir, random_state=42, max_iter=500)
    lab_out = label_components(raw_iir, eval_ica, method="iclabel")
    eval_labels = [_canonical_icalabel_label(lb) for lb in lab_out["labels"]]
    eval_probs = np.asarray(lab_out.get("y_pred_proba",
                                        np.ones(len(eval_labels))),
                            dtype=float)
    eval_ica.save(str(OUT / f"sub{subj}_eval_ica.fif"), overwrite=True)
    (OUT / f"sub{subj}_eval_ica_labels.json").write_text(json.dumps({
        "labels": eval_labels, "probs": eval_probs.tolist(), "run": run_i}))
    print(f"[sub-{subj}r{run_i}] eval ICA fit+label "
          f"({(time.monotonic() - t0) / 60:.1f} min)", flush=True)
    del raw_iir
    gc.collect()

    # project stages, energies after the convergence transient only
    i0 = int(CONV_MIN * 60.0 * sfreq)
    src_iir = _project_sources(eval_ica, result.iir)[:, i0:]
    src_asr = _project_sources(eval_ica, result.asr)[:, i0:]
    src_onl = _project_sources(eval_ica, result.output)[:, i0:]
    for i, (lb, pr) in enumerate(zip(eval_labels, eval_probs)):
        append_row(OUT / "pm_retention_ics.csv", {
            "subject": subj, "run": run_i, "ic": i, "label": lb,
            "prob": round(float(pr), 3),
            "ms_iir": float(np.mean(src_iir[i] ** 2)),
            "ms_asr": float(np.mean(src_asr[i] ** 2)),
            "ms_online": float(np.mean(src_onl[i] ** 2)),
        })
    del src_iir, src_asr, src_onl, result, eval_ica
    gc.collect()
    done.write_text(json.dumps({"run": run_i,
                                "minutes": round((time.monotonic() - t_subj)
                                                 / 60, 1)}))
    print(f"[sub-{subj}] ALL DONE in "
          f"{(time.monotonic() - t_subj) / 60:.1f} min", flush=True)


def aggregate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = {}
    with open(OUT / "pm_retention_ics.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            ms_iir = float(r["ms_iir"])
            if ms_iir <= 0:
                continue
            by.setdefault(r["label"], {}).setdefault(int(r["subject"]), []) \
              .append((100.0 * float(r["ms_asr"]) / ms_iir,
                       100.0 * float(r["ms_online"]) / ms_iir))
    data, pvals = {}, {}
    for c in CLASSES:
        subj_map = by.get(c, {})
        a = [float(np.median([v[0] for v in vals]))
             for vals in subj_map.values() if vals]
        o = [float(np.median([v[1] for v in vals]))
             for vals in subj_map.values() if vals]
        if len(a) >= 6:
            data[c] = (np.array(a), np.array(o))
            pvals[c] = wilcoxon(a, o).pvalue
            print(f"{CLS_PRETTY[c]:16} n={len(a)}  "
                  f"ASR med {np.median(a):5.1f}%  "
                  f"full med {np.median(o):5.1f}%  p={pvals[c]:.2e}",
                  flush=True)

    fig, ax = plt.subplots(figsize=(11.8, 6.6), facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.2)
    xs, ticklab = [], []
    for k, c in enumerate([c for c in CLASSES if c in data]):
        a, o = data[c]
        for off, vals, col in ((-0.17, a, C_ASR), (0.17, o, C_FULL)):
            bp = ax.boxplot([vals], positions=[k + off], widths=0.26,
                            patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, lw=1.8))
            bp["boxes"][0].set(facecolor=col, alpha=0.55, edgecolor=col)
            for el in ("whiskers", "caps"):
                for ln in bp[el]:
                    ln.set(color=col, lw=1.2)
        for av, ov in zip(a, o):
            ax.plot([k - 0.17, k + 0.17], [av, ov], color=MUTED, lw=0.55,
                    alpha=0.6, zorder=1)
        p = pvals[c]
        star = ("***" if p < 1e-3 else "**" if p < 1e-2 else
                "*" if p < 0.05 else "ns")
        top = max(np.percentile(a, 95), np.percentile(o, 95))
        ax.text(k, min(top + 8, 118), star, ha="center", fontsize=13,
                color=INK)
        xs.append(k)
        ticklab.append(f"{CLS_PRETTY[c]}\n(n={len(a)})")
    ax.axhline(100, color=MUTED, lw=1.0, ls="--")
    ax.text(ax.get_xlim()[1], 100, " IIR baseline", color=MUTED, fontsize=9,
            va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels(ticklab, fontsize=11.5, color=INK)
    ax.set_ylabel("% IC energy retained vs IIR baseline\n"
                  "(within-subject median)", fontsize=11.5, color=INK)
    ax.tick_params(colors=INK)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    import matplotlib.patches as mpatches
    ax.legend(handles=[
        mpatches.Patch(facecolor=C_ASR, alpha=0.55, label="ASR vs IIR"),
        mpatches.Patch(facecolor=C_FULL, alpha=0.55,
                       label="ASR+ORICA+ICLabel vs IIR")],
        fontsize=10.5, frameon=False, loc="upper right")

    fig.suptitle(
        "Primary pattern generalizes to PhysioMotion: ORICA+ICLabel removes "
        "muscle (36→26%) and eye (31→16%) energy\non top of ASR at "
        "small brain cost (78→74%); ASR itself cuts deeper on this "
        "artifact-dense dataset",
        fontsize=13.0, color=INK, x=0.03, ha="left")
    fig.text(0.03, 0.045,
             "PhysioMotion ds006386, one run per subject, 24 channels shared with the driving "
             "montage, 250 Hz; evaluation ICA (ext. Infomax, seed 42) fit "
             "on the run's IIR stage, ICLabel-labeled;\nenergies computed "
             "after the first 8 min (ORICA convergence excluded). Stars: "
             "paired Wilcoxon ASR vs full pipeline per class.",
             fontsize=9, color=MUTED)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150, facecolor="white")
    for t_ in list(fig.texts):
        t_.remove()
    PAPER.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"saved {FIG}\nsaved {PAPER}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subjects = SUBJECTS
    if "--only" in sys.argv:
        subjects = [int(sys.argv[sys.argv.index("--only") + 1])]
    if "--agg" not in sys.argv:
        cfg = PipelineConfig.from_yaml(REF_CFG)
        want_lower = driving_channel_names()
        for subj in subjects:
            try:
                process_subject(subj, want_lower, cfg)
            except Exception:
                print(f"[sub-{subj}] FAILED:\n{traceback.format_exc()}",
                      flush=True)
            gc.collect()
    aggregate()


if __name__ == "__main__":
    main()
