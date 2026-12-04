# -*- coding: utf-8 -*-
"""Ground-truth comparison of online vs batch ICA on PhysioMotion.

Terms used below and in the outputs:
  M       event-to-quiet muscle-band power ratio (defined just below).
          M = 1 means the cued event is no longer visible in that band;
          lower is better.
  oracle  an upper-bound REFERENCE, not a usable method: batch ICA whose
          components to delete are chosen by looking at the hand
          annotations (greedy: delete the component that lowers M most).
          It answers one question only: does the batch decomposition
          contain the cued muscle sources at all.

Six arms from the SAME ASR stream, outcome metric M fully decomposition-free:

  M(X) = median over exclusive EMG-cue events of
         [ P_{20-45Hz}(X, annotated channels, cue window) /
           P_{20-45Hz}(X, same channels, paired quiet window) ]

Arms: IIR / ASR / batch-label / batch-p0.7 / batch-oracle / online
      (+ batch-all-delete as the degenerate deletion-space bound).
batch = extended Infomax (seed 42, max_iter 500) fit on the full ASR stage;
batch-oracle greedily deletes the component whose removal lowers M most
(ground truth visible to batch, NOT to online). Negative control: the same
metric on pure head-motion events (all arms should sit near ASR level).
Companion cost metric per arm: broadband 1-50 Hz power retention vs ASR on
all channels in the quiet windows (brain-cost proxy without ICA).

Panel-B data: the batch-oracle-cleaned stream is fed through a fresh online
pipeline (IIR+ASR+ORICA+ICLabel, calibrated on the cleaned baseline) with a
recording classifier; window labels/probs/mixings saved for event-locked
residual-flag profiles and topography fingerprints (Panel C).

One run per subject = same run as physiomotion_primary (pick_run).
Resumable: sub{S}_duel.json is the done marker. --only N / --dryrun / --agg.

Data: set PYORICA_PHYSIOMOTION_DATA (see pm_common.py).

Outputs: <results>/physiomotion_gt_duel/
    sub{S}_duel.json      per-arm M (EMG + motion), costs, oracle trace,
                          per-event ratios, event table
    sub{S}_reverse.npz    reverse-run window labels/probs/mixings
    gt_duel_summary.csv   (--agg) per-subject per-arm M table + Wilcoxon
"""
import csv
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))
sys.path.insert(0, str(Path(__file__).parent))

from run_validation import _make_mne_info  # noqa: E402
from pm_common import (  # noqa: E402
    DATA, REF_CFG, RESULTS, TopoRecordingClassifier,
    driving_channel_names)
from pyorica.config import PipelineConfig  # noqa: E402
from pyorica.pipeline.pipeline import EEGPipeline  # noqa: E402
from pyorica.pipeline.classify import _canonical_icalabel_label  # noqa: E402
from pyorica.eval.runner import run  # noqa: E402
from pyorica.eval.ica_analysis import _fit_ica, _make_raw  # noqa: E402

OUT = RESULTS / "physiomotion_gt_duel"

SUBJECTS = list(range(1, 31))
RUNS = [1, 2, 3, 4, 5, 6]
TARGET_SFREQ = 250.0
CONV_S = 480.0          # ORICA convergence transient excluded
GUARD_S = 1.0           # quiet windows keep this margin from any annotation
MIN_EVT_S = 1.0         # events shorter than this are skipped
MAX_EVT_S = 12.0        # event windows capped at this length
BAND_EMG = (20.0, 45.0)
BAND_BB = (1.0, 50.0)
MERGE_GAP_S = 0.5       # same-label rows closer than this merge into one event
THR = 0.7
ARTIFACT = {"muscle", "eye", "heart", "line_noise", "channel_noise"}
MUSCLE_CUES = {"chew", "swallow", "eyebrow", "tongue", "swallow_eyebrow",
               "tongue_eyebrow"}
MOTION_CUES = {"hor_headm", "ver_headm"}
BASE_CUES = {"close_base", "open_base"}
ARM_NAMES = ["iir", "asr", "batch_label", "batch_p07", "batch_oracle",
             "batch_alldel", "online"]


# ---------------------------------------------------------------- data access

def load_ann_rows(subj, run_i):
    """Full annotation rows incl. channel column: (chan, t0, t1, label)."""
    p = DATA / "annotations" / f"sub{subj}_run0{run_i}.csv"
    if not p.exists():
        return None
    rows = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["channel"].strip(), float(r["start_time"]),
                         float(r["stop_time"]), r["label"].strip()))
    return rows


# Default = lowest-numbered run with EDF+annotations+baseline. Three subjects
# have <3 paired exclusive EMG events in that run; for them use the earliest
# run with >=3 (checked across all 6 runs; sub-12 has 30-52 EMG
# annotations per run but nearly all overlap other-class annotations).
RUN_OVERRIDE = {5: 2, 12: 5, 16: 3}


def pick_run(subj):
    if subj in RUN_OVERRIDE:
        run_i = RUN_OVERRIDE[subj]
        edf = (DATA / f"sub-{subj}" / "eeg"
               / f"sub-{subj}_task-artifact_run-0{run_i}_eeg.edf")
        ann = load_ann_rows(subj, run_i)
        if edf.exists() and ann and any(a[3] in BASE_CUES for a in ann):
            return run_i, edf, ann
        return None, None, None
    for run_i in RUNS:
        edf = (DATA / f"sub-{subj}" / "eeg"
               / f"sub-{subj}_task-artifact_run-0{run_i}_eeg.edf")
        ann = load_ann_rows(subj, run_i)
        if edf.exists() and ann and any(a[3] in BASE_CUES for a in ann):
            return run_i, edf, ann
    return None, None, None


# ------------------------------------------------------------- event building

def ann_channels_to_idx(chan_field, ch_lower_to_idx):
    """Map an annotation channel field ('ALL' or bipolar 'Fp1-F7') to indices
    of our 24-ch montage. Returns a set (possibly empty)."""
    if chan_field.upper() == "ALL":
        return set(ch_lower_to_idx.values())
    idx = set()
    for el in chan_field.split("-"):
        k = el.strip().lower()
        if k in ch_lower_to_idx:
            idx.add(ch_lower_to_idx[k])
    return idx


def build_events(ann, ch_lower_to_idx):
    """Group rows by (label, t0, t1) pooling channels; then merge same-label
    events separated by <= MERGE_GAP_S (channel sets unioned).
    Returns list of dicts {t0, t1, label, chans(set of ch indices)}."""
    grouped = {}
    for chan, t0, t1, lab in ann:
        key = (lab, round(t0, 6), round(t1, 6))
        grouped.setdefault(key, set()).update(
            ann_channels_to_idx(chan, ch_lower_to_idx))
    evts = [{"t0": k[1], "t1": k[2], "label": k[0], "chans": v}
            for k, v in grouped.items()]
    evts.sort(key=lambda e: (e["label"], e["t0"]))
    merged = []
    for e in evts:
        if (merged and merged[-1]["label"] == e["label"]
                and e["t0"] - merged[-1]["t1"] <= MERGE_GAP_S):
            merged[-1]["t1"] = max(merged[-1]["t1"], e["t1"])
            merged[-1]["chans"] |= e["chans"]
        else:
            merged.append(dict(e, chans=set(e["chans"])))
    merged.sort(key=lambda e: e["t0"])
    return merged


def overlaps(a0, a1, b0, b1):
    return a0 < b1 and b0 < a1


def select_exclusive(events, cue_set, t_max):
    """Events of cue_set labels that overlap NO event of any other label,
    start after convergence, fit in the recording, and are long enough."""
    out = []
    for e in events:
        if e["label"] not in cue_set:
            continue
        if e["t0"] < CONV_S or e["t1"] > t_max:
            continue
        if e["t1"] - e["t0"] < MIN_EVT_S:
            continue
        if not e["chans"]:
            continue
        clash = any(o is not e and o["label"] not in cue_set
                    and overlaps(e["t0"], e["t1"], o["t0"], o["t1"])
                    for o in events)
        if not clash:
            out.append(e)
    return out


def quiet_gaps(events, t_max):
    """Annotation-free intervals in [CONV_S, t_max], GUARD_S-shrunk."""
    ivs = sorted((e["t0"], e["t1"]) for e in events)
    mg = []
    for t0, t1 in ivs:
        if mg and t0 <= mg[-1][1]:
            mg[-1][1] = max(mg[-1][1], t1)
        else:
            mg.append([t0, t1])
    gaps, cur = [], CONV_S
    for t0, t1 in mg:
        if t0 > cur:
            gaps.append((cur, t0))
        cur = max(cur, t1)
    if t_max > cur:
        gaps.append((cur, t_max))
    out = []
    for g0, g1 in gaps:
        g0, g1 = g0 + GUARD_S, g1 - GUARD_S
        if g1 > g0:
            out.append((g0, g1))
    return out


def pair_quiet(evt, gaps):
    """Nearest quiet window of the same duration as the (capped) event."""
    d = min(evt["t1"] - evt["t0"], MAX_EVT_S)
    c = 0.5 * (evt["t0"] + evt["t1"])
    best, best_dist = None, None
    for g0, g1 in gaps:
        if g1 - g0 < d:
            continue
        q0 = min(max(c - d / 2.0, g0), g1 - d)
        dist = abs((q0 + d / 2.0) - c)
        if best is None or dist < best_dist:
            best, best_dist = (q0, q0 + d), dist
    return best


# --------------------------------------------------- band-power cross-spectra

def band_cross(S, sfreq, lo, hi):
    """Welch-style cross band-power matrix of a (k x n) window.
    G[a,b] = mean over segments of sum over band bins of Re(Fa * conj(Fb)).
    Power of any linear mix m = w @ S is then w @ G @ w^T (per unit scaling,
    consistent across windows of equal length)."""
    n = S.shape[1]
    nper = int(min(n, 500))
    step = max(1, nper // 2)
    win = np.hanning(nper)
    freqs = np.fft.rfftfreq(nper, 1.0 / sfreq)
    sel = (freqs >= lo) & (freqs <= hi)
    G = np.zeros((S.shape[0], S.shape[0]))
    cnt = 0
    for s0 in range(0, n - nper + 1, step):
        seg = S[:, s0:s0 + nper]
        seg = (seg - seg.mean(axis=1, keepdims=True)) * win
        F = np.fft.rfft(seg, axis=1)[:, sel]
        G += (F @ F.conj().T).real
        cnt += 1
    return G / max(cnt, 1)


def direct_power(X, i0, i1, chans, sfreq, lo, hi):
    """Mean band power over the given channel indices of a stage array."""
    G = band_cross(X[sorted(chans), i0:i1], sfreq, lo, hi)
    return float(np.mean(np.diag(G)))


def comp_H(Srcs, A, i0, i1, chans, sfreq, lo, hi):
    """K x K matrix H with band power of reconstruction from component subset
    'keep', averaged over chans, equal to sum of H[np.ix_(keep, keep)]."""
    G = band_cross(Srcs[:, i0:i1], sfreq, lo, hi)
    Ac = A[sorted(chans), :]                       # (|C| x K)
    W = (Ac.T @ Ac) / Ac.shape[0]                  # mean of outer(A[c], A[c])
    return W * G


def M_from_H(Hc, Hq, keep_bool, eps):
    pc = np.einsum("eij,i,j->e", Hc, keep_bool, keep_bool)
    pq = np.einsum("eij,i,j->e", Hq, keep_bool, keep_bool)
    r = (np.maximum(pc, 0.0) + eps) / (np.maximum(pq, 0.0) + eps)
    return float(np.median(r)), r


def greedy_oracle(Hc, Hq, K, eps):
    """Greedily delete the component whose removal lowers M most; stop when no
    single deletion improves M (or one component left). Returns (keep_bool,
    removal order, M trajectory)."""
    keep = np.ones(K, dtype=float)
    cur, _ = M_from_H(Hc, Hq, keep, eps)
    order, traj = [], [cur]
    while keep.sum() > 1:
        best_k, best_m = None, cur
        for k in np.flatnonzero(keep > 0):
            cand = keep.copy()
            cand[k] = 0.0
            m, _ = M_from_H(Hc, Hq, cand, eps)
            if m < best_m - 1e-9:
                best_k, best_m = int(k), m
        if best_k is None:
            break
        keep[best_k] = 0.0
        cur = best_m
        order.append(best_k)
        traj.append(cur)
    return keep, order, traj


# ------------------------------------------------------------------ main work

def process_subject(subj, want_lower, cfg, dryrun=False):
    done = OUT / f"sub{subj}_duel.json"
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
    keep_ch = [ch for ch in raw.ch_names if ch.lower() in want_lower]
    if len(keep_ch) < 20:
        print(f"[sub-{subj}] only {len(keep_ch)} matching channels — skip",
              flush=True)
        return
    raw.pick(keep_ch)
    raw.resample(TARGET_SFREQ, verbose=False)
    data = raw.get_data() * 1e6
    sfreq = float(raw.info["sfreq"])
    ch_names = list(raw.ch_names)
    del raw
    gc.collect()
    ch_lower_to_idx = {n.lower(): i for i, n in enumerate(ch_names)}
    t_max = data.shape[1] / sfreq

    # ---- events, pairing (cheap; validated by --dryrun)
    events = build_events(ann, ch_lower_to_idx)
    emg = select_exclusive(events, MUSCLE_CUES, t_max)
    mot = select_exclusive(events, MOTION_CUES, t_max)
    gaps = quiet_gaps(events, t_max)

    def windows_of(evts):
        out = []
        for e in evts:
            q = pair_quiet(e, gaps)
            if q is None:
                continue
            d = min(e["t1"] - e["t0"], MAX_EVT_S)
            out.append({
                "label": e["label"], "chans": sorted(e["chans"]),
                "c0": int(e["t0"] * sfreq), "c1": int((e["t0"] + d) * sfreq),
                "q0": int(q[0] * sfreq), "q1": int(q[1] * sfreq),
                "t0": e["t0"], "dur": d,
            })
        return out

    emg_w = windows_of(emg)
    mot_w = windows_of(mot)
    print(f"[sub-{subj}r{run_i}] events: EMG {len(emg)} ({len(emg_w)} paired)"
          f", motion {len(mot)} ({len(mot_w)} paired), "
          f"quiet gaps {len(gaps)}", flush=True)
    if dryrun:
        return
    if len(emg_w) < 3:
        print(f"[sub-{subj}] <3 paired EMG events — skip", flush=True)
        return

    # ---- baselines / forward online pipeline (stages kept)
    bases = [a for a in ann if a[3] in BASE_CUES]
    calib_lo = min(a[1] for a in bases)
    calib_hi = max(a[2] for a in bases)
    ci0, ci1 = int(calib_lo * sfreq), int(calib_hi * sfreq)
    calib = data[:, ci0:ci1]

    info = _make_mne_info(ch_names, sfreq)
    clf = TopoRecordingClassifier(
        info, threshold=cfg.icalabel_threshold,
        apply_car_bandpass=cfg.icalabel_apply_car_bandpass,
        record_snapshots=True)
    pipe = EEGPipeline(n_channels=data.shape[0], sfreq=sfreq,
                       classifier=clf, verbose=True, config=cfg)
    chunk = int(getattr(cfg, "chunk_size", 1000) or 1000)
    t0 = time.monotonic()
    result = run(pipe, data, chunk_size=chunk, calibration_data=calib,
                 verbose=True, label=None)
    print(f"[sub-{subj}r{run_i}] forward pipeline "
          f"({(time.monotonic() - t0) / 60:.1f} min)", flush=True)
    X_iir, X_asr, X_onl = result.iir, result.asr, result.output
    del data, result, pipe, clf
    gc.collect()

    # ---- batch ICA on the full ASR stage + ICLabel
    t0 = time.monotonic()
    raw_asr = _make_raw(X_asr, ch_names, sfreq,
                        l_freq=cfg.iir_l_freq, h_freq=cfg.iir_h_freq)
    bica = _fit_ica(raw_asr, random_state=42, max_iter=500)
    lab_out = label_components(raw_asr, bica, method="iclabel")
    b_labels = [_canonical_icalabel_label(lb) for lb in lab_out["labels"]]
    b_probs = np.asarray(lab_out["y_pred_proba"], dtype=float)
    del raw_asr
    gc.collect()
    U = bica.unmixing_matrix_ @ bica.pca_components_      # (K x C)
    mean = bica.pca_mean_
    A = np.linalg.pinv(U)                                 # (C x K)
    Srcs = U @ (X_asr - mean[:, None])                    # (K x N)
    K = U.shape[0]
    print(f"[sub-{subj}r{run_i}] batch Infomax+ICLabel "
          f"({(time.monotonic() - t0) / 60:.1f} min); "
          f"labels: { {l: b_labels.count(l) for l in set(b_labels)} }",
          flush=True)

    # ---- per-event power machinery
    def direct_M(X, wins, lo, hi, eps):
        rs = []
        for w in wins:
            pc = direct_power(X, w["c0"], w["c1"], w["chans"], sfreq, lo, hi)
            pq = direct_power(X, w["q0"], w["q1"], w["chans"], sfreq, lo, hi)
            rs.append((max(pc, 0.0) + eps) / (max(pq, 0.0) + eps))
        return float(np.median(rs)), rs

    # eps: scale-anchored to the ASR quiet-floor in the EMG band
    asr_q = [direct_power(X_asr, w["q0"], w["q1"], w["chans"], sfreq,
                          *BAND_EMG) for w in emg_w]
    eps = 1e-6 * float(np.median(asr_q))

    t0 = time.monotonic()
    Hc_emg = np.stack([comp_H(Srcs, A, w["c0"], w["c1"], w["chans"], sfreq,
                              *BAND_EMG) for w in emg_w])
    Hq_emg = np.stack([comp_H(Srcs, A, w["q0"], w["q1"], w["chans"], sfreq,
                              *BAND_EMG) for w in emg_w])
    Hc_mot = np.stack([comp_H(Srcs, A, w["c0"], w["c1"], w["chans"], sfreq,
                              *BAND_EMG) for w in mot_w]) \
        if mot_w else np.zeros((0, K, K))
    Hq_mot = np.stack([comp_H(Srcs, A, w["q0"], w["q1"], w["chans"], sfreq,
                              *BAND_EMG) for w in mot_w]) \
        if mot_w else np.zeros((0, K, K))
    # broadband cost matrices on ALL channels over EMG quiet windows
    all_ch = list(range(len(ch_names)))
    Hq_bb = np.stack([comp_H(Srcs, A, w["q0"], w["q1"], all_ch, sfreq,
                             *BAND_BB) for w in emg_w])
    print(f"[sub-{subj}r{run_i}] cross-spectra "
          f"({time.monotonic() - t0:.0f}s)", flush=True)

    # ---- arm keep-sets
    is_art = np.array([lb in ARTIFACT for lb in b_labels])
    keep_label = (~is_art).astype(float)
    keep_p07 = (~(is_art & (b_probs >= THR))).astype(float)
    t0 = time.monotonic()
    keep_oracle, oracle_order, oracle_traj = greedy_oracle(
        Hc_emg, Hq_emg, K, eps)
    print(f"[sub-{subj}r{run_i}] oracle removed {len(oracle_order)} comps "
          f"({time.monotonic() - t0:.0f}s), M {oracle_traj[0]:.2f} -> "
          f"{oracle_traj[-1]:.2f}", flush=True)
    keep_all = np.ones(K)
    keep_none = np.zeros(K)

    # ---- M per arm (EMG + motion control) and broadband cost vs ASR
    res_M, res_rs, res_Mmot, res_cost = {}, {}, {}, {}
    asr_bb = np.array([direct_power(X_asr, w["q0"], w["q1"], all_ch, sfreq,
                                    *BAND_BB) for w in emg_w])

    for name, X in (("iir", X_iir), ("asr", X_asr), ("online", X_onl)):
        res_M[name], res_rs[name] = direct_M(X, emg_w, *BAND_EMG, eps)
        res_Mmot[name] = direct_M(X, mot_w, *BAND_EMG, eps)[0] \
            if mot_w else None
        bb = np.array([direct_power(X, w["q0"], w["q1"], all_ch, sfreq,
                                    *BAND_BB) for w in emg_w])
        res_cost[name] = float(np.median(bb / np.maximum(asr_bb, eps)))

    for name, kv in (("batch_label", keep_label), ("batch_p07", keep_p07),
                     ("batch_oracle", keep_oracle),
                     ("batch_alldel", keep_none)):
        m, rs = M_from_H(Hc_emg, Hq_emg, kv, eps)
        res_M[name], res_rs[name] = m, list(map(float, rs))
        res_Mmot[name] = M_from_H(Hc_mot, Hq_mot, kv, eps)[0] \
            if mot_w else None
        bb = np.einsum("eij,i,j->e", Hq_bb, kv, kv)
        res_cost[name] = float(np.median(
            np.maximum(bb, 0.0) / np.maximum(asr_bb, eps)))

    # persist per-event cross-spectra: enables post-hoc split-half oracle
    # (select components on half the events, evaluate on the other half)
    # without recomputing anything
    np.savez_compressed(
        OUT / f"sub{subj}_H.npz", Hc_emg=Hc_emg, Hq_emg=Hq_emg,
        Hc_mot=Hc_mot, Hq_mot=Hq_mot, Hq_bb=Hq_bb, asr_bb=asr_bb, eps=eps,
        batch_probs=b_probs,
        batch_labels=np.array(b_labels, dtype="U32"))

    # consistency: batch keep-all must reproduce the ASR arm
    m_keepall, _ = M_from_H(Hc_emg, Hq_emg, keep_all, eps)
    rel = abs(m_keepall - res_M["asr"]) / max(res_M["asr"], 1e-12)
    print(f"[sub-{subj}r{run_i}] check keep-all M {m_keepall:.4f} vs "
          f"ASR M {res_M['asr']:.4f} (rel diff {rel:.1e})", flush=True)

    # ---- Panel B: reverse online run on the batch-oracle-cleaned stream
    t0 = time.monotonic()
    X_oracle = (A[:, keep_oracle > 0] @ Srcs[keep_oracle > 0]
                + mean[:, None])
    del Srcs
    gc.collect()
    clf2 = TopoRecordingClassifier(
        info, threshold=cfg.icalabel_threshold,
        apply_car_bandpass=cfg.icalabel_apply_car_bandpass,
        record_snapshots=True)
    pipe2 = EEGPipeline(n_channels=X_oracle.shape[0], sfreq=sfreq,
                        classifier=clf2, verbose=False, config=cfg)
    run(pipe2, X_oracle, chunk_size=chunk,
        calibration_data=X_oracle[:, ci0:ci1], verbose=False, label=None)
    rev_labels = np.array([s[1] for s in clf2.snapshots], dtype="U32")
    rev_probs = np.stack([s[2] for s in clf2.snapshots])
    rev_mix = np.stack(clf2.mixings) if clf2.mixings else np.zeros((0,))
    np.savez_compressed(
        OUT / f"sub{subj}_reverse.npz", labels=rev_labels, probs=rev_probs,
        mixings=rev_mix, ch_names=np.array(ch_names, dtype="U16"),
        sfreq=sfreq, chunk_size=chunk)
    print(f"[sub-{subj}r{run_i}] reverse run "
          f"({(time.monotonic() - t0) / 60:.1f} min, "
          f"{rev_labels.shape[0]} windows)", flush=True)
    del X_oracle, X_iir, X_asr, X_onl, pipe2, clf2
    gc.collect()

    done.write_text(json.dumps({
        "run": run_i, "sfreq": sfreq, "ch_names": ch_names,
        "n_emg_events": len(emg_w), "n_motion_events": len(mot_w),
        "eps": eps,
        "M_emg": res_M, "M_motion": res_Mmot, "cost_bb_vs_asr": res_cost,
        "ratios_emg": {k: list(map(float, v)) for k, v in res_rs.items()},
        "batch_labels": b_labels, "batch_probs": b_probs.tolist(),
        "oracle_removed_order": oracle_order,
        "oracle_M_trajectory": [float(x) for x in oracle_traj],
        "keepall_vs_asr_reldiff": rel,
        "events_emg": [{k: w[k] for k in
                        ("label", "chans", "t0", "dur", "c0", "c1",
                         "q0", "q1")} for w in emg_w],
        "events_motion": [{k: w[k] for k in
                           ("label", "chans", "t0", "dur", "c0", "c1",
                            "q0", "q1")} for w in mot_w],
        "minutes": round((time.monotonic() - t_subj) / 60, 1),
    }, indent=1))
    print(f"[sub-{subj}] ALL DONE in "
          f"{(time.monotonic() - t_subj) / 60:.1f} min  |  M: " +
          "  ".join(f"{k}={res_M[k]:.2f}" for k in ARM_NAMES), flush=True)


# ----------------------------------------------------------------- aggregate

def aggregate():
    from scipy.stats import wilcoxon
    rows, Ms = [], {a: {} for a in ARM_NAMES}
    for subj in SUBJECTS:
        p = OUT / f"sub{subj}_duel.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for a in ARM_NAMES:
            Ms[a][subj] = d["M_emg"][a]
        rows.append({"subject": subj, "run": d["run"],
                     "n_emg": d["n_emg_events"],
                     **{f"M_{a}": d["M_emg"][a] for a in ARM_NAMES},
                     **{f"Mmot_{a}": d["M_motion"][a] for a in ARM_NAMES},
                     **{f"cost_{a}": d["cost_bb_vs_asr"][a]
                        for a in ARM_NAMES}})
    if not rows:
        print("no subjects done yet", flush=True)
        return
    with open(OUT / "gt_duel_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    subs = sorted(Ms["asr"])
    print(f"\n=== GT Duel, n={len(subs)} subjects ===")
    for a in ARM_NAMES:
        v = [Ms[a][s] for s in subs]
        print(f"  M({a:13s}) median {np.median(v):6.3f}  IQR "
              f"[{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]")
    pairs = [("online", "batch_oracle"), ("online", "batch_p07"),
             ("online", "asr"), ("batch_oracle", "asr"),
             ("batch_p07", "asr")]
    for a, b in pairs:
        va = [Ms[a][s] for s in subs]
        vb = [Ms[b][s] for s in subs]
        if len(subs) >= 6:
            p = wilcoxon(va, vb).pvalue
            print(f"  {a} vs {b}: paired Wilcoxon p={p:.2e}")
    print(f"written -> {OUT / 'gt_duel_summary.csv'}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--agg" in sys.argv:
        aggregate()
        return
    subjects = SUBJECTS
    if "--only" in sys.argv:
        subjects = [int(sys.argv[sys.argv.index("--only") + 1])]
    dryrun = "--dryrun" in sys.argv
    cfg = PipelineConfig.from_yaml(REF_CFG)
    want_lower = driving_channel_names()
    for subj in subjects:
        try:
            process_subject(subj, want_lower, cfg, dryrun=dryrun)
        except Exception:
            print(f"[sub-{subj}] FAILED:\n{traceback.format_exc()}",
                  flush=True)
        gc.collect()
    if not dryrun:
        aggregate()


if __name__ == "__main__":
    main()
