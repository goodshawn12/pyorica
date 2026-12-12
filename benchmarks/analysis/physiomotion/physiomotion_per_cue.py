# -*- coding: utf-8 -*-
"""PhysioMotion per-cue split: does each individual
cued action raise the online high-confidence MUSCLE flag count?

Cache-only: reads pm_sub{S}_run{R}.npz (window labels/probs) written by
physiomotion_multisubj.py; never runs the pipeline. Masks are recomputed
per individual cue label, EXCLUSIVE (window overlaps this cue and no other
non-baseline cue), conv-gated (first CONV_MIN minutes excluded); quiet =
no cue at all (same as main figure). Per subject: mean flags in cue vs
quiet windows; across subjects: paired Wilcoxon + Holm over cues.
Event-locked profiles use merged physical events per cue label.

Outputs:
  physiomotion_pilot/pm_per_cue_stats.csv
  <figs>/physiomotion_per_cue.png (+_PAPER)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from pm_common import DATA, FIGS, RESULTS  # noqa: E402

OUT = RESULTS / "physiomotion_pilot"
FIG = FIGS / "physiomotion_per_cue.png"
PAPER = FIGS / "physiomotion_per_cue_PAPER.png"

SUBJECTS = list(range(1, 31))
RUNS = [1, 2, 3, 4, 5, 6]
CONV_MIN = 8.0
THR = 0.7
WIN_S = 4.0
MUSCLE = "muscle artifact"
BASE_CUES = {"close_base", "open_base"}

# (label, pretty, family)  family: mus / eye / mot
CUES = [
    ("chew", "chew", "mus"),
    ("tongue", "tongue", "mus"),
    ("swallow", "swallow", "mus"),
    ("eyebrow", "eyebrow raise", "mus"),
    ("tongue_eyebrow", "tongue+eyebrow", "mus"),
    ("swallow_eyebrow", "swallow+eyebrow", "mus"),
    ("blink_eyebrow", "blink+eyebrow", "eye"),
    ("hor_headm", "horiz. head move", "mot"),
    ("ver_headm", "vert. head move", "mot"),
    ("blink_hor_headm", "blink+horiz. head", "mot"),
    ("blink_ver_headm", "blink+vert. head", "mot"),
]
ALL_CUE_LABELS = {c[0] for c in CUES}
FAM_COLOR = {"mus": "#eb6834", "eye": "#2a78d6", "mot": "#898781"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
OFF = np.arange(-5, 6)
MIN_WIN = 3  # per-subject minimum cue windows to enter the pair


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


def win_mask(ann, label_set, n_win):
    m = np.zeros(n_win, dtype=bool)
    for s, e, lab in ann:
        if lab in label_set:
            m[int(s // WIN_S): min(n_win - 1, int(e // WIN_S)) + 1] = True
    return m


def merged(ann, label):
    iv = sorted((s, e) for s, e, lab in ann if lab == label)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1] + 0.5:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    mx = 0.0
    for rank, i in enumerate(order):
        mx = max(mx, ps[i] * (len(ps) - rank))
        adj[i] = min(1.0, mx)
    return adj


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # per-subject accumulators: cue -> {subj: [counts...]}, quiet per subj
    cue_acc = {c[0]: {} for c in CUES}
    quiet_acc = {}
    ev_acc = {c[0]: [] for c in CUES}

    for subj in SUBJECTS:
        for run_i in RUNS:
            npz = OUT / f"pm_sub{subj}_run{run_i}.npz"
            ann = load_ann(subj, run_i)
            if not npz.exists() or ann is None:
                continue
            z = np.load(npz)
            labels, probs = z["labels"], z["probs"]
            n_win = labels.shape[0]
            cnt = ((labels == MUSCLE) & (probs >= THR)).sum(axis=1)
            conv = np.arange(n_win) * WIN_S >= CONV_MIN * 60.0

            m_any = win_mask(ann, ALL_CUE_LABELS, n_win)
            quiet = ~m_any & conv
            quiet_acc.setdefault(subj, []).extend(cnt[quiet])

            for lab, _, _ in CUES:
                m_this = win_mask(ann, {lab}, n_win)
                m_other = win_mask(ann, ALL_CUE_LABELS - {lab}, n_win)
                sel = m_this & ~m_other & conv
                if sel.any():
                    cue_acc[lab].setdefault(subj, []).extend(cnt[sel])
                for s, e in merged(ann, lab):
                    w0 = int(s // WIN_S)
                    if w0 * WIN_S < CONV_MIN * 60.0:
                        continue
                    idx = w0 + OFF
                    if idx[0] >= 0 and idx[-1] < n_win:
                        ev_acc[lab].append(cnt[idx])
        print(f"sub-{subj} done", flush=True)

    # per-cue cross-subject stats
    rows, pvals = [], []
    per_cue_pairs = {}
    for lab, pretty, fam in CUES:
        pairs = []
        for subj, v in cue_acc[lab].items():
            if len(v) >= MIN_WIN and subj in quiet_acc and quiet_acc[subj]:
                pairs.append((float(np.mean(v)),
                              float(np.mean(quiet_acc[subj]))))
        per_cue_pairs[lab] = pairs
        if len(pairs) >= 6:
            a = np.array([p[0] for p in pairs])
            b = np.array([p[1] for p in pairs])
            try:
                p = wilcoxon(a, b).pvalue
            except ValueError:
                p = 1.0
        else:
            p = np.nan
        n_ev = len(ev_acc[lab])
        n_wins = sum(len(v) for v in cue_acc[lab].values())
        rows.append({"cue": lab, "pretty": pretty, "family": fam,
                     "n_subj": len(pairs), "n_windows": n_wins,
                     "n_events": n_ev,
                     "cue_mean": round(float(np.mean([p_[0] for p_ in pairs])), 3) if pairs else np.nan,
                     "quiet_mean": round(float(np.mean([p_[1] for p_ in pairs])), 3) if pairs else np.nan,
                     "cue_median": round(float(np.median([p_[0] for p_ in pairs])), 3) if pairs else np.nan,
                     "quiet_median": round(float(np.median([p_[1] for p_ in pairs])), 3) if pairs else np.nan,
                     "p_raw": p})
        pvals.append(p)

    pv = np.array([r["p_raw"] if np.isfinite(r["p_raw"]) else 1.0
                   for r in rows])
    adj = holm(pv)
    for r, a in zip(rows, adj):
        r["p_holm"] = a if np.isfinite(r["p_raw"]) else np.nan

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pm_per_cue_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['pretty']:20s} fam={r['family']} n_subj={r['n_subj']:2d} "
              f"cue={r['cue_mean']} quiet={r['quiet_mean']} "
              f"p_holm={r['p_holm']}", flush=True)

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(13.2, 7.6), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0],
                          left=0.19, right=0.97, top=0.82, bottom=0.17,
                          wspace=0.42)

    # panel A: forest-style per-cue muscle flags, subject points + median
    axA = fig.add_subplot(gs[0, 0])
    ypos = np.arange(len(CUES))[::-1]
    pooled_quiet = np.array([np.mean(v) for v in quiet_acc.values() if v])
    q_med = float(np.median(pooled_quiet))
    axA.axvline(q_med, color=MUTED, lw=1.2, ls="--", zorder=1)
    rng = np.random.default_rng(42)
    for (lab, pretty, fam), y in zip(CUES, ypos):
        pairs = per_cue_pairs[lab]
        if not pairs:
            continue
        a = np.array([p_[0] for p_ in pairs])
        jit = rng.uniform(-0.17, 0.17, size=a.size)
        axA.scatter(a, y + jit, s=14, color=FAM_COLOR[fam], alpha=0.45,
                    linewidths=0, zorder=2)
        axA.plot([np.median(a)] * 2, [y - 0.28, y + 0.28],
                 color=FAM_COLOR[fam], lw=3.2, zorder=3)
        r = next(r_ for r_ in rows if r_["cue"] == lab)
        p = r["p_holm"]
        star = ("***" if p < 1e-3 else "**" if p < 1e-2 else
                "*" if p < 0.05 else "ns") if np.isfinite(p) else "–"
        axA.text(axA.get_xlim()[1], y, "", va="center")  # placeholder
        axA.annotate(f"{star}  (n={r['n_subj']})",
                     xy=(1.005, y), xycoords=("axes fraction", "data"),
                     va="center", fontsize=9.5, color=INK)
    axA.set_yticks(ypos)
    axA.set_yticklabels([c[1] for c in CUES], fontsize=11.5, color=INK)
    axA.set_xlabel("mean high-conf muscle flags per 4 s window (per subject)",
                   fontsize=11.5, color=INK)
    axA.set_title("A  Muscle flags during each cued action\n"
                  "(dots = subjects, bar = median; dashed = quiet-window "
                  "median)", fontsize=12, color=INK, loc="left")
    axA.tick_params(colors=INK)
    for s_ in ("top", "right"):
        axA.spines[s_].set_visible(False)
    axA.grid(axis="x", color=GRID, lw=0.7)
    axA.set_axisbelow(True)

    # panel B: event-locked per cue (only cues with enough events)
    axB = fig.add_subplot(gs[0, 1])
    show = [("chew", "-", "#eb6834"), ("swallow", "-", "#d9a521"),
            ("eyebrow", "-", "#c0392b"), ("tongue", "-", "#8c5a2b"),
            ("hor_headm", "--", "#898781"), ("ver_headm", "--", "#b3b1aa")]
    for lab, ls, col in show:
        ev = ev_acc[lab]
        if len(ev) < 30:
            continue
        prof = np.mean(np.stack(ev), axis=0)
        fam = next(c[2] for c in CUES if c[0] == lab)
        pretty = next(c[1] for c in CUES if c[0] == lab)
        axB.plot(OFF * WIN_S, prof, ls, color=col,
                 lw=2.0 if fam == "mus" else 1.6,
                 alpha=0.95 if fam == "mus" else 0.85,
                 marker="o", markersize=3.5,
                 label=f"{pretty} (n={len(ev)})")
    axB.axvline(0, color=MUTED, lw=1.0, ls=":")
    axB.set_xlabel("time from cue onset (s)", fontsize=11.5, color=INK)
    axB.set_ylabel("mean muscle flags per window", fontsize=11.5, color=INK)
    axB.set_title("B  Event-locked muscle-flag profile per action\n"
                  "(merged physical events, pooled over subjects)",
                  fontsize=12, color=INK, loc="left")
    axB.legend(fontsize=9.5, frameon=False, loc="upper right")
    axB.tick_params(colors=INK)
    for s_ in ("top", "right"):
        axB.spines[s_].set_visible(False)
    axB.grid(color=GRID, lw=0.7)
    axB.set_axisbelow(True)

    fig.suptitle(
        "Per-action split: EMG-producing actions (chew/swallow/eyebrow) "
        "raise online muscle flags;\ntongue (glossokinetic, non-EMG) and "
        "pure head movements do not (PhysioMotion, 30 subjects)",
        fontsize=14.5, color=INK, x=0.03, ha="left")
    fig.text(0.03, 0.045,
             "PhysioMotion ds006386, 24 channels (shared with the driving montage), 250 Hz; flag = "
             "ICLabel muscle label with p\u22650.7, first 8 min excluded. "
             "Cue windows are exclusive (overlap this cue and no other); "
             "quiet = no cue.\nStars: paired Wilcoxon cue-vs-quiet across "
             "subjects, Holm-corrected over 11 actions "
             "(*** p<0.001, ** p<0.01, * p<0.05); n = subjects with ≥3 "
             "exclusive windows.",
             fontsize=9, color=MUTED)

    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150, facecolor="white")

    for t in list(fig.texts):
        t.remove()
    axA.set_title("A", fontsize=12, color=INK, loc="left")
    axB.set_title("B", fontsize=12, color=INK, loc="left")
    PAPER.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"saved {FIG}\nsaved {PAPER}", flush=True)


if __name__ == "__main__":
    main()
