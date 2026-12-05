# -*- coding: utf-8 -*-
"""Three cache-only PhysioMotion evaluations (characterize the
new dataset on every axis the driving data has). No pipeline reruns.

Fig A   batch-vs-online retention (parallel to the driving-dataset figure)
        Batch arm here = the evaluation decomposition itself (per-subject
        ext. Infomax on IIR) + the SAME rejection rule (artifact label &
        p>=0.7), applied in its own source space -> per-IC retention is 0 or
        100 by construction; subject-level class medians expose the
        all-or-none selection. Online arm = ms_online/ms_asr (same eval
        space, common ASR baseline, as in the driving figure). Difference
        from driving recipe (two separate decompositions there) stated in
        the footer.

Fig B   IC-level energy-retention distributions (parallel to
        the driving-dataset distribution figure): pct vs IIR,
        brain/eye/muscle/other, pooled ICs.

Fig C   functional detection latency vs annotation onset (new; only possible
        with ground-truth onsets): for each merged cue event, time from the
        annotated onset window to the first high-confidence flag, within a
        12 s horizon; chance control = pseudo-onsets sampled from quiet
        windows of the same runs. Paired Wilcoxon across subjects on the
        fraction detected within the onset window.

Data: physiomotion_primary\\pm_retention_ics.csv (720 ICs, label/prob/stage
energies), physiomotion_pilot\\pm_sub{S}_run{R}.npz (window labels/probs),
data_physiomotion\\annotations\\*.csv.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from pm_common import DATA, FIGS, RESULTS  # noqa: E402

PM_CSV = RESULTS / "physiomotion_primary" / "pm_retention_ics.csv"
NPZ_DIR = RESULTS / "physiomotion_pilot"
ANN_DIR = DATA / "annotations"
OUT_DIR = FIGS

SHORTMAP = {"line_noise": "line", "channel_noise": "channel"}
CLASSES = ["brain", "eye", "muscle", "heart", "line", "channel"]
ARTIFACT = {"eye", "muscle", "heart", "line", "channel"}
THR = 0.7
WIN_S = 4.0
CONV_S = 8.0 * 60.0
HORIZON_W = 3            # search 3 windows = 12 s from onset
MUSCLE_L, EYE_L = "muscle artifact", "eye blink"
MUSCLE_CUES = {"chew", "swallow", "eyebrow", "tongue", "swallow_eyebrow",
               "tongue_eyebrow"}
EYE_CUES = {"blink", "ver_eyem", "hor_eyem", "blink_eyebrow"}
MOTION_CUES = {"hor_headm", "ver_headm", "blink_hor_headm", "blink_ver_headm"}

C_BATCH, C_ONLINE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "ns"


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, (m - i) * p)
        adj[name] = min(1.0, running)
    return adj


def load_rows():
    with open(PM_CSV, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"] = SHORTMAP.get(r["label"], r["label"])
    return rows


# ------------------------------------------------------------------ fig 23
def fig23(rows):
    per = defaultdict(lambda: defaultdict(list))   # class -> subj -> [(b, o)]
    for r in rows:
        ms_asr = float(r["ms_asr"])
        if ms_asr <= 0:
            continue
        rejected = r["label"] in ARTIFACT and float(r["prob"]) >= THR
        batch = 0.0 if rejected else 100.0
        online = float(r["ms_online"]) / ms_asr * 100.0
        per[r["label"]][r["subject"]].append((batch, online))

    cls_data, pvals = {}, {}
    print("\n--- fig 23: batch (eval decomposition + same rule) vs online ---")
    for cls in CLASSES:
        subs = sorted(per[cls], key=int)
        b = np.array([np.median([x[0] for x in per[cls][s]]) for s in subs])
        o = np.array([np.median([x[1] for x in per[cls][s]]) for s in subs])
        cls_data[cls] = (subs, b, o)
        if len(subs) >= 6 and np.any(b != o):
            pvals[cls] = wilcoxon(b, o).pvalue
        print(f"{cls:8} n={len(subs):2d}  batch median {np.median(b):6.1f}%  "
              f"online median {np.median(o):6.1f}%  "
              f"p={pvals.get(cls, float('nan')):.2g}")
    adj = holm(pvals)

    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(7)
    for k, cls in enumerate(CLASSES):
        subs, b, o = cls_data[cls]
        if not len(subs):
            continue
        xb, xo = k * 2.0, k * 2.0 + 0.7
        for bv, ov in zip(b, o):
            ax.plot([xb, xo], [bv, ov], color=MUTED, linewidth=0.5,
                    alpha=0.5, zorder=1)
        ax.scatter(np.full(len(b), xb) + rng.normal(0, 0.03, len(b)), b,
                   s=14, color=C_BATCH, alpha=0.75, zorder=2, linewidths=0)
        ax.scatter(np.full(len(o), xo) + rng.normal(0, 0.03, len(o)), o,
                   s=14, color=C_ONLINE, alpha=0.75, zorder=2, linewidths=0)
        for x, v, c in ((xb, np.median(b), C_BATCH),
                        (xo, np.median(o), C_ONLINE)):
            ax.plot([x - 0.18, x + 0.18], [v, v], color=c, linewidth=2.5,
                    zorder=3)
        if cls in adj:
            ymax = max(b.max(), o.max())
            ax.text((xb + xo) / 2, min(ymax + 4, 116), stars(adj[cls]),
                    ha="center", fontsize=13, color=INK)
        ax.text((xb + xo) / 2, -14, f"{cls}\n(n={len(subs)})", ha="center",
                fontsize=13, color=INK)

    ax.set_xticks([])
    ax.set_ylabel("energy retention vs ASR stage (%)", color=INK)
    ax.axhline(100, color=GRID, linewidth=1)
    ax.set_ylim(-20, 122)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.scatter([], [], color=C_BATCH,
               label="batch: evaluation ICA + ICLabel (offline)")
    ax.scatter([], [], color=C_ONLINE, label="ORICA + ICLabel (online)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.40, 0.17), frameon=False,
              fontsize=13)
    ax.set_title("Batch removal is all-or-none, online is graded \u2014 "
                 "here batch also reaches p\u22650.7 on muscle\n"
                 "same source space, same ASR baseline, same rejection rule; "
                 "30 subjects, per-subject median retention",
                 fontsize=15.5, color=INK)
    fig.text(0.5, 0.005,
             "Batch arm = the per-subject evaluation decomposition (ext. "
             "Infomax on IIR) + identical rule (artifact label & p\u22650.7), "
             "applied in its own space:\nper-IC retention is 0 or 100 by "
             "construction, so medians expose whether the batch solution "
             "flags the class at all.\n(Driving figure used a separate "
             "ASR-fit batch ICA \u2014 compare the pattern, not absolute "
             "values.) Wilcoxon signed-rank, Holm-corrected.\n"
             "Lower = more removal; brain: higher = better.",
             ha="center", fontsize=10, color=MUTED)
    fig.tight_layout(rect=[0, 0.115, 1, 1])
    out = OUT_DIR / "physiomotion_batch_vs_online.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"saved -> {out}")
    ax.set_title("")
    for t in list(fig.texts):
        t.remove()
    fig.savefig(out.with_name(out.stem + "_PAPER.png"), dpi=150,
                facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ fig 24
def fig24(rows):
    pct = defaultdict(list)
    for r in rows:
        ms_iir = float(r["ms_iir"])
        if ms_iir > 0:
            pct[r["label"]].append(float(r["ms_online"]) / ms_iir * 100.0)

    panels = [("brain", "steelblue"), ("eye", "goldenrod"),
              ("muscle", "peru"), ("other", "dimgray")]
    bins = np.arange(0.0, 102.5, 2.5)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    fig.patch.set_facecolor("white")
    print("\n--- fig 24: IC-level retention distributions ---")
    for ax, (label, color) in zip(axes.ravel(), panels):
        v = np.clip(np.array(pct.get(label, [])), 0, 100)
        ax.hist(v, bins=bins, color=color, alpha=0.85)
        med = np.median(v)
        ax.axvline(med, color=INK, linestyle="--", lw=1.4)
        ax.text(med, ax.get_ylim()[1] * 0.97, f" median {med:.0f}%",
                fontsize=12, color=INK, va="top")
        ax.set_title(f"{label} (n={len(v)} ICs pooled across subjects)",
                     fontsize=14, color=INK)
        ax.set_xlabel("% energy retained per IC (vs IIR)", fontsize=12,
                      color=INK)
        ax.set_ylabel("# ICs", fontsize=12, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        print(f"{label:8} n={len(v):3d}  median={med:5.1f}")

    fig.suptitle("PhysioMotion: brain piles right, eye piles left, muscle "
                 "in between \u2014 nothing is Gaussian\n"
                 "30 subjects, IC-level distributions; right = energy kept",
                 fontsize=15, color=INK)
    fig.text(0.5, 0.005,
             "All ICs pooled across the 30 subjects (no within-subject "
             "averaging); ref config (not COMBO).\nNon-Gaussian "
             "distributions motivate median/rank statistics, as in the "
             "driving figure. Retention >100% clipped for display.",
             ha="center", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    out = OUT_DIR / "physiomotion_dist_shift.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"saved -> {out}")
    for t in list(fig.texts):
        t.remove()
    fig.savefig(out.with_name(out.stem + "_PAPER.png"), dpi=150,
                facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ fig 25
def merged_events(ann, cues):
    iv = sorted((s, e) for s, e, lab in ann if lab in cues)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1] + 0.5:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def load_ann(subj, run_i):
    p = ANN_DIR / f"sub{subj}_run0{run_i}.csv"
    if not p.exists():
        return None
    rows = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["start_time"]), float(r["stop_time"]),
                         r["label"]))
    return rows


def fig25():
    rng = np.random.default_rng(42)
    # per subject, per family: lists of first-flag latency in windows
    # (0,1,2) or -1 = not detected within horizon; real and pseudo
    lat = {fam: {"real": defaultdict(list), "pseudo": defaultdict(list)}
           for fam in ("muscle", "eye")}
    fam_spec = {"muscle": (MUSCLE_L, MUSCLE_CUES), "eye": (EYE_L, EYE_CUES)}

    for subj in range(1, 31):
        for run_i in range(1, 7):
            npz = NPZ_DIR / f"pm_sub{subj}_run{run_i}.npz"
            ann = load_ann(subj, run_i)
            if not npz.exists() or ann is None:
                continue
            z = np.load(npz)
            labels, probs = z["labels"], z["probs"]
            n_win = labels.shape[0]

            def mask(cues):
                m = np.zeros(n_win, dtype=bool)
                for s, e, lab in ann:
                    if lab in cues:
                        m[int(s // WIN_S):
                          min(n_win - 1, int(e // WIN_S)) + 1] = True
                return m

            any_cue = mask(MUSCLE_CUES) | mask(EYE_CUES) | mask(MOTION_CUES)
            conv = np.arange(n_win) * WIN_S >= CONV_S

            for fam, (lab_l, cues) in fam_spec.items():
                cnt = ((labels == lab_l) & (probs >= THR)).sum(axis=1)

                def first_flag(w0):
                    for k in range(HORIZON_W):
                        if cnt[w0 + k] >= 1:
                            return k
                    return -1

                onsets = []
                for s, e in merged_events(ann, cues):
                    w0 = int(s // WIN_S)
                    if w0 * WIN_S < CONV_S or w0 + HORIZON_W > n_win:
                        continue
                    onsets.append(w0)
                for w0 in onsets:
                    lat[fam]["real"][subj].append(first_flag(w0))
                # pseudo-onsets: quiet windows whose whole horizon is quiet
                elig = [w for w in range(n_win - HORIZON_W)
                        if conv[w] and not any_cue[w:w + HORIZON_W].any()]
                if onsets and elig:
                    take = rng.choice(len(elig),
                                      size=min(len(onsets), len(elig)),
                                      replace=False)
                    for w0 in (elig[i] for i in take):
                        lat[fam]["pseudo"][subj].append(first_flag(w0))

    # per-subject cumulative detection fractions at 4/8/12 s
    print("\n--- fig 25: detection latency vs annotation onset ---")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.patch.set_facecolor("white")
    summary = {}
    for ax, fam, color in ((axes[0], "muscle", C_ONLINE),
                           (axes[1], "eye", C_BATCH)):
        keep = sorted(s for s in lat[fam]["real"]
                      if len(lat[fam]["real"][s]) >= 5
                      and len(lat[fam]["pseudo"].get(s, [])) >= 5)
        curves = {}
        for kind in ("real", "pseudo"):
            frac = []
            for subj in keep:
                v = np.array(lat[fam][kind][subj])
                frac.append([np.mean((v >= 0) & (v <= k)) * 100
                             for k in range(HORIZON_W)])
            curves[kind] = np.array(frac)
        p04 = wilcoxon(curves["real"][:, 0], curves["pseudo"][:, 0]).pvalue
        n_ev = sum(len(v) for v in lat[fam]["real"].values())
        pooled = np.concatenate([np.array(v) for v in
                                 lat[fam]["real"].values()])
        det = pooled[pooled >= 0]
        miss = np.mean(pooled < 0) * 100
        summary[fam] = (n_ev, miss, p04, curves)
        print(f"{fam:6} events={n_ev}  detected<=4s "
              f"{np.mean(pooled == 0) * 100:.1f}%  <=12s {100 - miss:.1f}%  "
              f"pseudo<=4s {curves['pseudo'][:, 0].mean():.1f}%  "
              f"Wilcoxon(4s) p={p04:.2g}")
        print(f"       subject-mean curve (n={len(curves['real'])}) real "
              + " / ".join(f"{v:.1f}" for v in curves["real"].mean(axis=0))
              + "   pseudo "
              + " / ".join(f"{v:.1f}" for v in curves["pseudo"].mean(axis=0)))

        x = (np.arange(HORIZON_W) + 1) * WIN_S
        for kind, c, ls, lab in (("real", color, "-",
                                  "annotated onsets"),
                                 ("pseudo", MUTED, "--",
                                  "pseudo-onsets (quiet)")):
            cv = curves[kind]
            for row in cv:
                ax.plot(x, row, color=c, lw=0.6, alpha=0.25,
                        linestyle=ls, zorder=1)
            ax.plot(x, cv.mean(axis=0), color=c, lw=2.6, linestyle=ls,
                    marker="o", markersize=5, zorder=3,
                    label=f"{lab} (mean of {len(cv)} subj)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"\u2264{int(t)}" for t in x])
        ax.set_xlabel("time from annotated onset (s)", fontsize=12,
                      color=INK)
        ax.set_ylabel("% events with \u22651 high-conf flag", fontsize=12,
                      color=INK)
        ax.set_ylim(0, 105)
        ax.set_title(f"{fam} (n={summary[fam][0]} events)\n"
                     f"onset-window detection vs chance: "
                     f"{stars(p04)}, p={p04:.1e}", fontsize=12.5, color=INK)
        ax.legend(fontsize=11, frameon=False, loc="lower right")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    fig.suptitle("Functional detection latency: most annotated events carry "
                 "a high-confidence flag already in the onset window\n"
                 "PhysioMotion, 30 subjects; chance level from pseudo-onsets "
                 "in quiet windows of the same runs",
                 fontsize=15.5, color=INK)
    fig.text(0.5, 0.005,
             "Merged events (\u22640.5 s gap), converged regime only; "
             "horizon 3 windows = 12 s; 4-s windows set the resolution "
             "floor (ICLabel runs once per window).\nThin lines = subjects; "
             "stars = paired Wilcoxon real vs pseudo on the "
             "fraction detected in the onset window (\u22644 s).",
             ha="center", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.86))
    out = OUT_DIR / "physiomotion_detection_latency.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"saved -> {out}")
    for t in list(fig.texts):
        t.remove()
    fig.savefig(out.with_name(out.stem + "_PAPER.png"), dpi=150,
                facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    fig23(rows)
    fig24(rows)
    fig25()
