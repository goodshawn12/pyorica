# -*- coding: utf-8 -*-
"""Split-half (cross-fitted) oracle control for the GT Duel.

The in-sample oracle greedily minimizes M on the SAME events it is evaluated
on; with ~4-14 events per subject that is an overfit bound favoring batch.
Here: split each subject's EMG events into two time-interleaved halves,
greedy-select components on one half, evaluate the held-out half's per-event
ratios under that selection, pool both held-out folds, take the median
-> M_oracle_cv. Online needs no cross-fitting (it never saw the events).

Also reports: per-arm broadband cost (quiet-window 1-50 Hz retention vs ASR),
the motion-window negative control, and the CV-oracle's cost/components.

Input : physiomotion_gt_duel/sub{S}_H.npz + sub{S}_duel.json
Output: console summary + gt_duel_splithalf.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from pm_common import RESULTS  # noqa: E402

OUT = RESULTS / "physiomotion_gt_duel"
ARM_NAMES = ["iir", "asr", "batch_label", "batch_p07", "batch_oracle",
             "batch_alldel", "online"]


def M_from_H(Hc, Hq, keep, eps):
    pc = np.einsum("eij,i,j->e", Hc, keep, keep)
    pq = np.einsum("eij,i,j->e", Hq, keep, keep)
    r = (np.maximum(pc, 0.0) + eps) / (np.maximum(pq, 0.0) + eps)
    return float(np.median(r)), r


def cost_of(keep, Hq_bb, asr_bb, eps):
    bb = np.einsum("eij,i,j->e", Hq_bb, keep, keep)
    return float(np.median(np.maximum(bb, 0.0) / np.maximum(asr_bb, eps)))


def greedy_oracle(Hc, Hq, K, eps, Hq_bb=None, asr_bb=None, cost_floor=None):
    """Greedy deletion minimizing M. With cost_floor set, a deletion is only
    allowed while quiet-window broadband retention vs ASR stays >= floor
    (cost-matched oracle: batch gets ground truth AND online's brain budget)."""
    keep = np.ones(K, dtype=float)
    cur, _ = M_from_H(Hc, Hq, keep, eps)
    order = []
    while keep.sum() > 1:
        best_k, best_m = None, cur
        for k in np.flatnonzero(keep > 0):
            cand = keep.copy()
            cand[k] = 0.0
            if cost_floor is not None and \
                    cost_of(cand, Hq_bb, asr_bb, eps) < cost_floor:
                continue
            m, _ = M_from_H(Hc, Hq, cand, eps)
            if m < best_m - 1e-9:
                best_k, best_m = int(k), m
        if best_k is None:
            break
        keep[best_k] = 0.0
        cur = best_m
        order.append(best_k)
    return keep, order


def main():
    rows = []
    rows_all = []   # cost-matched oracle computable for every subject
    for subj in range(1, 31):
        hp = OUT / f"sub{subj}_H.npz"
        jp = OUT / f"sub{subj}_duel.json"
        if not hp.exists() or not jp.exists():
            continue
        z = np.load(hp)
        d = json.loads(jp.read_text())
        Hc, Hq, eps = z["Hc_emg"], z["Hq_emg"], float(z["eps"])
        Hq_bb, asr_bb = z["Hq_bb"], z["asr_bb"]
        E, K = Hc.shape[0], Hc.shape[1]

        # cost-matched oracle (in-sample): floor = this subject's online cost
        floor = d["cost_bb_vs_asr"]["online"]
        keep_cm, order_cm = greedy_oracle(Hc, Hq, K, eps, Hq_bb=Hq_bb,
                                          asr_bb=asr_bb, cost_floor=floor)
        m_cm, _ = M_from_H(Hc, Hq, keep_cm, eps)
        rows_all.append({
            "subject": subj, "n_events": E,
            "M_oracle_costmatched": m_cm,
            "cost_oracle_costmatched": cost_of(keep_cm, Hq_bb, asr_bb, eps),
            "n_removed_costmatched": len(order_cm),
            "cost_floor_online": floor,
            "M_online": d["M_emg"]["online"],
            "M_oracle_free": d["M_emg"]["batch_oracle"],
            "M_asr": d["M_emg"]["asr"],
            "M_batch_p07": d["M_emg"]["batch_p07"],
        })

        if E < 6:
            print(f"[sub-{subj}] only {E} events — excluded from split-half")
            continue
        iA = np.arange(0, E, 2)
        iB = np.arange(1, E, 2)
        held_ratios, cv_costs, cv_nrem = [], [], []
        held_ratios_cm = []
        for tr, te in ((iA, iB), (iB, iA)):
            keep, order = greedy_oracle(Hc[tr], Hq[tr], K, eps)
            _, r = M_from_H(Hc[te], Hq[te], keep, eps)
            held_ratios.extend(r.tolist())
            bb = np.einsum("eij,i,j->e", Hq_bb, keep, keep)
            cv_costs.append(float(np.median(
                np.maximum(bb, 0.0) / np.maximum(asr_bb, eps))))
            cv_nrem.append(len(order))
            keep2, _ = greedy_oracle(Hc[tr], Hq[tr], K, eps, Hq_bb=Hq_bb,
                                     asr_bb=asr_bb, cost_floor=floor)
            _, r2 = M_from_H(Hc[te], Hq[te], keep2, eps)
            held_ratios_cm.extend(r2.tolist())
        m_cv = float(np.median(held_ratios))
        rows.append({
            "subject": subj, "n_events": E,
            "M_oracle_cv": m_cv,
            "M_oracle_cm_cv": float(np.median(held_ratios_cm)),
            "M_oracle_insample": d["M_emg"]["batch_oracle"],
            "M_online": d["M_emg"]["online"],
            "M_batch_p07": d["M_emg"]["batch_p07"],
            "M_batch_label": d["M_emg"]["batch_label"],
            "M_asr": d["M_emg"]["asr"],
            "cost_oracle_cv": float(np.mean(cv_costs)),
            "cost_oracle_insample": d["cost_bb_vs_asr"]["batch_oracle"],
            "cost_online": d["cost_bb_vs_asr"]["online"],
            "cost_batch_p07": d["cost_bb_vs_asr"]["batch_p07"],
            "n_removed_cv": float(np.mean(cv_nrem)),
            "n_removed_insample": len(d["oracle_removed_order"]),
            "Mmot_online": d["M_motion"]["online"],
            "Mmot_asr": d["M_motion"]["asr"],
            "Mmot_oracle": d["M_motion"]["batch_oracle"],
        })

    with open(OUT / "gt_duel_splithalf.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "gt_duel_costmatched.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_all[0]))
        w.writeheader()
        w.writerows(rows_all)

    na = len(rows_all)
    print(f"\n=== Cost-matched oracle (floor = subject's online cost), "
          f"n={na} subjects ===")
    for key in ("M_asr", "M_batch_p07", "M_online", "M_oracle_free",
                "M_oracle_costmatched"):
        v = [r[key] for r in rows_all]
        print(f"  {key:21s} median {np.median(v):6.3f}  "
              f"IQR [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]")
    v = [r["cost_oracle_costmatched"] for r in rows_all]
    vf = [r["cost_floor_online"] for r in rows_all]
    vn = [r["n_removed_costmatched"] for r in rows_all]
    print(f"  cost: oracle_cm median {np.median(v):.3f} vs online floor "
          f"median {np.median(vf):.3f}; comps removed median "
          f"{np.median(vn):.0f}")
    for a, b in (("M_online", "M_oracle_costmatched"),
                 ("M_oracle_costmatched", "M_asr")):
        va = [r[a] for r in rows_all]
        vb = [r[b] for r in rows_all]
        p = wilcoxon(va, vb).pvalue
        sgn = "<" if np.median(np.array(va) - np.array(vb)) < 0 else ">"
        print(f"  {a} {sgn} {b}: paired Wilcoxon p={p:.2e}")

    n = len(rows)
    print(f"\n=== Split-half oracle control, n={n} subjects (>=6 events) ===")
    for key in ("M_asr", "M_batch_label", "M_batch_p07", "M_online",
                "M_oracle_insample", "M_oracle_cv", "M_oracle_cm_cv"):
        v = [r[key] for r in rows]
        print(f"  {key:19s} median {np.median(v):6.3f}  "
              f"IQR [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]")
    for a, b in (("M_online", "M_oracle_cv"),
                 ("M_online", "M_oracle_insample"),
                 ("M_online", "M_oracle_cm_cv"),
                 ("M_oracle_cv", "M_asr"),
                 ("M_online", "M_batch_p07")):
        va = [r[a] for r in rows]
        vb = [r[b] for r in rows]
        p = wilcoxon(va, vb).pvalue
        sgn = "<" if np.median(np.array(va) - np.array(vb)) < 0 else ">"
        print(f"  {a} {sgn} {b}: paired Wilcoxon p={p:.2e}")
    print("\n  costs (quiet-window broadband retention vs ASR, 1.0 = none):")
    for key in ("cost_online", "cost_batch_p07", "cost_oracle_insample",
                "cost_oracle_cv"):
        v = [r[key] for r in rows]
        print(f"  {key:21s} median {np.median(v):.3f}  "
              f"IQR [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]")
    v_in = [r["n_removed_insample"] for r in rows]
    v_cv = [r["n_removed_cv"] for r in rows]
    print(f"\n  components removed: in-sample median {np.median(v_in):.0f}, "
          f"CV folds median {np.median(v_cv):.1f} (of 29)")
    print("\n  motion negative control (should sit near ASR for every arm):")
    for key in ("Mmot_asr", "Mmot_online", "Mmot_oracle"):
        v = [r[key] for r in rows if r[key] is not None]
        print(f"  {key:13s} n={len(v)}  median {np.median(v):.3f}  "
              f"IQR [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]")
    print(f"\nwritten -> {OUT / 'gt_duel_splithalf.csv'}")


if __name__ == "__main__":
    main()
