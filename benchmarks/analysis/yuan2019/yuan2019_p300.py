# -*- coding: utf-8 -*-
"""Yuan 2019 MOTION recording: target-minus-standard difference wave at Pz
at each pipeline stage, by condition.

A check of what the cleaning does to a known brain response that does not
depend on any decomposition. No pipeline rerun: reads
<results>/yuan2019_primary_<calib>/{subj}_stages.npz (written by
yuan2019_primary.py).

Per subject x condition x stage, at Pz:
  * target-minus-standard difference wave, baseline -200..0 ms,
  * amplitude = mean of the difference wave in 274-374 ms,
  * single-trial SD = SD across target trials of the window mean.
Tone onsets are placed with the recorded EEG time stamps (marker_samples in
yuan2019_erp_waves_fig.py), not with the nominal sampling rate. Trials are
assigned to the marker block that contains the tone onset. s08 walk blocks
are excluded (signal collapse). The markers are odd_0 (80% of tones) and
odd_1 (20%); they are called standard and target from that ratio only.

Usage: python benchmarks/analysis/yuan2019/yuan2019_p300.py
           [--calib first120|eye_rest|eor_same]
Output: <run>/yuan_p300.csv, <run>/yuan_p300_waves.npz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from yuan2019_qc import RESULTS, SUBJECTS, blocks  # noqa: E402
from yuan2019_erp_waves_fig import marker_samples  # noqa: E402

BASE = RESULTS
# Tones only occur in these blocks: in the motion blocks every movement cue
# IS an oddball tone (standard or target), so there are none in eor / str.
CONDS = ["odd", "shh", "shv", "wlk"]
STAGES = ["iir", "asr", "output"]
CH = "Pz"
T_PRE, T_POST = 0.2, 0.8
# Window fixed from the grand-average difference wave of the IIR stage in the
# SITTING oddball block only (positive peak at 324 ms; +-50 ms), then applied
# unchanged to every other stage and condition. A generic 300-500 ms window
# straddles the peak and the negativity that follows it and averages to ~0.
WIN = (0.274, 0.374)


def main():
    calib = "first120"
    if "--calib" in sys.argv:
        calib = sys.argv[sys.argv.index("--calib") + 1]
    run = BASE / ("yuan2019_primary" if calib == "eor_same"
                  else f"yuan2019_primary_{calib}")
    rows, waves = [], {}
    for subj in SUBJECTS:
        st = np.load(run / f"{subj}_stages.npz")
        sf = float(st["sfreq"])
        ci = list(st["ch_names"]).index(CH)
        mt, ml = st["marker_t"], st["marker_label"]
        blks = [b for b in blocks(list(zip(mt.tolist(), ml.tolist())))
                if b[0] in CONDS and np.isfinite(b[2])]
        # 'odd' block = sitting oddball only; later tones belong to the block
        # that contains them (eor / shh / shv / str / wlk)
        pre, post = int(T_PRE * sf), int(T_POST * sf)
        t_ax = np.arange(-pre, post) / sf
        wmask = (t_ax >= WIN[0]) & (t_ax < WIN[1])
        n = st["iir"].shape[1]
        # Tone onsets are placed with the recorded EEG time stamps: the
        # amplifier runs at about 500.02 Hz, so round(t * sf) drifts by up to
        # 60 ms over the recording (see marker_samples).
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
            x = st[stage][ci].astype(float)
            for cond in CONDS:
                ep = {}
                for lb in ("odd_0", "odd_1"):
                    idx = ev.get((cond, lb), [])
                    if not idx:
                        break
                    e = np.stack([x[i - pre:i + post] for i in idx])
                    ep[lb] = e - e[:, :pre].mean(axis=1, keepdims=True)
                if len(ep) < 2:
                    continue
                diff = ep["odd_1"].mean(0) - ep["odd_0"].mean(0)
                waves[(subj, cond, stage)] = diff
                tgt_win = ep["odd_1"][:, wmask].mean(axis=1)
                rows.append({
                    "subject": subj, "cond": cond, "stage": stage,
                    "n_target": len(ep["odd_1"]), "n_standard": len(ep["odd_0"]),
                    "p300_uV": float(diff[wmask].mean()),
                    "trial_sd_uV": float(tgt_win.std(ddof=1)),
                    "rms_epoch_uV": float(np.sqrt(np.mean(ep["odd_0"] ** 2)))})
        print(f"[{subj}] targets per condition: "
              + ", ".join(f"{c}={len(ev.get((c, 'odd_1'), []))}" for c in CONDS),
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(run / "yuan_p300.csv", index=False)
    np.savez(run / "yuan_p300_waves.npz", t=t_ax,
             keys=np.array(["|".join(k) for k in waves], dtype="U24"),
             waves=np.stack(list(waves.values())))

    from scipy.stats import wilcoxon
    print(f"\n[{calib}] {CH}, target-minus-standard, {WIN[0]*1000:.0f}-"
          f"{WIN[1]*1000:.0f} ms. Across-subject median [IQR], subjects with "
          f"amplitude > 0, one-sample Wilcoxon vs 0; single-trial SD (median)")
    for cond in CONDS:
        piv = df[df.cond == cond].pivot(index="subject", columns="stage",
                                        values="p300_uV")
        sd = df[df.cond == cond].pivot(index="subject", columns="stage",
                                       values="trial_sd_uV")
        print(f"  {cond} (n={len(piv)}):")
        for stage in STAGES:
            v = piv[stage].values
            q = np.percentile(v, [25, 50, 75])
            print(f"    {stage:6} {q[1]:6.2f} [{q[0]:6.2f},{q[2]:6.2f}] uV  "
                  f"pos {int((v > 0).sum())}/{len(v)}  p0={wilcoxon(v).pvalue:.4f}"
                  f"   trial SD {sd[stage].median():6.1f} uV")
        for a, b in (("iir", "asr"), ("asr", "output")):
            d = piv[b] - piv[a]
            print(f"    {b} - {a}: median {d.median():6.2f} uV, "
                  f"p={wilcoxon(piv[b], piv[a]).pvalue:.3f}")


if __name__ == "__main__":
    main()
