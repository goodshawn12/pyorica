# -*- coding: utf-8 -*-
"""Yuan 2019 MOTION recording: per-block component energies in the
whole-session evaluation ICA, from the saved stage streams (no pipeline rerun).

The evaluation ICA is the one fitted by yuan2019_primary.py on the IIR stage
of the whole recording ({subj}_eval_ica.fif, labels in
{subj}_eval_ica_labels.json). For every subject x evaluation component x
marker block (ecr, odd, eor, shh, shv, str, wlk) this script writes the
mean-square source amplitude at the IIR / ASR / full-pipeline stage, and the
per-block channel RMS of the IIR stage.

Block boundaries are converted to samples with the recorded EEG time stamps
(marker_samples in yuan2019_erp_waves_fig.py), not with the nominal sampling
rate.

Retention of a component in a block is ms_asr / ms_iir (ASR only) or
ms_online / ms_iir (full pipeline). For the per-condition figures, repeated
blocks of a condition are combined by their median, then the components of a
class by their median within subject.

Usage: python benchmarks/analysis/yuan2019/yuan2019_by_condition.py
           [--calib first120|eye_rest|eor_same]     (default first120)
Output: <results>/yuan2019_primary_<calib>/yuan_block_ics.csv,
        yuan_block_rms.csv
"""
import csv
import json
import sys
from pathlib import Path

import mne
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))
from pyorica.eval.ica_analysis import _project_sources  # noqa: E402
from yuan2019_qc import RESULTS, SUBJECTS, blocks  # noqa: E402
from yuan2019_erp_waves_fig import marker_samples  # noqa: E402

CONDS = ["ecr", "odd", "eor", "shh", "shv", "str", "wlk"]


def main():
    calib = "first120"
    if "--calib" in sys.argv:
        calib = sys.argv[sys.argv.index("--calib") + 1]
    out = RESULTS / ("yuan2019_primary" if calib == "eor_same"
                     else f"yuan2019_primary_{calib}")
    ic_rows, rms_rows = [], []
    for subj in SUBJECTS:
        st = np.load(out / f"{subj}_stages.npz")
        sf = float(st["sfreq"])
        ica = mne.preprocessing.read_ica(str(out / f"{subj}_eval_ica.fif"),
                                         verbose=False)
        lab = json.loads((out / f"{subj}_eval_ica_labels.json").read_text())
        iir = st["iir"].astype(float)
        src = {k: _project_sources(ica, st[k].astype(float))
               for k in ("iir", "asr", "output")}
        mt = st["marker_t"].astype(float)
        ms = marker_samples(subj, sf).astype(float)
        order = np.argsort(mt)
        blks = blocks(list(zip(mt.tolist(), st["marker_label"].tolist())))
        seen = {}
        for nm, a, b in blks:
            if nm not in CONDS or not np.isfinite(b):
                continue
            seen[nm] = seen.get(nm, 0) + 1
            sl = slice(*(int(round(np.interp(x, mt[order], ms[order])))
                         for x in (a, b)))
            rms_rows.append({
                "subject": subj, "cond": nm, "rep": seen[nm],
                "t_start_min": round(a / 60, 2), "dur_s": round(b - a, 1),
                "chan_rms_uV": round(float(np.sqrt(np.median(
                    np.mean(iir[:, sl] ** 2, axis=1)))), 2)})
            for i, (lb, pr) in enumerate(zip(lab["labels"], lab["probs"])):
                ic_rows.append({
                    "subject": subj, "ic": i, "label": lb,
                    "prob": round(float(pr), 3), "cond": nm, "rep": seen[nm],
                    "n": sl.stop - sl.start,
                    "ms_iir": float(np.mean(src["iir"][i, sl] ** 2)),
                    "ms_asr": float(np.mean(src["asr"][i, sl] ** 2)),
                    "ms_online": float(np.mean(src["output"][i, sl] ** 2))})
        print(f"[{subj}] blocks: {seen}", flush=True)
    for name, rows in (("yuan_block_ics.csv", ic_rows),
                       ("yuan_block_rms.csv", rms_rows)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("saved yuan_block_ics.csv, yuan_block_rms.csv")


if __name__ == "__main__":
    main()
