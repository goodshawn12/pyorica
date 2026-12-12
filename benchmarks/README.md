# Benchmarks

Three-step workflow to reproduce the cross-session artifact-reduction results.

---

## Prerequisites

Run the setup script from the repo root to create a `.venv` and install the full dependency set (the default ASR backend, `asrpy`, ships as pyorica's bundled `vendor_asrpy` fork — see [ADR-0005](../docs/adr/0005-vendor-asrpy-fork.md) — so no separate install is needed):

```bash
python setup_env.py
```

Then activate the environment before running any benchmark script:

```bash
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

To also install dev tools (pytest, ruff) for running the test suite:

```bash
python setup_env.py --dev
```

Set the dataset path:

```bash
export PYORICA_NCTU_DATA=/path/to/dataset_2019_TBME
```

The dataset root must contain subjects in the layout:

```
dataset_2019_TBME/
├── s1/
│   └── s1_resampled.set   (+  s1_resampled.fdt)
├── s2/
│   └── s2_resampled.set
└── ...
```

---

## Step 1 — Choose a config file

All pipeline parameters are captured in a `PipelineConfig` YAML. Use the reference config for results that match the original MATLAB ORICA implementation:

```bash
benchmarks/config/reference.yaml   # reference experiment parameters (recommended)
```

Key parameters in `reference.yaml`:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `asr_backend` | `asrpy` | matches `SN_Driveasrpy20_2min_70` reference |
| `asr_cutoff` | `20.0` | SD multiplier |
| `asr_calibration_seconds` | `120.0` | first 2 min of session |
| `orica_ff_profile` | `constant` | λ pinned to the `orica_tau_const`-derived steady-state value for the whole session — same as the `PipelineConfig` default |
| `orica_tau_const` | `3.0` | steady-state λ = 1 − exp(−1/(3 × sfreq)); `"constant"` profile only, no effect on cooling/adaptive |
| `orica_lambda_0`, `orica_gamma` | `0.995`, `0.6` | cooling/adaptive only, ignored under `orica_ff_profile: constant`; original (`PipelineConfig`-default) values, so switching this config to `"cooling"` or `"adaptive"` for validation actually decays/responds instead of collapsing into constant behavior |
| `orica_block_size_white/ica` | `32` | samples per ORICA update block |
| `icalabel_threshold` | `0.7` | artifact rejection probability |
| `icalabel_apply_car_bandpass` | `false` | apply CAR + 1–100 Hz bandpass before classifying (see below) |
| `classify_interval_s` | `0` | ICLabel every chunk |
| `chunk_size` | `1000` | samples per simulated-real-time step |

**`icalabel_apply_car_bandpass`:** ICLabel's neural network was trained on data referenced to a common average (CAR) and bandpass filtered between 1–100 Hz. The reference legacy ORICA pipeline classifies directly on ASR-cleaned, IIR-filtered data without adding this preprocessing — `false` (the default) matches that behavior. Set to `true` to apply CAR + 1–100 Hz filtering before classification instead, matching ICLabel's documented training assumptions. Benchmarking confirmed `true` slightly improves classification accuracy (fewer brain ICs reduced as artifacts), at the cost of the extra per-chunk bandpass-filter compute — CAR alone (without the bandpass) was tested and found worse than the combination.

ICs get zeroed once above `icalabel_threshold` if their label is in the artifact set (`muscle`, `eye`, `heart`, `line_noise`, `channel_noise`); `brain`/`other` (or any unrecognized label) are never rejected.

The flag defaults to the legacy-matching setting, so you can A/B a single run:

```bash
python benchmarks/run_all_subjects.py --config benchmarks/config/reference.yaml \
    --ica-cache-dir benchmarks/ica_cache --output-dir benchmarks/results/car_bandpass_on
```

with a copy of `reference.yaml` that only flips `icalabel_apply_car_bandpass: true`, then compare `cross_session_summary.csv` between the two output directories via Step 3.

To create a custom config based on current defaults:

```python
from pyorica.config import PipelineConfig
PipelineConfig().to_yaml("my_config.yaml")
```

`PipelineConfig()` defaults to `orica_ff_profile: "constant"` and `orica_block_size_white/ica: 8` — differing from `reference.yaml` only in block size, since both now use the `"constant"` profile. Any script invocation that omits `--config` (e.g. `run_validation.py` without the flag) falls back to these defaults, not to `reference.yaml`.

---

## Step 2 — Run all subjects

```bash
python benchmarks/run_all_subjects.py --config benchmarks/config/reference.yaml \
                                      --ica-cache-dir benchmarks/ica_cache \
                                      [--output-dir benchmarks/results] \
                                      [--subjects s1 s3 s5]
```

**What it does:**
- Discovers all `s*/s*_resampled.set` files under `PYORICA_NCTU_DATA`
- For each subject: loads data, runs the pipeline in verbose mode, runs offline ICA analysis, writes `{subject}_ic_source_energy.csv`
- Prints progress with elapsed time and estimated remaining time
- **Resumable**: subjects with existing CSVs are skipped — safe to re-run after interruption
- Writes all outputs to a timestamped directory: `{output-dir}/run_YYYYMMDD_HHMMSS/`

**ICA caching (`--ica-cache-dir`):**

Offline ICA fitting is the dominant per-subject cost (~10–20 min each). Use `--ica-cache-dir` to save fitted ICA objects the first time and reuse them in subsequent runs:

```bash
# First run: fits ICA for each subject, writes cache
python benchmarks/run_all_subjects.py --config benchmarks/config/reference.yaml \
    --ica-cache-dir benchmarks/ica_cache

# Subsequent runs with different pipeline parameters: ICA load is instant
python benchmarks/run_all_subjects.py --config my_config.yaml \
    --ica-cache-dir benchmarks/ica_cache   # same cache dir, shared across runs
```

The cache is keyed by subject ID and `random_state` (default 42). If you run with a different seed, the cache is rejected with a clear error. The cache directory can be shared across multiple run directories.

**Output directory layout:**

```
benchmarks/results/run_20260527_120000/
├── config.yaml                    ← exact parameters used
├── s1_ic_source_energy.csv
├── s1_ic_class_timeline.png       ← IC class timeline (see below)
├── s2_ic_source_energy.csv
├── s2_ic_class_timeline.png
│   ...
└── run_summary.txt                ← total/succeeded/failed/elapsed
```

**Per-subject CSV columns:**

| Column | Description |
|--------|-------------|
| `ic` | IC index |
| `label` | ICLabel class (brain, muscle, eye, …) |
| `ms_iir` | Mean-square energy after IIR |
| `ms_asr` | Mean-square energy after ASR |
| `ms_orica` | Mean-square energy after ORICA |
| `pct_asr` | % energy retained after ASR, relative to IIR (`ms_asr / ms_iir × 100`; lower = more removed) |
| `pct_orica` | % energy retained after ORICA, relative to IIR (`ms_orica / ms_iir × 100`; lower = more removed) |

**IC class timeline (`{subject}_ic_class_timeline.png`):**

Generated automatically alongside each CSV. Shows how ORICA's online IC classifications evolve across the session:

- **X-axis** — IC index in fixed ORICA unmixing-matrix order (never reordered between snapshots)
- **Y-axis** — time in seconds; one row per ICLabel classification event (every `classify_interval_s` seconds; `0` = every chunk, which is the default in `reference.yaml`)
- **Cell color** — top-1 ICLabel class using the MNE-icalabel color convention (brain=blue, muscle=red, eog=green, ecg=pink, line\_noise=yellow, ch\_noise=orange, other=gray)

The plot reflects the live ORICA weights at each snapshot, not a post-hoc offline ICA.

**Expected runtime:** ~15–30 min per subject (offline ICA is the bottleneck).

---

## Step 3 — Aggregate cross-session results

```bash
python benchmarks/aggregate_results.py --run-dir benchmarks/results/run_20260527_120000
```

**What it does:**
- Reads all `*_ic_source_energy.csv` from the run directory
- Within each subject: takes **median** of `pct_asr` and `pct_orica` across all ICs of the same ICLabel class
- Across subjects: computes **mean ± SD** (population SD) per class
- Always shows all 7 ICLabel classes on the x-axis (classes with no ICs appear as NaN)

**Outputs (written to the same run directory):**

| File | Description |
|------|-------------|
| `cross_session_results.png` | Grouped bar chart: ASR vs IIR and ORICA vs IIR bars side-by-side per IC class |
| `cross_session_summary.csv` | Table: class, mean_pct_asr, sd_pct_asr, mean_pct_orica, sd_pct_orica, n_subjects |

---

## Single-subject quick run

For development or debugging, run one subject directly:

```bash
python benchmarks/run_validation.py --subjects s1 \
                                    --output-dir benchmarks/results/debug \
                                    --config benchmarks/config/reference.yaml
```

Produces `s1_ic_source_energy.csv` and `s1_ic_class_timeline.png` in the output directory.

---

## Analysis scripts (`benchmarks/analysis/`)

Post-hoc analysis tools that operate on the per-IC energy CSVs written by a
benchmark run. They never re-run the pipeline — any metric can be recomputed
from a finished run directory in seconds.

### Selectivity index (`selectivity_analysis.py`)

Computes the artifact–brain selectivity of each processing stage (overall and
per ICLabel class) for one run directory, and writes `selectivity_summary.csv`
next to the subject CSVs:

```bash
python benchmarks/analysis/selectivity_analysis.py --run-dir benchmarks/results/<run>
```

Sign convention: log power reduction is reported as
`R_k = 10*log10(P_IIR / P_stage)` — larger values mean stronger attenuation.

### Config comparison (`compare_configs.py`)

Statistically compares two finished run directories with paired Wilcoxon
signed-rank tests (per-subject pooled delta plus per-class median retention for
brain/eye/muscle/other; subjects missing a class are excluded pairwise):

```bash
python benchmarks/analysis/compare_configs.py     --run-a benchmarks/results/<runA> --label-a ref     --run-b benchmarks/results/<runB> --label-b tau10
```

Reports raw p-values and median-difference effect sizes for each measure.

---

## Known divergences from the original ORICA pipeline

| Aspect | Original | pyorica |
|--------|----------|---------|
| Bad-segment exclusion | Manual per-subject `EXCLUDE_TIME_RANGES_S` | Not implemented — noted as future milestone |
| 60 Hz notch filter | Separate online notch stage | Folded into IIR `h_freq=50.0` (no separate notch) |
| GUI / LSL streaming | Required for online run | Not required for benchmarking (uses `ArrayStream`) |

### Dry-electrode cued-artifact dataset (`yuan2019/`)

Scripts that run the pipeline on the Yuan 2019 dry-electrode cued-artifact
recordings (Cognionics Quick-30, 10 subjects, 29 scalp channels, 500 Hz) and
evaluate it per condition. **The dataset is unpublished and is not part of
this repository**; only the code is here. Extra dependencies: `pyxdf`,
`pandas`.

```bash
export PYORICA_YUAN2019_DATA=/path/to/raw      # sXX_eye.xdf, sXX_motion.xdf
# optional: export PYORICA_YUAN2019_RESULTS=/path/to/results
#           (default: benchmarks/results/, git-ignored)

# 0. marker timeline + channel QC (no pipeline run)
python benchmarks/analysis/yuan2019/yuan2019_qc.py

# 1. run the pipeline once per subject (reference config) and save the
#    IIR / ASR / full-pipeline streams, window-level ICLabel output and
#    ORICA mixing matrices, and a whole-session evaluation ICA
python benchmarks/analysis/yuan2019/yuan2019_primary.py            # --calib first120 (default)

# 2. evaluation ICA fitted separately per condition (no pipeline rerun)
python benchmarks/analysis/yuan2019/yuan2019_percond_ica.py
python benchmarks/analysis/yuan2019/yuan2019_percond_ica.py --describe
# per-block energies in the whole-session evaluation ICA (no pipeline rerun)
python benchmarks/analysis/yuan2019/yuan2019_by_condition.py

# 3. oddball ERPs at each pipeline stage (no pipeline rerun)
python benchmarks/analysis/yuan2019/yuan2019_erp_waves_fig.py Cz Pz
python benchmarks/analysis/yuan2019/yuan2019_erp_components_fig.py
python benchmarks/analysis/yuan2019/yuan2019_p300.py
python benchmarks/analysis/yuan2019/yuan2019_p300_fig.py
```

| Script | What it does |
|---|---|
| `yuan2019_qc.py` | xdf loader (`load`), marker pairing into condition blocks (`blocks`), per-channel QC tables |
| `yuan2019_primary.py` | Motion recording, 500 → 250 Hz, `benchmarks/config/reference.yaml`. Calibration variants (`--calib`): `first120` = first 120 s of the opening eyes-closed rest (causal, default); `eye_rest` = rest blocks of the separate eye recording; `eor_same` = eyes-open-rest blocks of the same recording (non-causal). `--part eye` runs the eye-artifact recording. Output: `<results>/yuan2019_primary_<calib>/{subj}_stages.npz`, `{subj}_windows.npz`, `{subj}_eval_ica.fif`, `yuan_retention_ics.csv` |
| `yuan2019_percond_ica.py` | For each subject and condition (`ecr` eyes-closed rest, `odd` seated oddball, `eor` eyes-open rest, `shh` head shake, `shv` head nod, `str` standing, `wlk` walk): concatenate that condition's IIR-stage blocks, fit extended Infomax (seed 42, max_iter 500), label with ICLabel, project the three streams through that unmixing, and write per-block component mean squares to `yuan_percond_ics.csv` |
| `yuan2019_by_condition.py` | Same per-block table as above but in the whole-session evaluation ICA fitted by `yuan2019_primary.py` (one decomposition per subject, as for the other datasets). Block boundaries from the recorded EEG time stamps. Output: `yuan_block_ics.csv`, `yuan_block_rms.csv` |
| `yuan2019_erp_waves_fig.py` | Auditory ERPs to the two tone types (`odd_0` 80%, `odd_1` 20%; called standard / target from that ratio) in the four blocks that contain tones (`odd`, `shh`, `shv`, `wlk`), at IIR / ASR / full-pipeline stage. Epochs −200..800 ms, baseline −200..0 ms, no trial rejection; subject average, then mean ± SEM across subjects. Output: `<results>/yuan2019_figures/erp_waves_{ch}.png` |
| `yuan2019_erp_components_fig.py` | Per-subject mean amplitude in N1 / P2 windows at Cz and a P3 window at Pz (centred on the seated grand-average peaks), by condition and stage. Output: `erp_components.png`, `erp_waves_{ch}_annot.png`, `yuan_erp_components.csv` |
| `yuan2019_p300.py` | Target-minus-standard difference wave at Pz per subject, condition and stage; amplitude = mean in 274–374 ms (window centred on the seated grand-average peak of the IIR stage), single-trial SD of that window mean over target trials. Output: `yuan_p300.csv`, `yuan_p300_waves.npz` |
| `yuan2019_p300_fig.py` | Figure from the two files above: across-subject median difference wave per condition, per-subject amplitude and single-trial SD by stage. Output: `<results>/yuan2019_figures/erp_diff_Pz.png` |

Tone onsets are converted to sample indices with the recorded EEG time stamps
(`marker_samples` in `yuan2019_erp_waves_fig.py`): the amplifier runs at about
500.02 Hz rather than the nominal 500 Hz, and `round(t * sfreq)` drifts by up to
60 ms over the 21-min recording. In the motion blocks every tone is also the
movement cue, so movement artifact is time-locked to the tone.

Retention of a component is `ms_asr / ms_iir` (ASR only) or
`ms_online / ms_iir` (full pipeline). Repeated blocks of a condition are
combined by their median, then components of a class by their median within
subject. Signal amplitude differs strongly between conditions, so retention
is reported per condition and not pooled over the session. One subject's
walking blocks (s08, signal lost) are excluded in the scripts.

### Cued-artifact dataset with hand annotations (`physiomotion/`)

Scripts that run the pipeline on PhysioMotion (OpenNeuro ds006386: 30
subjects, 59 EEG channels at 1000 Hz, six ~21-min runs each, 14 cued
artifact types with hand-annotated onsets and offsets) and evaluate it
against the annotations. **The dataset is not part of this repository**;
only the code is here. Extra dependency: `pandas`.

The analysis keeps the 24 PhysioMotion channels whose names match the
29-channel driving montage, resamples to 250 Hz, uses
`benchmarks/config/reference.yaml`, calibrates ASR and ORICA per run on the
annotated eyes-closed / eyes-open baselines, and excludes the first 8 min of
each run from all statistics (ORICA convergence).

```bash
export PYORICA_PHYSIOMOTION_DATA=/path/to/ds006386   # sub-N/eeg/*.edf, annotations/subN_run0R.csv
# optional: export PYORICA_PHYSIOMOTION_RESULTS=/path/to/results   (default: benchmarks/results/, git-ignored)
#           export PYORICA_PHYSIOMOTION_FIGS=/path/to/figures      (default: <results>/physiomotion_figures/)

# 1. online ICLabel output per 4-s window, all runs (pipeline run, resumable)
python benchmarks/analysis/physiomotion/physiomotion_multisubj.py
python benchmarks/analysis/physiomotion/physiomotion_per_cue.py        # no pipeline rerun

# 2. per-component energy retention, one run per subject (pipeline run, resumable)
python benchmarks/analysis/physiomotion/physiomotion_primary.py
python benchmarks/analysis/physiomotion/physiomotion_allclass_bars.py  # no pipeline rerun
python benchmarks/analysis/physiomotion/physiomotion_cache_figures.py  # no pipeline rerun

# 3. online vs batch ICA on the annotated channels (pipeline run, resumable)
python benchmarks/analysis/physiomotion/physiomotion_gt_duel.py --only 1 --dryrun   # event pairing only
python benchmarks/analysis/physiomotion/physiomotion_gt_duel.py
python benchmarks/analysis/physiomotion/physiomotion_gt_duel.py --agg
python benchmarks/analysis/physiomotion/physiomotion_gt_duel_splithalf.py
python benchmarks/analysis/physiomotion/physiomotion_gt_duel_fig.py
```

| Script | What it does |
|---|---|
| `pm_common.py` | Paths (environment variables above), the 29 driving channel names used for channel matching, and an ICLabel classifier that also records the mixing matrix of every window |
| `physiomotion_multisubj.py` | Runs the pipeline on every run and saves, per 4-s window and ORICA component, the top ICLabel class and its probability (`physiomotion_pilot/pm_sub{S}_run{R}.npz`). Compares the number of high-confidence muscle / eye flags in cued vs quiet windows per subject (`pm_multisubj_summary.csv`) |
| `physiomotion_per_cue.py` | Same window flags split by cued action (chew, swallow, eyebrow raise, tongue, head movement, ...) → `pm_per_cue_stats.csv` |
| `physiomotion_primary.py` | One run per subject: evaluation ICA (extended Infomax, seed 42) on the IIR stage, ICLabel labels, and per-component mean square after IIR / ASR / full pipeline → `physiomotion_primary/pm_retention_ics.csv` |
| `physiomotion_allclass_bars.py` | Retention per ICLabel class from that CSV |
| `physiomotion_cache_figures.py` | Three figures from saved results: same-rule batch vs online retention in the evaluation source space, component-level retention distributions, and detection latency (time from an annotated onset to the first high-confidence flag, against pseudo-onsets placed in quiet windows) |
| `physiomotion_gt_duel.py` | Online vs batch ICA scored on the channel signal, without any decomposition or classifier in the measure (see below) |
| `physiomotion_gt_duel_splithalf.py` | Cross-fitted and cost-matched variants of the annotation-guided reference |
| `physiomotion_gt_duel_fig.py` | Figure for the comparison |

**Measure used by `physiomotion_gt_duel.py`.** For every cued facial-muscle
event that overlaps no other annotation, `M` is the 20–45 Hz power on the
annotated channels during the event divided by the power on the same
channels in the nearest quiet window of equal length; the subject value is
the median over events. `M = 1` means the event is no longer visible in that
band; lower is better. All routes start from the same ASR output:

| Route | Components removed |
|---|---|
| `iir`, `asr` | none (stage outputs) |
| `batch_label` | batch ICA (extended Infomax on the whole ASR stage), every component with an artifact label |
| `batch_p07` | batch ICA, artifact label and probability ≥ 0.7 (the rule the online pipeline uses) |
| `online` | the online pipeline |
| `batch_oracle` | batch ICA with the components chosen **by looking at the annotations** (greedy: remove the component that lowers `M` most). This is an upper-bound reference, not a usable method; it tests whether the batch decomposition contains the cued muscle sources. The cost-matched variant must keep at least as much quiet-window broadband power as the online pipeline in that subject |

The same measure on cued head-movement events is the negative control, and
quiet-window broadband power relative to ASR is reported as the cost of each
route.
