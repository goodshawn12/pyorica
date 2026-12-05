# -*- coding: utf-8 -*-
"""Shared paths and helpers for the PhysioMotion analysis scripts.

Dataset: PhysioMotion, OpenNeuro ds006386 (30 subjects, 59 EEG channels at
1000 Hz, six ~21-min runs each, 14 cued artifact types with hand-annotated
onsets/offsets). The dataset is not part of this repository.

Expected layout under PYORICA_PHYSIOMOTION_DATA:
    sub-<N>/eeg/*.edf                     raw recordings (BIDS)
    annotations/sub<N>_run0<R>.csv        columns: channel,start_time,
                                          stop_time,label

Environment variables:
    PYORICA_PHYSIOMOTION_DATA      dataset root (required to run a pipeline
                                   script; default <repo>/data/physiomotion)
    PYORICA_PHYSIOMOTION_RESULTS   results root (default
                                   <repo>/benchmarks/results)
    PYORICA_PHYSIOMOTION_FIGS      figure folder (default
                                   <results>/physiomotion_figures)

Channels: the analysis keeps the PhysioMotion channels whose names match the
29-channel driving montage below (case-insensitive). 24 of the 29 exist in
PhysioMotion; T3/T4/T5/T6 are named T7/T8/P7/P8 there and CPz is absent, so
those five are not used.
"""
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("PYORICA_PHYSIOMOTION_DATA",
                           REPO / "data" / "physiomotion"))
RESULTS = Path(os.environ.get("PYORICA_PHYSIOMOTION_RESULTS",
                              REPO / "benchmarks" / "results"))
FIGS = Path(os.environ.get("PYORICA_PHYSIOMOTION_FIGS",
                           RESULTS / "physiomotion_figures"))
REF_CFG = REPO / "benchmarks" / "config" / "reference.yaml"

DRIVING_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "F4", "F8", "FT7", "FC3", "FCz", "FC4", "FT8",
    "T3", "C3", "Cz", "C4", "T4", "TP7", "CP3", "CPz", "CP4", "TP8", "T5",
    "P3", "Pz", "P4", "T6", "O1", "Oz", "O2",
]


def driving_channel_names():
    """Lower-cased names of the 29-channel driving montage."""
    return {n.lower() for n in DRIVING_CHANNELS}


def _topo_recording_classifier():
    import sys
    sys.path.insert(0, str(REPO))
    from pyorica.pipeline.classify import ICLabelClassifier

    class TopoRecordingClassifier(ICLabelClassifier):
        """ICLabelClassifier that also keeps the mixing matrix of every
        window that produced a snapshot (short final chunks are skipped
        upstream, so the two lists stay index-aligned)."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.mixings = []

        def __call__(self, data, sources, unmixing, mixing, sfreq):
            n_before = len(self.snapshots)
            mask = super().__call__(data, sources, unmixing, mixing, sfreq)
            if len(self.snapshots) > n_before:
                self.mixings.append(
                    np.asarray(mixing, dtype=np.float64).copy())
            return mask

    return TopoRecordingClassifier


def __getattr__(name):
    # Imported lazily so the figure scripts (which only need the paths) do
    # not pull in the pipeline and its heavy dependencies.
    if name == "TopoRecordingClassifier":
        cls = _topo_recording_classifier()
        globals()[name] = cls
        return cls
    raise AttributeError(name)
