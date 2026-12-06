"""Load only the original Phase 6 development participants for Phase 6C."""

from __future__ import annotations

import json

from training.experiment import PROCESSED, REPORTS, ROOT, verify_source_annotations
from training.windows import VideoSequence, load_sequence


def load_development() -> list[VideoSequence]:
    split = json.loads((REPORTS / "split.json").read_text(encoding="utf-8"))
    development = set(split["development_participants"])
    held_out = set(split["held_out_test_participants"])
    if development != {1, 3, 4, 6, 7, 8, 9} or held_out != {2, 5}:
        raise ValueError("Expected the frozen Phase 6 participant split")
    sequences = []
    reports = {}
    for directory in sorted(PROCESSED.glob("PM_*_Camera17")):
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if int(report["person_id"]) not in development:
            continue  # Do not open held-out feature arrays or annotations.
        seq = load_sequence(directory)
        sequences.append(seq)
        reports[seq.video_id] = report
    if len(sequences) != 7 or {seq.person_id for seq in sequences} != development:
        raise ValueError("Expected exactly one Camera17 video for each development person")
    verify_source_annotations(sequences, ROOT / "data/raw/rehab24_6/Segmentation.csv", reports)
    # Preserve Phase 6's directory order: changing training-row order changes
    # Random Forest bootstrap samples even with the same random seed.
    return sequences
