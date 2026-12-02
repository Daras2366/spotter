"""Participant-grouped splits, applied before making training windows."""

from __future__ import annotations

import random


def split_participants(person_ids: list[int], test_fraction: float = 0.2, seed: int = 42) -> dict[str, list[int]]:
    """Return disjoint train/test participant IDs, deterministically for a seed."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    unique = sorted(set(person_ids))
    if len(unique) < 2:
        raise ValueError("At least two participants are required")
    random.Random(seed).shuffle(unique)
    count = min(len(unique) - 1, max(1, round(len(unique) * test_fraction)))
    return {"train": sorted(unique[count:]), "test": sorted(unique[:count])}
