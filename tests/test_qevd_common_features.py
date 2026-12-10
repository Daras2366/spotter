"""QEVD deployment feature geometry and sampling-contract checks."""

import numpy as np
import pytest

from dataset_audit.qevd_common_features import NAMES, REDUCED, build
from dataset_audit.qevd_pose import SCHEMA


def fake_cache():
    pose = np.full((7, 33, 5), np.nan, dtype=np.float32)
    for joint, xy in ((11, (.4, .2)), (23, (.4, .5)), (25, (.5, .7)), (27, (.55, .9))):
        pose[:, joint, :2] = xy
        pose[:, joint, 3:] = 1
    return {"schema": SCHEMA, "estimator": "lite", "width": 640, "height": 360,
            "timestamp_ms": np.arange(7) * 33, "normalized": pose}


def test_aspect_corrected_hip_angle_and_footless_feature_parity():
    cache = fake_cache()
    full = build(cache)
    footless = build(cache, footless=True)
    assert len(full) == len(NAMES)
    # Shoulder-to-hip is vertical; hip-to-knee is (.1 * 640, .2 * 360) pixels.
    expected_flexion = np.degrees(np.arctan2(.1 * 640, .2 * 360))
    assert full[NAMES.index("hip_flexion_p50")] == pytest.approx(expected_flexion, abs=.1)
    np.testing.assert_allclose(full[REDUCED], footless[REDUCED], equal_nan=True)
    assert np.isnan(footless[NAMES.index("knee_flexion_p50")])


def test_sampling_rejects_fabricated_observation_rate():
    cache = fake_cache()
    assert len(build(cache, target_fps=10)) == len(NAMES)
    with pytest.raises(ValueError, match="exceeds actual observations"):
        build(cache, target_fps=60)
