"""Regression checks for source-specific experimental form gating."""

from spotter_ml.core.pose_detector import Landmark, PoseFrame
from spotter_ml.exercises.squat.experimental import ExperimentalSquatForm
from spotter_ml.core.camera_view import ViewEligibility, classify_view
from spotter_ml.exercises.squat.tracker import Observation, Repetition
from spotter_ml.exercises.squat.live import LiveSquats
from backend.runtime import detector_result
import numpy as np


def pose(feet=True):
    points = [Landmark(.5, .5, 0, 0) for _ in range(33)]
    coords = {0: (.63, .15), 11: (.49, .25), 12: (.51, .25), 23: (.49, .5), 24: (.51, .5),
              25: (.49, .7), 26: (.51, .7), 27: (.49, .9), 28: (.51, .9),
              29: (.42, .92), 30: (.58, .92), 31: (.46, .94), 32: (.54, .94)}
    for index, (x, y) in coords.items():
        points[index] = Landmark(x, y, 0, 1 if feet or index < 27 else 0)
    return PoseFrame(0, tuple(points), ())


def test_missing_feet_abstain_independently_and_reset():
    form = ExperimentalSquatForm("side")
    for _ in range(5):
        form.update_frame(pose(feet=False), 640, 480, "DESCENDING")
    assert form.calls["back"] == 3
    assert form.back.score is not None
    assert form.heel.status == "UNABLE"
    assert form.calls["heel"] == 0
    form.update_frame(pose(feet=True), 640, 480, "ASCENDING")
    assert form.calls["heel"] == 1
    form.reset()
    assert form.calls == {"depth": 0, "back": 0, "heel": 0}
    assert form.back.score is None


def test_idle_does_not_run_static_models():
    form = ExperimentalSquatForm("side")
    for _ in range(3):
        form.update_frame(pose(), 640, 480, "STANDING")
    assert form.calls["back"] == form.calls["heel"] == 0
    assert form.back.status == form.heel.status == "WAITING"


def test_side_view_recovery_and_front_abstention():
    side = pose()
    points = list(side.normalized)
    for i, x in ((11, .4), (12, .6), (23, .43), (24, .57), (0, .5)):
        old = points[i]
        points[i] = Landmark(x, old.y, old.z, old.visibility)
    front = PoseFrame(0, tuple(points), ())
    assert classify_view(side, 640, 480) == "SIDE_RIGHT"
    flipped = PoseFrame(0, tuple(Landmark(1 - p.x, p.y, p.z, p.visibility)
                                 for p in side.normalized), ())
    assert classify_view(flipped, 640, 480) == "SIDE_LEFT"
    assert classify_view(front, 640, 480) == "FRONT"
    view = ViewEligibility()
    for _ in range(3):
        view.update(side, 640, 480)
    assert view.side
    view.update(front, 640, 480)
    assert not view.side
    for _ in range(2):
        view.update(front, 640, 480)
    assert view.current == "FRONT"


def test_live_front_turn_stops_form_models():
    form = ExperimentalSquatForm("side")
    side = pose()
    points = list(side.normalized)
    for i, x in ((11, .4), (12, .6), (23, .43), (24, .57), (0, .5)):
        old = points[i]
        points[i] = Landmark(x, old.y, old.z, old.visibility)
    front = PoseFrame(0, tuple(points), ())
    for _ in range(5):
        form.update_frame(side, 640, 480, "DESCENDING")
    before = form.calls.copy()
    form.update_frame(front, 640, 480, "DESCENDING")
    assert form.back.status == form.heel.status == "UNABLE"
    assert form.calls == before
    form.update_frame(front, 640, 480, "STANDING")
    assert form.back.status == form.heel.status == "UNABLE"


def test_short_rep_runs_real_fast_model_without_repeated_frames():
    form = ExperimentalSquatForm("side")
    source = pose()
    samples = tuple(Observation(i * 80, 170 - 5 * min(i, 9 - i), None,
                                PoseFrame(i * 80, source.normalized, ())) for i in range(10))
    form.update_rep(Repetition(7, samples), 640, 480)
    assert form.depth_model_used == "ALEX fast"
    assert form.depth.rep_id == 7 and form.depth.score is not None
    assert form.calls["depth"] == 1
    form.update_rep(Repetition(8, samples[:7]), 640, 480)
    assert form.depth.status == "UNABLE"
    assert form.calls["depth"] == 1


def test_sidebar_preserves_camera_pixels_and_reset():
    app = LiveSquats("side", .6, experimental_form=True)
    frame = np.full((480, 640, 3), 123, dtype=np.uint8)
    try:
        result = app.draw(frame.copy(), 12.5, raw_fps=15)
        assert result.shape == (480, 1060, 3)
        assert np.array_equal(result[:, :640], frame)
        app.toggle_diagnostics()
        detailed = app.draw(frame.copy(), 12.5, raw_fps=15)
        assert not np.array_equal(result[:, 640:], detailed[:, 640:])
        app.experimental.window_id = 4
        app.reset()
        assert app.experimental.window_id == 0
    finally:
        app.close()


def test_heel_hysteresis_requires_sustained_change():
    form = ExperimentalSquatForm("side")
    assert [form._heel_status(.8) for _ in range(3)] == ["OBSERVING", "OBSERVING", "SOURCE ERROR"]
    assert form._heel_status(.2) == "SOURCE ERROR"
    assert form._heel_status(.5) == "SOURCE ERROR"
    assert [form._heel_status(.2) for _ in range(3)][-1] == "SOURCE GOOD"


def test_cropped_foot_abstains_without_blocking_back():
    form = ExperimentalSquatForm("side")
    original = pose()
    points = list(original.normalized)
    for index in (29, 30, 31, 32):
        old = points[index]
        points[index] = Landmark(old.x, .995, old.z, old.visibility)
    cropped = PoseFrame(0, tuple(points), ())
    for _ in range(5):
        form.update_frame(cropped, 640, 480, "DESCENDING")
    assert form.heel.status == "UNABLE"
    assert form.calls["heel"] == 0
    assert form.calls["back"] > 0


def test_held_prediction_is_not_fresh_web_warning():
    from spotter_ml.exercises.squat.experimental import Assessment
    form = ExperimentalSquatForm("side")
    form.window_id = 2
    form.back = Assessment("SOURCE ERROR", "last moving pose", .95)
    value = detector_result(form.back, "back", form)
    assert value["state"] == "waiting"
    assert value["label"] is None and value["score"] is None
    assert value["window_id"] == 2


def test_depth_abstains_when_bottom_landmarks_are_missing():
    form = ExperimentalSquatForm("side")
    source = pose()
    points = list(source.normalized)
    for index in (23, 24, 25, 26):
        old = points[index]
        points[index] = Landmark(old.x, old.y, old.z, 0)
    obscured = PoseFrame(0, tuple(points), ())
    angles = (170, 150, 130, 100, 80, 100, 130, 150, 165, 170)
    samples = tuple(Observation(i * 80, angle, angle,
                                PoseFrame(i * 80, (obscured if i == 4 else source).normalized, ()))
                    for i, angle in enumerate(angles))
    form.update_rep(Repetition(9, samples), 640, 480)
    assert form.depth.status == "UNABLE"
    assert "lowest position" in form.depth.reason
    assert form.calls["depth"] == 0
