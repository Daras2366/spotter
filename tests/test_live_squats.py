import tempfile
import unittest
from pathlib import Path

from squat_replay import replay, synthetic_cycle
from spotter_ml.exercises.squat.tasks_full import HeelLiftResearch, sample_indices
from spotter_ml.exercises.squat.tracker import Observation, Phase, Repetition, Settings, SquatTracker


class SquatTrackerTests(unittest.TestCase):
    def test_phases_and_pauses(self):
        tracker = SquatTracker(Settings(smoothing_ms=0))
        sequence = [(0, 170), (100, 150), (250, 95), (450, 95), (650, 110),
                    (750, 135), (850, 166), (950, 170), (1100, 170)]
        phases = []
        reps = []
        for timestamp, angle in sequence:
            rep = tracker.update(Observation(timestamp, angle, None))
            phases.append(tracker.phase)
            if rep:
                reps.append(rep)
        self.assertEqual(phases, [Phase.STANDING, Phase.DESCENDING, Phase.DESCENDING,
                                  Phase.BOTTOM, Phase.ASCENDING, Phase.ASCENDING,
                                  Phase.COMPLETED, Phase.STANDING, Phase.STANDING])
        self.assertEqual(len(reps), 1)
        self.assertEqual((reps[0].id, reps[0].duration_ms, reps[0].valid_ratio), (1, 850, 1))

    def test_minor_motion_and_partial(self):
        tracker, reps = replay(Observation(i * 100, angle, None) for i, angle in enumerate(
            [170, 164, 169, 170, 170, 150, 140, 140, 154, 168, 170]))
        self.assertEqual((len(reps), tracker.partials), (0, 1))

    def test_idle_arms_steps_turns_and_small_bends_do_not_make_partials(self):
        tracker = SquatTracker(Settings(smoothing_ms=0))
        angles = [170, 170, 170, 159, 151, 164, 170, 170,
                  149, 145, 166, 170, 170, 170]
        for index, angle in enumerate(angles):
            tracker.update(Observation(index * 100, angle, None))
        self.assertEqual((tracker.count, tracker.partials), (0, 0))

    def test_one_visible_knee_can_complete_squat(self):
        tracker = SquatTracker(Settings(smoothing_ms=0))
        for index, angle in enumerate((170, 150, 125, 95, 95, 115, 140, 168, 170)):
            tracker.update(Observation(index * 100, angle, None))
        self.assertEqual((tracker.count, tracker.partials), (1, 0))

    def test_tempos_and_variable_timestamps(self):
        for tempo in (0.42, 1, 3):
            observations = [item for i, item in enumerate(synthetic_cycle(17, tempo))
                            if i % 3 != 1]
            tracker, reps = replay(observations)
            live = SquatTracker()
            direct = [rep for item in observations if (rep := live.update(item)) is not None]
            self.assertEqual(reps, direct)
            self.assertEqual((live.count, tracker.count, tracker.partials), (1, 1, 0))

    def test_tracking_gaps_and_reset(self):
        tracker = SquatTracker()
        for item in synthetic_cycle():
            if 750 < item.timestamp_ms < 900:
                item = Observation(item.timestamp_ms, None, None)
            tracker.update(item)
        self.assertEqual((tracker.count, tracker.partials), (1, 0))
        tracker.update(Observation(3400, 100, 100))
        tracker.update(Observation(3500, None, None))
        tracker.update(Observation(4050, None, None))
        tracker.update(Observation(4200, 95, None))
        tracker.update(Observation(4300, 170, None))
        tracker.update(Observation(4450, 170, None))
        self.assertEqual((tracker.count, tracker.partials, tracker.phase), (1, 1, Phase.STANDING))
        tracker.reset()
        self.assertEqual((tracker.count, tracker.partials, tracker.phase), (0, 0, Phase.WAITING))
        tracker.update(Observation(0, 170, None))
        with self.assertRaises(ValueError):
            tracker.update(Observation(0, 170, None))

    def test_fast_turn_without_pause_and_bounded_incomplete_attempt(self):
        tracker = SquatTracker(Settings(smoothing_ms=0, max_duration_ms=900))
        for timestamp, angle in [(0, 170), (100, 150), (200, 95), (300, 122), (400, 168)]:
            tracker.update(Observation(timestamp, angle, angle))
        self.assertEqual(tracker.count, 1)
        for timestamp, angle in [(500, 145), (700, 95), (1000, 95), (1450, 95), (1550, 170)]:
            tracker.update(Observation(timestamp, angle, angle))
        self.assertEqual((tracker.count, tracker.partials), (1, 1))


    def test_replay_scores_extra_events_anywhere_in_annotated_clip(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("requires the project dependencies")

        from squat_replay import evaluate

        reps = [Repetition(i, (Observation(end, 170, None),))
                for i, end in enumerate((100, 1020, 1750, 3100), 1)]
        result = evaluate(reps, [1000, 1800, 2600], 100)
        self.assertEqual((result["matched"], result["missed"], result["extra"]), (2, 1, 2))
        self.assertEqual((result["precision"], result["recall"], result["count_mae"]), (0.5, 2 / 3, 1))


class ResearchGateTests(unittest.TestCase):
    def test_missing_and_unsupported(self):
        rep = Repetition(3, (Observation(0, 170, None),))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pose = root / "full.task"
            self.assertEqual(HeelLiftResearch("front", pose, root).assess(rep).reason,
                             "explicit side view required")
            self.assertIn("pose bundle missing", HeelLiftResearch("side", pose, root).assess(rep).reason)
            pose.write_bytes(b"fixture")
            self.assertIn("classifier or manifest missing",
                          HeelLiftResearch("side", pose, root).assess(rep).reason)

    def test_insufficient_quality_and_rep_association(self):
        research = HeelLiftResearch("unspecified")
        research.frozen = {"heel_lift": object()}
        for number in (3, 4):
            result = research.assess(Repetition(number, (Observation(0, None, None),)))
            self.assertEqual(result.rep_id, number)
            self.assertEqual(result.reason, "insufficient tracking observations")
            self.assertIsNone(result.score)

    def test_completed_cycle_keeps_already_captured_future_frames(self):
        import numpy as np

        research = HeelLiftResearch("front")
        research.frozen = {"heel_lift": object()}
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        for timestamp in (0, 33, 66, 99):
            research.capture(timestamp, frame)
        research.retain_from(66)
        self.assertEqual([timestamp for timestamp, _ in research.frames], [66, 99])
        self.assertEqual(research.bytes, 2 * frame.nbytes)

    def test_offline_grid_and_variable_capture(self):
        ideal = [round(i * 1000 / 30) for i in range(61)]
        self.assertEqual(sample_indices(ideal, 0, 2000), list(range(60)))
        jittered = [value + (i % 5 - 2 if 0 < i < 60 else 0)
                    for i, value in enumerate(ideal)]
        self.assertEqual(sample_indices(jittered, 0, 2000), list(range(60)))
        measured = [round(i * 1000 / 29.7) for i in range(61)]
        self.assertEqual(sample_indices(measured, measured[0], measured[-1] + 33), list(range(61)))
        burst = ideal.copy()
        burst[20] = burst[19] + 12  # Delivery jitter; no frame was invented or dropped.
        burst[21] = burst[20] + 49
        self.assertEqual(sample_indices(burst, 0, 2000), list(range(60)))
        with self.assertRaisesRegex(ValueError, "cadence"):
            sample_indices(measured[:20] + measured[21:], measured[0], measured[-1] + 33)
        with self.assertRaisesRegex(ValueError, "cadence"):
            sample_indices(ideal[::2], 0, 2000)
        with self.assertRaisesRegex(ValueError, "buffer"):
            sample_indices(ideal[1:], 0, 2000)

        self.assertGreaterEqual(HeelLiftResearch("front").max_bytes, 79 * 1080 * 1920 * 3)


    def test_live_features_equal_offline_for_30hz_fixture(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires the project dependencies")

        from unittest.mock import patch

        from dataset_audit.rehab26_prepare import FEATURES
        from spotter_ml.core.pose_detector import Landmark, PoseFrame
        from squat_errors.independent import target_columns
        from squat_errors.video_test import assess_pose, normalized_pose_array

        names = tuple(f"{feature}_{stat}" for feature in FEATURES
                      for stat in ("min", "max", "mean", "range", "valid_ratio")) + ("duration_s",)
        order = [names[i] for i in target_columns(names, "heel_lift")]
        vectors = []

        class Model:
            n_features_in_ = len(order)

            def predict_proba(self, values):
                vectors.append(values.copy())
                return np.array([[0.2, 0.8]])

        class Detector:
            def __init__(self, path):
                self.timestamps = []

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def detect(self, frame, timestamp):
                self.timestamps.append(timestamp)
                return pose(timestamp, int(frame[0, 0, 0]))

        def pose(timestamp, index):
            points = [Landmark(0.5, 0.5, 0, 0)] * 33
            for offset, x in enumerate((0.4, 0.6)):
                points[11 + offset] = Landmark(x, 0.2, 0, 1)
                points[23 + offset] = Landmark(x, 0.45, 0, 1)
                points[25 + offset] = Landmark(x + index / 1000, 0.65, 0, 1)
                points[27 + offset] = Landmark(x, 0.8, 0, 1)
                points[29 + offset] = Landmark(x - 0.02, 0.82, 0, 1)
                points[31 + offset] = Landmark(x + 0.04, 0.82, 0, 1)
            return PoseFrame(timestamp, tuple(points), ())

        research = HeelLiftResearch("side")
        research.frozen = {"heel_lift": (Model(), {
            "view": "side", "feature_order": order, "threshold": 0.7,
            "positive_source_class": "ERR_LIFTED_HEELS",
        })}
        ticks = [round(i * 1000 / 30) for i in range(31)]
        for i, timestamp in enumerate(ticks):
            research.capture(timestamp, np.full((10, 20, 3), i, dtype=np.uint8))
        rep = Repetition(7, tuple(Observation(t, 140, None) for t in ticks))
        with patch("spotter_ml.core.pose_detector.PoseDetector", Detector):
            feedback = research.assess(rep)
        self.assertEqual((feedback.rep_id, feedback.status, feedback.score),
                         (7, "source criterion detected", 0.8))
        offline = np.array([normalized_pose_array(pose(t, i)) for i, t in enumerate(ticks)])
        assess_pose(offline, 20, 10, 30, "side", research.frozen)
        np.testing.assert_array_equal(vectors[0], vectors[1])
        self.assertEqual(vectors[0][0, order.index("duration_s")], 31 / 30)

        research.clear()
        self.assertEqual(research.assess(rep).reason, "capture buffer incomplete")


    def test_reset_discards_in_flight_feedback(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires the project dependencies")

        from concurrent.futures import Future

        from spotter_ml.exercises.squat.live import LiveSquats
        from spotter_ml.core.pose_detector import PoseFrame
        from spotter_ml.exercises.squat.tasks_full import Feedback

        live = LiveSquats("front", 0.6)
        try:
            live.pending = Future()
            live.feedback = Feedback(1, status="assessment pending")
            live.reset()
            live.pending.set_result(Feedback(1, status="source criterion detected", score=0.8))
            live.update(PoseFrame(0, (), ()), np.zeros((10, 20, 3), dtype=np.uint8))
            self.assertIsNone(live.feedback)
            self.assertIsNone(live.pending)
            self.assertEqual(live.tracker.count, 0)
        finally:
            live.close()


if __name__ == "__main__":
    unittest.main()
