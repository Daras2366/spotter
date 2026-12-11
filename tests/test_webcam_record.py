"""Camera recording contract without opening hardware."""

import csv
from pathlib import Path

import numpy as np
import pytest

from backend import webcam_record
from backend.webcam_replay import load_timestamps


def test_manifest_template_matches_recorder_schema():
    root = Path(__file__).resolve().parents[1]
    template = root / "docs/webcam_benchmark_manifest_template.csv"
    assert tuple(template.read_text(encoding="utf-8").strip().split(",")) == webcam_record.MANIFEST_FIELDS


def test_timestamp_sidecar_requires_sequential_monotonic_frames(tmp_path):
    path = tmp_path / "times.csv"
    path.write_text("frame_index,timestamp_ms\n0,0\n1,33\n", encoding="utf-8")
    assert load_timestamps(path) == [0, 33]
    path.write_text("frame_index,timestamp_ms\n0,0\n2,33\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sequential"):
        load_timestamps(path)


def test_record_preserves_camera_frames_and_anonymous_ids(monkeypatch, tmp_path):
    source = np.zeros((240, 320, 3), dtype=np.uint8)
    source[:, :40, 0] = 200  # Asymmetry makes an accidental mirror observable.
    written = []

    class Camera:
        def isOpened(self):
            return True

        def get(self, property_id):
            values = {webcam_record.cv2.CAP_PROP_FRAME_WIDTH: 320,
                      webcam_record.cv2.CAP_PROP_FRAME_HEIGHT: 240,
                      webcam_record.cv2.CAP_PROP_FPS: 30,
                      webcam_record.cv2.CAP_PROP_FOURCC: 0}
            return values[property_id]

        def read(self):
            return True, source.copy()

        def release(self):
            pass

    class Writer:
        def __init__(self, path, *_args):
            self.path = path

        def isOpened(self):
            return True

        def write(self, frame):
            written.append(frame.copy())

        def release(self):
            with open(self.path, "wb") as stream:
                stream.write(b"fake-avi")

    ticks = iter((0.0, 0.04, 0.08))
    monkeypatch.setattr(webcam_record.cv2, "VideoCapture", lambda *_args: Camera())
    monkeypatch.setattr(webcam_record.cv2, "VideoWriter", Writer)
    monkeypatch.setattr(webcam_record.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(webcam_record, "audible_cue", lambda _start: None)
    output = tmp_path / "raw" / "P001_R01.avi"
    manifest = tmp_path / "manifest.csv"
    report = webcam_record.record(camera_index=0, seconds=.07, output=output, manifest=manifest,
                                  participant_id="P001", session_id="S001", recording_id="P001_R01",
                                  scenario="normal", view="side_left", headless=True)
    assert report["width"] == 320 and report["height"] == 240
    assert report["frame_count"] == 2
    assert all(np.array_equal(frame, source) for frame in written)
    assert load_timestamps(output.with_suffix(".timestamps.csv")) == [40, 80]
    with manifest.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["participant_id"] == "P001" and row["split"] == "unassigned"
    assert row["recording_id"] == "P001_R01"


def test_capture_ids_reject_spaces(tmp_path):
    with pytest.raises(ValueError, match="IDs"):
        webcam_record.record(camera_index=0, seconds=1, output=tmp_path / "a.avi",
                             manifest=tmp_path / "manifest.csv", participant_id="Jane Doe",
                             session_id="S001", recording_id="R001", scenario="normal", view="side_left")


def test_manifest_keeps_participants_in_one_split(tmp_path):
    path = tmp_path / "manifest.csv"
    row = {name: "" for name in webcam_record.MANIFEST_FIELDS}
    row.update(participant_id="P001", session_id="S001", recording_id="R001", split="test")
    webcam_record.append_manifest(path, row)
    assert webcam_record.existing_participant_split(path, "P001", "S002", "R002") == "test"
    with pytest.raises(ValueError, match="Recording ID"):
        webcam_record.existing_participant_split(path, "P001", "S001", "R001")
    with pytest.raises(ValueError, match="session ID"):
        webcam_record.existing_participant_split(path, "P002", "S001", "R003")


def test_failed_camera_read_discards_incomplete_video(monkeypatch, tmp_path):
    class Camera:
        def isOpened(self): return True
        def get(self, prop):
            return {webcam_record.cv2.CAP_PROP_FRAME_WIDTH: 320,
                    webcam_record.cv2.CAP_PROP_FRAME_HEIGHT: 240,
                    webcam_record.cv2.CAP_PROP_FPS: 30,
                    webcam_record.cv2.CAP_PROP_FOURCC: 0}[prop]
        def read(self): return False, None
        def release(self): pass

    class Writer:
        def __init__(self, path, *_args): self.path = Path(path)
        def isOpened(self): return True
        def release(self): self.path.write_bytes(b"incomplete")

    monkeypatch.setattr(webcam_record.cv2, "VideoCapture", lambda *_args: Camera())
    monkeypatch.setattr(webcam_record.cv2, "VideoWriter", Writer)
    output = tmp_path / "raw" / "R001.avi"
    with pytest.raises(RuntimeError, match="read failed"):
        webcam_record.record(camera_index=0, seconds=1, output=output, manifest=tmp_path / "manifest.csv",
                             participant_id="P001", session_id="S001", recording_id="R001",
                             scenario="normal", view="side_left", headless=True)
    assert not output.exists()


def test_preview_countdown_records_unmirrored_frames_and_q_stops(monkeypatch, tmp_path):
    source = np.zeros((240, 320, 3), dtype=np.uint8)
    source[:, :20, 0] = 200
    written, shown, cues, captures = [], [], [], []

    class Camera:
        def isOpened(self): return True
        def get(self, prop):
            return {webcam_record.cv2.CAP_PROP_FRAME_WIDTH: 320,
                    webcam_record.cv2.CAP_PROP_FRAME_HEIGHT: 240,
                    webcam_record.cv2.CAP_PROP_FPS: 30,
                    webcam_record.cv2.CAP_PROP_FOURCC: 0}[prop]
        def read(self): return True, source.copy()
        def release(self): pass

    class Writer:
        def __init__(self, path, *_args): self.path = Path(path)
        def isOpened(self): return True
        def write(self, frame): written.append(frame.copy())
        def release(self): self.path.write_bytes(b"fake-avi")

    def capture(index, backend):
        captures.append((index, backend))
        return Camera()

    ticks = iter((0, 1, 2, 3, 4, 5, 6, 6.1))
    keys = iter((ord(" "), -1, -1, -1, -1, ord("q")))
    monkeypatch.setattr(webcam_record.cv2, "VideoCapture", capture)
    monkeypatch.setattr(webcam_record.cv2, "VideoWriter", Writer)
    monkeypatch.setattr(webcam_record.cv2, "namedWindow", lambda *_args: None)
    monkeypatch.setattr(webcam_record.cv2, "imshow", lambda _name, frame: shown.append(frame.copy()))
    monkeypatch.setattr(webcam_record.cv2, "waitKey", lambda _delay: next(keys))
    monkeypatch.setattr(webcam_record.cv2, "destroyWindow", lambda _name: None)
    monkeypatch.setattr(webcam_record.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(webcam_record, "audible_cue", lambda start: cues.append(start))
    output = tmp_path / "raw" / "R01.avi"
    result = webcam_record.record(camera_index=0, seconds=30, output=output,
                                  manifest=tmp_path / "manifest.csv", participant_id="P01",
                                  session_id="S01", recording_id="R01", scenario="normal",
                                  view="side_left")
    assert captures == [(0, webcam_record.cv2.CAP_MSMF)]
    assert cues == [True, False]
    assert result["frame_count"] == 1
    assert load_timestamps(output.with_suffix(".timestamps.csv")) == [100]
    assert len(written) == 1 and np.array_equal(written[0], source)
    assert shown[0][-1, -1, 0] == 200 and shown[0][-1, 0, 0] == 0
    assert len(shown) == 6  # Ready, four countdown frames, then recording indicator.


def test_q_in_preview_cancels_without_artifacts(monkeypatch, tmp_path):
    class Camera:
        def isOpened(self): return True
        def get(self, prop):
            return {webcam_record.cv2.CAP_PROP_FRAME_WIDTH: 320,
                    webcam_record.cv2.CAP_PROP_FRAME_HEIGHT: 240,
                    webcam_record.cv2.CAP_PROP_FPS: 30,
                    webcam_record.cv2.CAP_PROP_FOURCC: 0}[prop]
        def read(self): return True, np.zeros((240, 320, 3), dtype=np.uint8)
        def release(self): pass

    monkeypatch.setattr(webcam_record.cv2, "VideoCapture", lambda *_args: Camera())
    monkeypatch.setattr(webcam_record.cv2, "namedWindow", lambda *_args: None)
    monkeypatch.setattr(webcam_record.cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(webcam_record.cv2, "waitKey", lambda _delay: ord("q"))
    monkeypatch.setattr(webcam_record.cv2, "destroyWindow", lambda _name: None)
    output = tmp_path / "raw" / "R01.avi"
    with pytest.raises(webcam_record.RecordingCancelled):
        webcam_record.record(camera_index=0, seconds=30, output=output,
                             manifest=tmp_path / "manifest.csv", participant_id="P01",
                             session_id="S01", recording_id="R01", scenario="normal",
                             view="side_left")
    assert not output.exists()
    assert not (tmp_path / "manifest.csv").exists()
