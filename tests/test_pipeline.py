"""Tests for counting, drawing and video handling. They use stand-in detector and
tracker objects, so they run without YOLO or Deep SORT.

Run:  pip install pytest   then   python -m pytest
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (Detection, ObjectStats, TrackedObject, clip_box,  # noqa: E402
                   is_valid_frame, resize_to_width)
from video_processor import FramePipeline, Settings, VideoError, VideoJob  # noqa: E402


def det(name="person"):
    return Detection((10, 30, 60, 90), 0.9, 0, name)


def track(track_id="1", name="person", detected=True):
    return TrackedObject(track_id, (10, 30, 60, 90), name, 0.9 if detected else None,
                         detected, 0 if detected else None)


class FakeDetector:
    def detect(self, frame, *args):
        return [det()]


class FakeTracker:
    def update(self, detections, frame):
        return [track()]


def test_same_id_is_counted_once():
    stats = ObjectStats()
    for _ in range(50):
        stats.update([det()], [track("1")])
    stats.update([det(), det()], [track("1"), track("2", "car")])
    assert stats.unique_total == 2
    assert stats.unique_counts == {"person": 1, "car": 1}
    assert stats.current_counts == {"person": 2}


def test_class_flicker_does_not_add_objects():
    stats = ObjectStats()
    for name in ["car", "car", "truck", "car"]:
        stats.update([det(name)], [track("7", name)])
    assert stats.unique_counts == {"car": 1}


def test_lost_track_and_empty_frame():
    stats = ObjectStats()
    stats.update([], [track(detected=False)])
    assert (stats.detected_now, stats.unique_total, stats.current_counts) == (0, 0, {})


def test_boxes_and_frames():
    assert clip_box((-5, -5, 500, 500), 100, 80) == (0, 0, 100, 80)
    assert clip_box((200, 10, 300, 20), 100, 80) is None
    assert not is_valid_frame(None)
    assert not is_valid_frame(np.zeros((0, 0, 3), np.uint8))
    assert resize_to_width(np.zeros((721, 1281, 3), np.uint8), 640).shape[:2] == (360, 640)


@pytest.mark.parametrize("suffix", [".mp4", ".avi", ".mov"])
def test_video_is_processed_and_saved(tmp_path, suffix):
    source = tmp_path / f"in{suffix}"
    codec = "MJPG" if suffix == ".avi" else "mp4v"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*codec), 10, (160, 120))
    for _ in range(12):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()

    pipeline = FramePipeline(FakeDetector(), FakeTracker(), Settings())
    with VideoJob(source, tmp_path / "out.mp4", pipeline) as job:
        assert len(list(job.run())) == 12
    assert job.output_path.stat().st_size > 0
    assert pipeline.stats.unique_total == 1
    assert not list(tmp_path.glob("*.raw.mp4"))


def test_stopping_early_still_saves_a_video(tmp_path):
    source = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for _ in range(12):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()

    pipeline = FramePipeline(FakeDetector(), FakeTracker(), Settings())
    job = VideoJob(source, tmp_path / "out.mp4", pipeline)
    with pytest.raises(KeyboardInterrupt):
        with job:
            for _ in job.run():
                raise KeyboardInterrupt
    assert job.processed == 1 and job.output_path.exists()


def test_bad_files_are_rejected(tmp_path):
    for name in ["a.mkv", "broken.mp4"]:
        path = tmp_path / name
        path.write_bytes(b"not a video")
        with pytest.raises(VideoError):
            with VideoJob(path, tmp_path / "o.mp4", None) as job:
                list(job.run())
