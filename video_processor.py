"""Reads frames from a webcam or video file and runs detection + tracking on them."""

from __future__ import annotations

import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from utils import (SUPPORTED_VIDEO_TYPES, ObjectStats, annotate, is_valid_frame,
                   resize_to_width)


class VideoError(RuntimeError):
    """Raised with a readable message for webcam and video file problems."""


@dataclass
class Settings:
    confidence: float = 0.4
    classes: list[int] | None = None  # None means all categories
    image_size: int = 640
    max_width: int = 960
    show_predicted: bool = False


class FramePipeline:
    """detect -> track -> count -> draw, for one frame at a time."""

    def __init__(self, detector, tracker, settings: Settings) -> None:
        self.detector = detector
        self.tracker = tracker
        self.settings = settings
        self.stats = ObjectStats()
        self.fps = 0.0

    def process(self, frame):
        """Return the annotated BGR frame."""
        start = time.perf_counter()
        frame = resize_to_width(frame, self.settings.max_width)
        detections = self.detector.detect(
            frame, self.settings.confidence, self.settings.classes, self.settings.image_size)
        tracks = self.tracker.update(detections, frame)
        self.stats.update(detections, tracks)
        output = annotate(frame, detections, tracks, self.settings.show_predicted)

        instant = 1.0 / max(time.perf_counter() - start, 1e-6)
        self.fps = instant if self.fps == 0 else 0.9 * self.fps + 0.1 * instant  # smoothed
        return output


class Webcam:
    """A webcam that is always released, even if an error or Stop interrupts the loop."""

    def __init__(self, index: int = 0, mirror: bool = True) -> None:
        self.index = index
        self.mirror = mirror
        self._capture = None

    def __enter__(self) -> "Webcam":
        # DirectShow opens webcams more reliably on Windows.
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self._capture = cv2.VideoCapture(self.index, backend)
        if not self._capture.isOpened():
            self._capture.release()
            raise VideoError(
                f"Could not open webcam {self.index}. Close other apps using the camera, "
                "allow camera access in Windows privacy settings, or try another camera number.")
        return self

    def __exit__(self, *exc_info) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def frames(self, max_failures: int = 30):
        failures = 0
        while True:
            ok, frame = self._capture.read()
            if not ok or not is_valid_frame(frame):
                failures += 1
                if failures >= max_failures:
                    raise VideoError("The webcam stopped sending frames. Reconnect it and retry.")
                time.sleep(0.05)
                continue
            failures = 0
            yield cv2.flip(frame, 1) if self.mirror else frame


class VideoJob:
    """Processes one video file and writes an annotated copy.

    Usage:
        with VideoJob(source, destination, pipeline) as job:
            for frame in job.run():
                ...
        job.output_path  # finished file (also valid if you stopped early)
    """

    def __init__(self, source: Path, destination: Path, pipeline: FramePipeline) -> None:
        self.source = Path(source)
        self.destination = Path(destination)
        self.pipeline = pipeline
        self.output_path: Path | None = None
        self.browser_playable = False
        self.total_frames = 0
        self.processed = 0
        self.fps = 30.0
        self._capture = None
        self._writer = None
        self._raw_path = self.destination.with_suffix(".raw.mp4")

    def __enter__(self) -> "VideoJob":
        if self.source.suffix.lower().lstrip(".") not in SUPPORTED_VIDEO_TYPES:
            raise VideoError("Unsupported video format. Please use MP4, AVI or MOV.")
        self._capture = cv2.VideoCapture(str(self.source))
        if not self._capture.isOpened():
            self._capture.release()
            raise VideoError("The video could not be opened. It may be corrupt or use an "
                             "unsupported codec.")
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 30.0
        self.total_frames = max(0, int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        return self

    def run(self):
        """Yield annotated frames one at a time (the whole video is never held in memory)."""
        size = None
        while True:
            ok, frame = self._capture.read()
            if not ok:
                break
            if not is_valid_frame(frame):
                continue
            output = self.pipeline.process(frame)
            if self._writer is None:
                size = (output.shape[1], output.shape[0])
                self._writer = cv2.VideoWriter(
                    str(self._raw_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
                if not self._writer.isOpened():
                    raise VideoError("Could not create the output video file.")
            if (output.shape[1], output.shape[0]) != size:
                output = cv2.resize(output, size)
            self._writer.write(output)
            self.processed += 1
            yield output
        if self.processed == 0:
            raise VideoError("No readable frames were found in this video.")

    def __exit__(self, *exc_info) -> None:
        if self._capture is not None:
            self._capture.release()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            if self.processed:
                self._finalize()
        self._raw_path.unlink(missing_ok=True)

    def _finalize(self) -> None:
        """Convert to H.264 so that web browsers can play the result."""
        try:
            import imageio_ffmpeg
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                 "-i", str(self._raw_path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.destination)],
                check=True, capture_output=True)
            self.browser_playable = True
        except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError):
            # Keep the unconverted video: it still plays in VLC or Windows Media Player.
            self._raw_path.replace(self.destination)
        self.output_path = self.destination
