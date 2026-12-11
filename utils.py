"""Shared helpers: paths, constants, drawing, object counting and dependency checks.

This file deliberately has no dependency on YOLO, Deep SORT or Streamlit,
so it can be tested on its own.
"""

from __future__ import annotations

import importlib.util
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

SUPPORTED_VIDEO_TYPES = ("mp4", "avi", "mov")

# The 80 classes of the COCO dataset, in the order the pretrained YOLOv8 models use.
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# Module name -> package name used with pip.
REQUIRED_PACKAGES = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "PIL": "Pillow",
    "ultralytics": "ultralytics",
    "torch": "torch",
    "torchvision": "torchvision",
    "deep_sort_realtime": "deep-sort-realtime",
}


@dataclass
class Detection:
    """One object found by YOLO in one frame. The box is (x1, y1, x2, y2) in pixels."""

    box: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str


@dataclass
class TrackedObject:
    """One confirmed Deep SORT track in one frame."""

    track_id: str
    box: tuple[int, int, int, int]
    class_name: str
    confidence: float | None  # None when the position is only predicted
    detected: bool            # True if YOLO saw the object in this frame
    detection_index: int | None = None


def missing_packages() -> list[str]:
    """Return the pip names of required packages that are not installed."""
    return [pip for module, pip in REQUIRED_PACKAGES.items()
            if importlib.util.find_spec(module) is None]


def clip_box(box, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Keep a box inside the frame. Returns None if nothing is left of it."""
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return x1, y1, x2, y2


def is_valid_frame(frame) -> bool:
    """A usable frame is a non-empty 3-channel image."""
    return (isinstance(frame, np.ndarray) and frame.ndim == 3
            and frame.shape[2] == 3 and frame.size > 0)


def color_for_id(track_id: str) -> tuple[int, int, int]:
    """Give every ID its own stable, bright BGR colour."""
    try:
        number = int(track_id)
    except ValueError:
        number = sum(map(ord, track_id))
    hue = (number * 47) % 180  # OpenCV hue range is 0-179
    pixel = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_box(frame, box, label: str, color, thickness: int = 2) -> None:
    """Draw a bounding box with a readable label (changes the frame in place)."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.55
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, 1)
    top = max(0, y1 - text_h - baseline - 4)
    cv2.rectangle(frame, (x1, top), (x1 + text_w + 6, top + text_h + baseline + 4), color, -1)
    cv2.putText(frame, label, (x1 + 3, top + text_h + 2), font, scale, (0, 0, 0), 1, cv2.LINE_AA)


def annotate(frame, detections, tracks, show_predicted: bool = False):
    """Return a copy of the frame with all boxes drawn.

    Coloured boxes are confirmed tracks (with an ID). Grey boxes are detections
    that Deep SORT has not confirmed yet.
    """
    canvas = frame.copy()
    matched = {t.detection_index for t in tracks if t.detected}
    for index, det in enumerate(detections):
        if index not in matched:
            draw_box(canvas, det.box, f"{det.class_name} {det.confidence:.2f}", (170, 170, 170), 1)
    for track in tracks:
        if track.detected:
            conf = "" if track.confidence is None else f" {track.confidence:.2f}"
            draw_box(canvas, track.box, f"ID {track.track_id} {track.class_name}{conf}",
                     color_for_id(track.track_id))
        elif show_predicted:
            draw_box(canvas, track.box, f"ID {track.track_id} {track.class_name} (predicted)",
                     color_for_id(track.track_id), 1)
    return canvas


def resize_to_width(frame, max_width: int):
    """Shrink wide frames (never enlarge) and keep both sides even for video encoders."""
    height, width = frame.shape[:2]
    scale = min(1.0, max_width / width) if max_width else 1.0
    new_w = max(2, int(width * scale) // 2 * 2)
    new_h = max(2, int(height * scale) // 2 * 2)
    if (new_w, new_h) == (width, height):
        return frame
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


class ObjectStats:
    """Counts current objects and unique tracking IDs.

    An ID is counted once, however many frames it appears in. Its category is
    the class YOLO gave it most often, so one odd frame does not change it.
    """

    def __init__(self) -> None:
        self.frames = 0
        self.detected_now = 0
        self.current: list[TrackedObject] = []
        self._classes: dict[str, Counter] = {}
        self._first_seen: dict[str, int] = {}
        self._last_seen: dict[str, int] = {}

    def update(self, detections, tracks) -> None:
        self.frames += 1
        self.detected_now = len(detections)
        self.current = list(tracks)
        for track in tracks:
            if not track.detected:
                continue
            self._classes.setdefault(track.track_id, Counter())[track.class_name] += 1
            self._first_seen.setdefault(track.track_id, self.frames)
            self._last_seen[track.track_id] = self.frames
        self._detection_counts = Counter(d.class_name for d in detections)

    @property
    def current_counts(self) -> dict[str, int]:
        """Objects detected in the latest frame, by category."""
        return dict(getattr(self, "_detection_counts", {}))

    @property
    def unique_total(self) -> int:
        return len(self._classes)

    @property
    def unique_counts(self) -> dict[str, int]:
        return dict(Counter(c.most_common(1)[0][0] for c in self._classes.values()))

    def current_rows(self) -> list[dict]:
        return [{
            "Tracking ID": t.track_id,
            "Class": t.class_name,
            "Confidence": None if t.confidence is None else round(t.confidence, 2),
            "Status": "detected" if t.detected else "temporarily lost",
        } for t in self.current]

    def history_rows(self) -> list[dict]:
        return [{
            "Tracking ID": track_id,
            "Class": classes.most_common(1)[0][0],
            "First frame": self._first_seen[track_id],
            "Last frame": self._last_seen[track_id],
            "Frames detected": sum(classes.values()),
        } for track_id, classes in self._classes.items()]
