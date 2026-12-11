"""Object detection with a pretrained Ultralytics YOLOv8 model.

Run `python detector.py` once to download the default weights into models/.
"""

from __future__ import annotations

import sys

from utils import MODELS_DIR, Detection, clip_box, is_valid_frame

# Label shown in the app -> weight file. All are pretrained on the COCO dataset.
AVAILABLE_MODELS = {
    "YOLOv8 Nano (fastest)": "yolov8n.pt",
    "YOLOv8 Small (balanced)": "yolov8s.pt",
    "YOLOv8 Medium (most accurate, slow on CPU)": "yolov8m.pt",
}


class ModelLoadError(RuntimeError):
    """Raised with a readable message when the YOLO model cannot be loaded."""


class ObjectDetector:
    def __init__(self, weights: str = "yolov8n.pt") -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError(
                f"Could not import Ultralytics ({exc}). Run: pip install -r requirements.txt"
            ) from exc

        MODELS_DIR.mkdir(exist_ok=True)
        path = MODELS_DIR / weights
        try:
            # If the file is missing, Ultralytics downloads it to this path.
            self.model = YOLO(str(path))
        except Exception as exc:  # network, corrupt file, version mismatch...
            raise ModelLoadError(
                f"Could not load '{weights}': {exc}\n"
                f"Check your internet connection, or download the file manually and "
                f"put it at: {path}\nIf the file is already there it may be incomplete: "
                f"delete it and try again."
            ) from exc
        self.names = self.model.names

    def detect(self, frame, confidence: float = 0.4, classes: list[int] | None = None,
               image_size: int = 640) -> list[Detection]:
        """Find objects in one BGR frame. Invalid or empty frames give an empty list."""
        if not is_valid_frame(frame):
            return []
        result = self.model.predict(
            frame, conf=confidence, classes=classes or None,
            imgsz=image_size, verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        height, width = frame.shape[:2]
        detections = []
        for xyxy, conf, cls in zip(result.boxes.xyxy.tolist(),
                                   result.boxes.conf.tolist(),
                                   result.boxes.cls.tolist()):
            box = clip_box(xyxy, width, height)
            if box is not None:
                detections.append(Detection(box, float(conf), int(cls), self.names[int(cls)]))
        return detections


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt"
    try:
        ObjectDetector(name)
    except ModelLoadError as error:
        sys.exit(str(error))
    print(f"Model ready: {MODELS_DIR / name}")
