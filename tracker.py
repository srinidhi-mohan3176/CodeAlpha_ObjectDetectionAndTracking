"""Object tracking with Deep SORT (the deep-sort-realtime package).

Deep SORT combines a Kalman filter (predicts where each object will move) with
an appearance model (a small neural network that describes how each object
looks), and uses both to match new detections to existing tracks.
"""

from __future__ import annotations

from utils import Detection, TrackedObject, clip_box


class TrackerLoadError(RuntimeError):
    """Raised with a readable message when Deep SORT cannot be started."""


class ObjectTracker:
    def __init__(self, max_age: int = 30, n_init: int = 3) -> None:
        """
        max_age: frames a lost track is remembered before its ID is dropped.
        n_init:  consecutive detections needed before a track gets a visible ID.
        """
        try:
            import torch
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError as exc:
            raise TrackerLoadError(
                f"Could not import Deep SORT ({exc}). Run: pip install -r requirements.txt"
            ) from exc

        use_gpu = torch.cuda.is_available()
        try:
            self._tracker = DeepSort(
                max_age=max_age,
                n_init=n_init,
                max_cosine_distance=0.3,
                nn_budget=100,          # limits stored appearance features (memory)
                embedder="mobilenet",
                half=use_gpu,           # half precision only works well on a GPU
                embedder_gpu=use_gpu,
                bgr=True,               # OpenCV frames are BGR
            )
        except Exception as exc:
            # The usual cause is a very new setuptools without pkg_resources.
            raise TrackerLoadError(
                f"Could not start Deep SORT: {exc}\n"
                f'If the message mentions pkg_resources, run: pip install "setuptools<81"'
            ) from exc

    def update(self, detections: list[Detection], frame) -> list[TrackedObject]:
        """Advance the tracker by one frame and return the confirmed tracks.

        Call this for EVERY frame, even with no detections, so lost tracks age out.
        """
        # Deep SORT expects ([left, top, width, height], confidence, class_name).
        raw = [([d.box[0], d.box[1], d.box[2] - d.box[0], d.box[3] - d.box[1]],
                d.confidence, d.class_name) for d in detections]
        # `others` travels with each detection, so we know which one each track matched.
        tracks = self._tracker.update_tracks(raw, frame=frame, others=list(range(len(raw))))

        height, width = frame.shape[:2]
        output = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            detected = track.time_since_update == 0
            # orig=True gives YOLO's box if matched, otherwise the Kalman prediction.
            box = clip_box(track.to_ltrb(orig=True), width, height)
            if box is None:
                continue
            index = track.get_det_supplementary() if detected else None
            confidence = track.get_det_conf() if detected else None
            output.append(TrackedObject(
                track_id=str(track.track_id),
                box=box,
                class_name=str(track.get_det_class()),
                confidence=None if confidence is None else float(confidence),
                detected=detected,
                detection_index=index,
            ))
        return output
