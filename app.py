
"""Streamlit dashboard for the Real-Time Object Detection and Tracking System.

Start with: python -m streamlit run app.py
"""

from __future__ import annotations

import csv
import io
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Object Detection & Tracking",
    page_icon="🎯",
    layout="wide"
)

# Check packages before importing them.
try:
    from PIL import Image

    from detector import AVAILABLE_MODELS, ModelLoadError, ObjectDetector
    from tracker import ObjectTracker, TrackerLoadError
    from utils import (
        COCO_CLASSES,
        OUTPUTS_DIR,
        SUPPORTED_VIDEO_TYPES,
        missing_packages,
    )
    from video_processor import (
        FramePipeline,
        Settings,
        VideoError,
        VideoJob,
        Webcam,
    )

except ImportError as error:
    st.error(f"A required Python package could not be imported: {error}")
    st.code("python -m pip install -r requirements.txt")
    st.stop()


missing = missing_packages()

if missing:
    st.error("Missing Python packages: " + ", ".join(missing))
    st.code("python -m pip install -r requirements.txt")
    st.stop()


state = st.session_state
state.setdefault("mode", None)
state.setdefault("results", {})


# ---------------------------------------------------------
# Start and Stop
# ---------------------------------------------------------

def start(mode: str) -> None:
    state.mode = mode
    state.results = {}


def stop() -> None:
    state.mode = None


# ---------------------------------------------------------
# Load YOLO model
# ---------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_detector(weights: str) -> ObjectDetector:
    return ObjectDetector(weights)


# ---------------------------------------------------------
# CSV report
# ---------------------------------------------------------

def to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

    return buffer.getvalue()


# ---------------------------------------------------------
# Object count table
# ---------------------------------------------------------

def count_table(counts: dict[str, int]) -> list[dict]:
    return [
        {"Category": name, "Count": n}
        for name, n in sorted(
            counts.items(),
            key=lambda item: -item[1]
        )
    ]


# ---------------------------------------------------------
# Display tables without Pandas
# ---------------------------------------------------------

def show_records(container, rows: list[dict]) -> None:
    if not rows:
        container.info("No records available yet.")
        return

    headers = list(rows[0].keys())

    def clean(value) -> str:
        return (
            str(value)
            .replace("|", "\\|")
            .replace("\n", " ")
        )

    lines = []

    lines.append("| " + " | ".join(clean(h) for h in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")

    for row in rows:
        lines.append(
            "| " + " | ".join(
                clean(row.get(header, ""))
                for header in headers
            ) + " |"
        )

    container.markdown("\n".join(lines))


# ---------------------------------------------------------
# Statistics dashboard
# ---------------------------------------------------------

def show_stats(box, stats, fps: float) -> None:

    with box.container():

        a, b, c, d = st.columns(4)

        a.metric(
            "Detected now",
            stats.detected_now if stats else 0
        )

        b.metric(
            "Unique objects",
            stats.unique_total if stats else 0
        )

        c.metric(
            "Frames processed",
            stats.frames if stats else 0
        )

        d.metric(
            "Processing FPS",
            f"{fps:.1f}"
        )

        if not stats:
            st.info("Statistics appear here once processing starts.")
            return

        left, right = st.columns(2)

        left.subheader("In the current frame")
        show_records(left, count_table(stats.current_counts))

        right.subheader("Unique tracked, by category")
        show_records(right, count_table(stats.unique_counts))

        st.subheader("Active tracking IDs")
        show_records(st, stats.current_rows())


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.title("🎯 Real-Time Object Detection and Tracking System")

st.caption(
    "YOLOv8 finds objects in every frame; Deep SORT follows them "
    "and gives each one a tracking ID. Use your webcam or upload a video."
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

busy = state.mode is not None

with st.sidebar:

    st.header("Detection settings")

    model_label = st.selectbox(
        "Model",
        list(AVAILABLE_MODELS),
        disabled=busy,
        key="model"
    )

    confidence = st.slider(
        "Confidence threshold",
        0.05,
        0.95,
        0.40,
        0.05,
        disabled=busy,
        key="confidence"
    )

    chosen = st.multiselect(
        "Categories to detect (empty = all)",
        COCO_CLASSES,
        disabled=busy,
        key="categories"
    )

    st.header("Tracking")

    max_age = st.slider(
        "Keep lost IDs for (frames)",
        1,
        100,
        30,
        disabled=busy,
        key="max_age"
    )

    n_init = st.slider(
        "Frames needed to confirm an ID",
        1,
        10,
        3,
        disabled=busy,
        key="n_init"
    )

    show_predicted = st.checkbox(
        "Show predicted boxes for lost objects",
        disabled=busy,
        key="predicted"
    )

    st.header("Video processing")

    image_size = st.select_slider(
        "YOLO image size",
        [320, 480, 640, 960],
        640,
        disabled=busy,
        key="image_size"
    )

    max_width = st.select_slider(
        "Maximum frame width",
        [480, 640, 960, 1280, 1920],
        960,
        disabled=busy,
        key="max_width"
    )

    preview_every = st.slider(
        "Update preview every N video frames",
        1,
        10,
        2,
        disabled=busy,
        key="preview_every",
        help="Every frame is still detected, tracked and saved."
    )


settings = Settings(
    confidence=confidence,
    classes=[COCO_CLASSES.index(name) for name in chosen] or None,
    image_size=image_size,
    max_width=max_width,
    show_predicted=show_predicted,
)


# ---------------------------------------------------------
# Input source
# ---------------------------------------------------------

source = st.radio(
    "Input source",
    ["Webcam", "Upload video"],
    horizontal=True,
    disabled=busy,
    key="source"
)

uploaded = None
camera_index, mirror = 0, True


if source == "Webcam":

    st.subheader("Webcam detection")

    left, right = st.columns(2)

    camera_index = left.number_input(
        "Camera number",
        0,
        10,
        0,
        disabled=busy,
        key="camera"
    )

    mirror = right.checkbox(
        "Mirror image",
        True,
        disabled=busy,
        key="mirror"
    )

    left.button(
        "▶ Start webcam",
        type="primary",
        disabled=busy,
        width="stretch",
        on_click=start,
        args=("webcam",)
    )

    right.button(
        "■ Stop",
        disabled=state.mode != "webcam",
        width="stretch",
        on_click=stop,
        key="stop_webcam"
    )

else:

    st.subheader("Video upload")

    uploaded = st.file_uploader(
        "Choose an MP4, AVI or MOV file",
        type=list(SUPPORTED_VIDEO_TYPES),
        disabled=busy,
        key="upload"
    )

    left, right = st.columns(2)

    left.button(
        "▶ Process video",
        type="primary",
        disabled=busy or uploaded is None,
        width="stretch",
        on_click=start,
        args=("video",)
    )

    right.button(
        "■ Stop",
        disabled=state.mode != "video",
        width="stretch",
        on_click=stop,
        key="stop_video"
    )


# ---------------------------------------------------------
# Output placeholders
# ---------------------------------------------------------

st.subheader("Live detection output")

status_box = st.empty()
progress_box = st.empty()
frame_box = st.empty()

st.subheader("Object statistics")

stats_box = st.empty()


# ---------------------------------------------------------
# Main processing
# ---------------------------------------------------------

def run_processing() -> None:

    """Run webcam or video processing."""

    results = state.results

    try:

        with st.spinner(
            "Loading models (the first run downloads the YOLO weights)..."
        ):

            detector = load_detector(AVAILABLE_MODELS[model_label])

            tracker = ObjectTracker(
                max_age=max_age,
                n_init=n_init
            )

        pipeline = FramePipeline(
            detector,
            tracker,
            settings
        )

        results["stats"] = pipeline.stats

        if state.mode == "webcam":
            run_webcam(pipeline, results)

        else:
            run_video(pipeline, results)

    except (
        ModelLoadError,
        TrackerLoadError,
        VideoError,
        OSError
    ) as error:

        results["error"] = str(error)

    except Exception as error:

        if type(error).__module__.startswith("streamlit"):
            raise

        results["error"] = (
            f"Processing failed: {type(error).__name__}: {error}"
        )


# ---------------------------------------------------------
# Display processed frame
# ---------------------------------------------------------

def show_frame(frame, pipeline, results) -> None:

    image = Image.fromarray(
        frame[:, :, ::-1].copy()
    )

    results["last_frame"] = image
    results["fps"] = pipeline.fps

    frame_box.image(
        image,
        width="stretch"
    )


# ---------------------------------------------------------
# Webcam processing
# ---------------------------------------------------------

def run_webcam(pipeline, results) -> None:

    status_box.info(
        "Webcam is running. Press Stop to finish."
    )

    last_stats = 0.0

    with Webcam(int(camera_index), mirror) as camera:

        for raw in camera.frames():

            frame = pipeline.process(raw)

            show_frame(
                frame,
                pipeline,
                results
            )

            if time.monotonic() - last_stats > 0.5:

                show_stats(
                    stats_box,
                    pipeline.stats,
                    pipeline.fps
                )

                last_stats = time.monotonic()


# ---------------------------------------------------------
# Uploaded video processing
# ---------------------------------------------------------

def run_video(pipeline, results) -> None:

    OUTPUTS_DIR.mkdir(exist_ok=True)

    suffix = Path(uploaded.name).suffix.lower()

    destination = OUTPUTS_DIR / (
        f"tracked_{uuid.uuid4().hex[:8]}.mp4"
    )

    with tempfile.TemporaryDirectory() as folder:

        source_path = Path(folder) / f"input{suffix}"

        uploaded.seek(0)

        with open(source_path, "wb") as target:
            shutil.copyfileobj(uploaded, target)

        job = VideoJob(
            source_path,
            destination,
            pipeline
        )

        try:

            with job:

                for frame in job.run():

                    if (
                        job.processed == 1
                        or job.processed % preview_every == 0
                    ):

                        show_frame(
                            frame,
                            pipeline,
                            results
                        )

                        show_stats(
                            stats_box,
                            pipeline.stats,
                            pipeline.fps
                        )

                        if job.total_frames:

                            done = min(
                                1.0,
                                job.processed / job.total_frames
                            )

                            progress_box.progress(
                                done,
                                f"Frame {job.processed} of {job.total_frames}"
                            )

        finally:

            if job.output_path:

                results["video"] = job.output_path
                results["playable"] = job.browser_playable

                results["partial"] = (
                    job.total_frames > 0
                    and job.processed < job.total_frames
                )


# ---------------------------------------------------------
# Run selected processing mode
# ---------------------------------------------------------

if state.mode:

    run_processing()

    state.mode = None

    st.rerun()


# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

results = state.results

stats = results.get("stats")

if "error" in results:
    status_box.error(results["error"])

if "last_frame" in results:

    frame_box.image(
        results["last_frame"],
        width="stretch",
        caption="Last processed frame"
    )

else:

    frame_box.info(
        "No output yet. Start the webcam or process a video."
    )


show_stats(
    stats_box,
    stats,
    results.get("fps", 0.0)
)


# ---------------------------------------------------------
# Download snapshot
# ---------------------------------------------------------

if "last_frame" in results:

    snapshot = io.BytesIO()

    results["last_frame"].save(
        snapshot,
        format="PNG"
    )

    st.download_button(
        "📷 Download last frame (PNG)",
        snapshot.getvalue(),
        "snapshot.png",
        "image/png"
    )


# ---------------------------------------------------------
# Processed video
# ---------------------------------------------------------

video = results.get("video")

if video and video.exists():

    st.subheader("Processed video")

    if results.get("partial"):

        st.warning(
            "This video contains fewer frames than the original "
            "(processing was stopped, or some frames were unreadable)."
        )

    if results.get("playable"):

        st.video(str(video))

    else:

        st.info(
            "The preview needs H.264 conversion, which was not available. "
            "Download the file and open it in VLC."
        )

    st.download_button(
        "⬇ Download processed video",
        video.read_bytes(),
        video.name,
        "video/mp4",
        type="primary"
    )


# ---------------------------------------------------------
# All tracking IDs and CSV report
# ---------------------------------------------------------

if stats and stats.unique_total:

    st.subheader("All tracking IDs observed")

    rows = stats.history_rows()

    show_records(st, rows)

    st.download_button(
        "Download tracking report (CSV)",
        to_csv(rows),
        "tracking_report.csv",
        "text/csv"
    )
