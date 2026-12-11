

# Real-Time Object Detection and Tracking System

**CodeAlpha Artificial Intelligence Internship – Task 4**

A Streamlit dashboard that detects objects in a live webcam feed or an uploaded
video with **YOLOv8**, and follows each one with a unique ID using **Deep SORT**.

## Features
- Live webcam detection with bounding boxes, class names and confidence scores
- MP4, AVI and MOV upload, processed frame by frame, with a downloadable result
- Genuine Deep SORT tracking IDs that survive short detection losses
- Counts of objects in the current frame and of unique tracked objects, by category
- Settings: confidence threshold, model (Nano / Small / Medium), categories,
  tracker memory, image size and frame width
- Stop button, CSV tracking report and last-frame snapshot

## Technologies
Python 3.10–3.12, OpenCV, Ultralytics YOLOv8, deep-sort-realtime, PyTorch,
NumPy, Streamlit, Pillow, imageio-ffmpeg

## How it works
1. **Read** one frame from the webcam or video.
2. **Detect:** YOLOv8 returns a box, class and confidence for each object.
3. **Convert:** each box goes from corners `(x1, y1, x2, y2)` to the
   `([left, top, width, height], confidence, class)` form Deep SORT expects.
4. **Track:** a Kalman filter predicts where each known object will be, and a
   small MobileNet network compares how objects look. New detections are matched
   to existing tracks using both.
5. **Count and draw:** each ID is counted once, then boxes are drawn.

A new object gets an ID only after it is seen in several frames in a row
(default 3). Until then it has a thin grey box. This avoids IDs for false
detections.

## Project structure
```
object-detection-tracking/
├── app.py               Streamlit dashboard: controls, live view, statistics, downloads
├── detector.py          Loads YOLOv8 and returns the detections for one frame
├── tracker.py           Wraps Deep SORT and returns confirmed tracks with IDs
├── video_processor.py   Webcam and video file handling, and the per-frame pipeline
├── utils.py             Constants, drawing, counting and package checks
├── requirements.txt     Python packages
├── README.md
├── .gitignore
├── .streamlit/config.toml   Dark theme and 500 MB upload limit
├── tests/test_pipeline.py   Automated tests
├── models/              Weights download here (see models/README.md)
├── outputs/             Processed videos
└── assets/              Your screenshots
```

## Installation (Windows)
You need [Python](https://www.python.org/downloads/) 3.10, 3.11 or 3.12 (tick
**Add python.exe to PATH** when installing), [VS Code](https://code.visualstudio.com/)
and an internet connection for the first run.

1. **Create the folder:** extract the project ZIP to, for example,
   `C:\Projects\object-detection-tracking`.
2. **Open it in VS Code:** *File → Open Folder*, then *Terminal → New Terminal*
   (PowerShell).
3. **Create a virtual environment:**
   ```powershell
   py -3.10 -m venv venv
   ```
   Use `py -3.11` or `py -3.12` if that is the version you have.
4. **Activate it:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks the script, run this first, then activate again:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   ```
5. **Install the packages** (a large download, mainly PyTorch):
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. **Download the YOLO weights** (optional, the app also does this on first use):
   ```powershell
   python detector.py yolov8n.pt
   ```
7. **Run the app:**
   ```powershell
   streamlit run app.py
   ```
   It opens at http://localhost:8501. Press `Ctrl+C` in the terminal to quit.

**NVIDIA GPU (optional):** install the CUDA build of PyTorch using the command
from https://pytorch.org/get-started/locally/. The app then uses the GPU automatically.

## Using the app
- **Webcam:** choose *Webcam*, then **Start webcam**. Press **Stop** to finish.
- **Video:** choose *Upload video*, pick a file, then **Process video**. When it
  finishes, preview it and press **Download processed video**.
- Settings are locked while processing. Stop first to change them.

The webcam is opened by the computer that runs Streamlit, so webcam mode is for
local use and will not work on a hosted server such as Streamlit Cloud.

## Screenshots
Add your own screenshots to `assets/`, then remove the comment marks below.

<!--
![Dashboard](assets/dashboard.png)
![Webcam detection](assets/webcam.png)
![Video tracking](assets/video.png)
-->

## Example output
Each tracked object has a coloured box labelled like `ID 3 person 0.87`: tracking
ID, class and confidence. The dashboard shows how many objects are detected now,
how many unique IDs have appeared, and a table per category. The CSV report lists
each ID with the first and last frame in which it was detected.
(This line illustrates the format; actual values depend on your video.)

## Testing

### Automated tests
```powershell
pip install pytest
python -m pytest
```
These check counting, drawing and video handling with stand-in models. They do
**not** test YOLO, Deep SORT, the webcam or the screen, so use the checklist too.

### Manual checklist
- [ ] `python detector.py` prints "Model ready"
- [ ] The app opens without errors
- [ ] Webcam starts, and **Stop** turns the camera light off
- [ ] MP4, AVI and MOV videos process
- [ ] Several objects are detected at once
- [ ] Boxes, class names and confidence scores are visible
- [ ] Each object gets an ID that stays the same while it is visible
- [ ] Briefly covering an object usually keeps its ID
- [ ] Unique count does not rise while the same objects stay in view
- [ ] Choosing only "person" hides other categories
- [ ] The processed video downloads and plays
- [ ] A renamed or broken video shows an error instead of crashing

## Limitations
- Only the 80 [COCO](https://cocodataset.org/) categories can be detected.
- The unique count is a count of tracking IDs. An object that leaves for a long
  time, or is hidden in a crowd, may get a new ID and be counted again.
- On a CPU, speed may be well below the video's frame rate. Use Nano, a smaller
  image size and a smaller frame width.
- The output video has no audio.
- Videos in `outputs/` are not deleted automatically.

## Troubleshooting
| Problem | Fix |
|---|---|
| `streamlit` is not recognized | Activate the environment, or run `python -m streamlit run app.py` |
| `No module named ...` | Activate the environment and run `pip install -r requirements.txt`. In VS Code choose *Python: Select Interpreter* → `venv` |
| `No module named 'pkg_resources'` | `pip install "setuptools<81"` |
| Pip cannot find or build `torch` | Use 64-bit Python 3.10–3.12 and recreate `venv` |
| `DLL load failed` when importing torch | Install the Microsoft Visual C++ Redistributable (x64) and restart |
| Webcam does not open | Close Zoom/Teams, enable camera access in *Settings → Privacy & security → Camera*, try camera number 1 |
| Weights do not download | See `models/README.md` |
| Very slow | Nano model, image size 320 or 480, frame width 640 |
| No IDs appear | Lower the confidence threshold or "Frames needed to confirm an ID" |
| IDs change often | Raise "Keep lost IDs for", or use the Small model |

## Internship reference
CodeAlpha – Artificial Intelligence Internship – Task 4: Object Detection and Tracking.

## Credits and licences
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) is licensed
  under **AGPL-3.0**. Check its terms before reusing this project commercially.
- [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime), based on
  Wojke et al., *Simple Online and Realtime Tracking with a Deep Association Metric*.
>>>>>>> 15c4819 (Add real-time object detection and tracking system)
