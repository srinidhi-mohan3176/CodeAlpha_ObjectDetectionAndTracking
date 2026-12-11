# Model weights

The app downloads weights into this folder the first time a model is used.
To download in advance (from the project folder, with the environment active):

    python detector.py yolov8n.pt
    python detector.py yolov8s.pt
    python detector.py yolov8m.pt

No internet on the demo machine? Download the `.pt` file from the Ultralytics
GitHub releases page on another computer and copy it here.
Only load weight files from sources you trust.

The first run of Deep SORT needs no download: its MobileNet appearance model
comes inside the `deep-sort-realtime` package.
