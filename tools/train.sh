#!/usr/bin/env bash
set -euo pipefail

# Assumes ultralytics is installed (pip install ultralytics)
# Place dataset in datasets/harpy3/ with data.yaml describing classes and paths

DATA=data/harpy3/data.yaml
MODEL=./models/harpy3.pt
EPOCHS=50
BATCH=16
IMG=640
DEVICE="0"  # CUDA device ID

ultralytics train model=yolov8n.pt data=${DATA} epochs=${EPOCHS} imgsz=${IMG} batch=${BATCH} device=${DEVICE} \
  save=true project=runs/train name=harpy_v6 || exit 1

# After training convert/export:
ultralytics export model=runs/train/harpy_v6/weights/best.pt format=onnx,tflite
