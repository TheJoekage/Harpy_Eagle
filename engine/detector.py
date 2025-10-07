# engine/detector.py
from __future__ import annotations
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import time
from pathlib import Path

# using ultralytics YOLO inference wrapper - flexible backend
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None  # for type checking

@dataclass
class Detection:
    id: int
    cls: str
    conf: float
    xyxy: Tuple[int,int,int,int]  # x1,y1,x2,y2

class Detector:
    """
    Minimal typed detector wrapper with pluggable backends (torch/onnx/tflite).
    For desktop we use ultralytics YOLO local .pt model and CUDA (FP16).
    """

    def __init__(self, model_path: str, device: str = "cuda:0", imgsz: int = 640, half: bool = True, conf_thresh: float = 0.25):
        self.model_path = model_path
        self.device = device
        self.imgsz = imgsz
        self.half = half
        self.conf_thresh = conf_thresh
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        if YOLO is None:
            raise RuntimeError("ultralytics not available. pip install ultralytics")
        # load
        self._model = YOLO(self.model_path)
        # set device
        try:
            self._model.to(self.device)
        except Exception:
            # ultralytics handles device selection via model.predict param or env
            pass

    def run(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single BGR frame (opencv) -> returns Detection list.
        """
        # convert BGR->RGB if necessary; ultralytics accept numpy BGR too
        # resize done by model
        results = self._model.predict(source=frame, imgsz=self.imgsz, conf=self.conf_thresh, verbose=False)
        detections: List[Detection] = []
        # results is a list (one element per batch input) - use first
        if len(results) == 0:
            return detections
        r = results[0]
        # r.boxes contains xyxy and conf and cls
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            return detections
        for i, box in enumerate(boxes):
            xyxy = tuple(int(v) for v in box.xyxy[0].tolist())
            conf = float(box.conf[0].item())
            cls_idx = int(box.cls[0].item())
            # Map class idx -> label. We'll load labels from model if possible:
            label = self._label_for_class(cls_idx)
            detections.append(Detection(id=i, cls=label, conf=conf, xyxy=xyxy))
        return detections

    def _label_for_class(self, idx: int) -> str:
        # simplistic: model.names if present
        try:
            names = getattr(self._model, "names", None)
            if names and idx in names:
                return names[idx]
            if names and isinstance(names, (list, tuple)) and idx < len(names):
                return names[idx]
        except Exception:
            pass
        return str(idx)
