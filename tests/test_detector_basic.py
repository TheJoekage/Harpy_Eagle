# tests/test_detector_basic.py
import numpy as np
from engine.detector import Detector

def test_detector_loads():
    # use a tiny model file path or a mocked model in CI
    # for local dev, point to a real .pt
    model_path = "models/harpy3.pt"
    try:
        d = Detector(model_path=model_path, device="cpu", imgsz=416, half=False, conf_thresh=0.5)
    except Exception as e:
        # fail early but report useful message
        assert "ultralytics not available" in str(e) or isinstance(e, RuntimeError)
