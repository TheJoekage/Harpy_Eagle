# engine/sources/screen.py
import mss
import numpy as np

def capture_screen(region=None):
    with mss.mss() as sct:
        monitor = sct.monitors[1] if region is None else region
        img = sct.grab(monitor)
        # mss returns BGRA
        arr = np.array(img)
        # convert BGRA->BGR
        return arr[...,:3].copy()
