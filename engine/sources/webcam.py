# engine/sources/webcam.py
import cv2
from typing import Optional

def open_camera_by_index(index: int = 0, width: int = 1280, height: int = 720):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap

def read_frame(cap):
    ret, frame = cap.read()
    if not ret:
        return None
    return frame
