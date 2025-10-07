# engine/sources/file_source.py
import cv2
from typing import Iterator

def frames_from_video(path: str) -> Iterator:
    cap = cv2.VideoCapture(path)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame
    cap.release()
