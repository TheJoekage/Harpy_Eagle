from __future__ import annotations
from collections import deque
from typing import Deque, Tuple, Iterable
import numpy as np

class FrameRing:
    def __init__(self, maxlen_seconds: float, fps: float):
        self.fps = max(fps, 1.0)
        self.maxlen = int(maxlen_seconds * self.fps)
        self.buf: Deque[np.ndarray] = deque(maxlen=self.maxlen)

    def push(self, frame: np.ndarray):
        self.buf.append(frame.copy())

    def frames(self) -> Iterable[np.ndarray]:
        return list(self.buf)
