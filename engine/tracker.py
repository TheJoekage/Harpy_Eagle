from __future__ import annotations
from typing import List, Tuple
from dataclasses import dataclass, field
import itertools
from engine.detector import Detection

def iou(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1); inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1); ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter == 0: return 0.0
    a_area = (ax2 - ax1) * (ay2 - ay1)
    b_area = (bx2 - bx1) * (by2 - by1)
    return inter / float(a_area + b_area - inter + 1e-6)

@dataclass
class Track:
    tid: int
    cls: str
    bbox: Tuple[int,int,int,int]
    conf: float
    miss: int = 0

class IoUTracker:
    def __init__(self, iou_thresh: float = 0.4, max_miss: int = 5):
        self.iou_thresh = iou_thresh
        self.max_miss = max_miss
        self._next_id = itertools.count(1)
        self.tracks: List[Track] = []

    def update(self, dets: List[Detection]) -> List[Track]:
        # assign detections to tracks by greedy IoU
        used = set()
        for tr in self.tracks:
            best = None; best_iou = 0.0; best_k = -1
            for k, d in enumerate(dets):
                if k in used: continue
                if d.cls != tr.cls: continue
                i = iou(tr.bbox, d.xyxy)
                if i > best_iou:
                    best_iou, best, best_k = i, d, k
            if best is not None and best_iou >= self.iou_thresh:
                # update
                tr.bbox = best.xyxy
                tr.conf = best.conf
                tr.miss = 0
                used.add(best_k)
            else:
                tr.miss += 1

        # new tracks for unassigned detections
        for k, d in enumerate(dets):
            if k in used: continue
            tid = next(self._next_id)
            self.tracks.append(Track(tid=tid, cls=d.cls, bbox=d.xyxy, conf=d.conf, miss=0))

        # remove dead tracks
        self.tracks = [t for t in self.tracks if t.miss <= self.max_miss]
        return self.tracks
