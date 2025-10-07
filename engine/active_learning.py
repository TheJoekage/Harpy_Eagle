from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import cv2, json, time
from pathlib import Path
import numpy as np
from engine.detector import Detector, Detection

@dataclass
class CuratorConfig:
    sample_fps: int = 1
    frame_stride: int = 1
    max_frames_per_video: int = 800
    auto_label: Dict[str, float] = None
    auto_negative_conf: float = 0.10

class ActiveCurator:
    def __init__(self, detector: Detector, ds_root: str, cfg: CuratorConfig):
        self.detector = detector
        self.ds = Path(ds_root)
        self.cfg = cfg
        # paths
        self.images_train = self.ds / "images" / "train"
        self.labels_train = self.ds / "labels" / "train"
        for p in [self.images_train, self.labels_train]:
            p.mkdir(parents=True, exist_ok=True)
        (self.ds / "hard_negatives").mkdir(parents=True, exist_ok=True)

    def _yolo_line(self, cls_id: int, xyxy: Tuple[int,int,int,int], W: int, H: int) -> str:
        x1,y1,x2,y2 = xyxy
        w = (x2 - x1) / W
        h = (y2 - y1) / H
        xc = (x1 + x2) / (2.0 * W)
        yc = (y1 + y2) / (2.0 * H)
        return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"

    def _class_to_id(self, name: str) -> int:
        # match data.yaml order: police=0, military=1, rental_truck=2
        mapping = {"police":0, "military":1, "rental_truck":2}
        return mapping.get(name, -1)

    def curate_video(self, video_path: str) -> Dict[str,int]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"saved_pos":0, "saved_neg":0, "frames":0}
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(round(fps / max(1,self.cfg.sample_fps))) * self.cfg.frame_stride)

        saved_pos = 0
        saved_neg = 0
        total = 0
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % stride != 0:
                idx += 1
                continue
            total += 1
            if total > self.cfg.max_frames_per_video:
                break

            H, W = frame.shape[:2]
            dets: List[Detection] = self.detector.run(frame)
            if not dets:
                # consider as hard negative if no weak signal
                # compute max conf among all classes if any
                # since dets empty, save negative
                neg_name = f"neg_{int(time.time())}_{idx}.jpg"
                out = self.ds / "hard_negatives" / neg_name
                cv2.imwrite(str(out), frame)
                saved_neg += 1
            else:
                # accept only if ALL detections exceed per-class autolabel threshold
                ok = True
                for d in dets:
                    t = self.cfg.auto_label.get(d.cls, 1.0)
                    if d.conf < t:
                        ok = False
                        break
                if not ok:
                    # weak or mixed signals -> treat as negative candidate if max conf is tiny
                    mx = max(d.conf for d in dets)
                    if mx <= self.cfg.auto_negative_conf:
                        neg_name = f"neg_{int(time.time())}_{idx}.jpg"
                        out = self.ds / "hard_negatives" / neg_name
                        cv2.imwrite(str(out), frame)
                        saved_neg += 1
                else:
                    # auto-label and save
                    base = f"auto_{int(time.time())}_{idx}"
                    imgp = self.images_train / (base + ".jpg")
                    lblp = self.labels_train / (base + ".txt")
                    cv2.imwrite(str(imgp), frame)
                    lines = []
                    for d in dets:
                        cls_id = self._class_to_id(d.cls)
                        if cls_id < 0: 
                            continue
                        lines.append(self._yolo_line(cls_id, d.xyxy, W, H))
                    if lines:
                        lblp.write_text("\n".join(lines), encoding="utf-8")
                        saved_pos += 1
                    else:
                        # if no valid mapping, move to negatives
                        (self.ds / "hard_negatives" / (base + ".jpg")).write_bytes(imgp.read_bytes())
                        imgp.unlink(missing_ok=True)

            idx += 1

        cap.release()
        return {"saved_pos":saved_pos, "saved_neg":saved_neg, "frames":total}
