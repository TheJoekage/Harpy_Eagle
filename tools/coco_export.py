#!/usr/bin/env python
from __future__ import annotations
import json, os, glob
from pathlib import Path
from typing import List, Dict

# Assumes YOLO txt labels with format: class x_center y_center w h (relative)

def yolo_to_xywh(rel, W, H):
    c, x, y, w, h = rel
    x_abs = (x - w/2.0) * W
    y_abs = (y - h/2.0) * H
    return [x_abs, y_abs, w*W, h*H]

def main(images_dir: str, labels_dir: str, out_json: str, class_names: List[str]):
    images = []
    annotations = []
    ann_id = 1
    img_id = 1
    for imgp in sorted(glob.glob(os.path.join(images_dir, "*.*"))):
        img_name = os.path.basename(imgp)
        # naive: try to read size via cv2 if available
        import cv2
        im = cv2.imread(imgp)
        if im is None: continue
        h, w = im.shape[:2]
        images.append({"id": img_id, "file_name": img_name, "width": w, "height": h})
        lbl = os.path.join(labels_dir, Path(imgp).stem + ".txt")
        if os.path.exists(lbl):
            with open(lbl, "r") as f:
                for line in f:
                    parts = [float(x) for x in line.strip().split()]
                    cls = int(parts[0]); x, y, ww, hh = parts[1:]
                    bbox = yolo_to_xywh((cls, x, y, ww, hh), w, h)
                    annotations.append({
                        "id": ann_id, "image_id": img_id, "category_id": cls+1,
                        "bbox": bbox, "area": bbox[2]*bbox[3],
                        "iscrowd": 0
                    })
                    ann_id += 1
        img_id += 1

    cats = [{"id": i+1, "name": n} for i, n in enumerate(class_names)]
    coco = {"images": images, "annotations": annotations, "categories": cats}
    with open(out_json, "w") as f:
        json.dump(coco, f)
    print("Wrote:", out_json)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", default="coco.json")
    p.add_argument("--classes", nargs="+", default=["police","military","rental_truck"])
    args = p.parse_args()
    main(args.images, args.labels, args.out, args.classes)
