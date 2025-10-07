from __future__ import annotations
from typing import Tuple
from pathlib import Path
import cv2

def check_model_exists(model_path: str) -> Tuple[bool, str]:
    if not Path(model_path).exists():
        return False, f"Model missing: {model_path}"
    return True, "Model file OK"

def check_camera(index: int = 0) -> Tuple[bool, str]:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    ok = cap.isOpened()
    if ok:
        ret, _ = cap.read()
        ok = bool(ret)
    cap.release()
    return (ok, "Camera reachable") if ok else (False, "Camera not reachable")

def check_notifiers_email(cfg: dict) -> Tuple[bool, str]:
    email = cfg.get("notifiers", {}).get("email")
    if not email:
        return True, "Email notifier not configured (OK)"
    required = ["smtp_host", "smtp_user", "smtp_pass", "from", "to"]
    missing = [k for k in required if k not in email or not email[k]]
    if missing:
        return False, f"Email notifier missing fields: {missing}"
    return True, "Email notifier OK"

def run_selfcheck(model_path: str, notifiers_cfg: dict, cam_index: int = 0) -> Tuple[bool, str]:
    checks = [
        check_model_exists(model_path),
        check_camera(cam_index),
        check_notifiers_email({"notifiers": notifiers_cfg})
    ]
    bad = [msg for ok, msg in checks if not ok]
    if bad:
        return False, " / ".join(bad)
    return True, "All checks passed"
