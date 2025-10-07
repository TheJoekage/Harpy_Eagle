# engine/decision.py
from typing import Dict, List
import time
from collections import deque
from engine.detector import Detection

class DecisionGate:
    def __init__(self, alert_rules: Dict[str, Dict]):
        """
        alert_rules: {class: {"thresh":float,"min_frames":int,"cooldown_s":float}}
        """
        self.rules = alert_rules
        # hold per class recent timestamps of confident detections (deque of timestamps)
        self._buffers = {k: deque(maxlen=10) for k in alert_rules.keys()}
        self._last_alert = {k: 0.0 for k in alert_rules.keys()}

    def update(self, dets: List[Detection]) -> List[Dict]:
        """
        Process detections; returns list of events to alert on (dict with class, conf, ts).
        """
        now = time.time()
        events = []
        for d in dets:
            rule = self.rules.get(d.cls)
            if not rule:
                continue
            if d.conf < rule["thresh"]:
                continue
            buf = self._buffers[d.cls]
            buf.append(now)
            # count how many frames within 2 seconds
            cnt = sum(1 for t in buf if now - t <= 2.0)
            if cnt >= rule["min_frames"]:
                # check cooldown
                if now - self._last_alert[d.cls] >= rule.get("cooldown_s", 0):
                    events.append({"class": d.cls, "conf": d.conf, "ts": now, "xyxy": d.xyxy})
                    self._last_alert[d.cls] = now
                    buf.clear()
        return events
