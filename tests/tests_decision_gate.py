from engine.decision import DecisionGate
from engine.detector import Detection

def test_temporal_vote_and_cooldown():
    rules = {"police":{"thresh":0.8,"min_frames":2,"cooldown_s":1}}
    gate = DecisionGate(rules)
    det = Detection(id=1, cls="police", conf=0.85, xyxy=(0,0,10,10))

    # First frame (no event yet)
    ev = gate.update([det])
    assert ev == []

    # Second frame (should alert)
    ev = gate.update([det])
    assert len(ev) == 1

    # Immediately again (cooldown prevents)
    ev = gate.update([det])
    assert ev == []
