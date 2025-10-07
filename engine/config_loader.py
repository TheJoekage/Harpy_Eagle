from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional
from pathlib import Path
import json
from jsonschema import validate, ValidationError

DEFAULTS = {
    "alert_rules": {},
    "notifiers": {},
}

@dataclass
class AppConfig:
    raw: Dict[str, Any]
    profile: str
    profile_cfg: Dict[str, Any]
    alert_rules: Dict[str, Any]
    notifiers: Dict[str, Any]

def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def load_and_validate(config_path: str, schema_path: str) -> AppConfig:
    cfg_p = Path(config_path)
    sch_p = Path(schema_path)
    raw_cfg = _load_json(cfg_p)
    schema = _load_json(sch_p)
    try:
        validate(instance=raw_cfg, schema=schema)
    except ValidationError as e:
        raise RuntimeError(f"Config validation failed: {e.message}\nPath: {'/'.join(map(str, e.path))}")
    profile = raw_cfg["profile"]
    profiles = raw_cfg["profiles"]
    if profile not in profiles:
        raise RuntimeError(f"Profile '{profile}' not in profiles")
    profile_cfg = profiles[profile]
    return AppConfig(
        raw=raw_cfg,
        profile=profile,
        profile_cfg=profile_cfg,
        alert_rules=raw_cfg.get("alert_rules", DEFAULTS["alert_rules"]),
        notifiers=raw_cfg.get("notifiers", DEFAULTS["notifiers"]),
    )
