"""统一的 JSON 报告与 joblib 模型工件读写工具。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from microgrid.config import MODELS, REPORTS


def save_report(name: str, payload: dict) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_report(name: str) -> dict:
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save_model(name: str, obj: object) -> Path:
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f"{name}.joblib"
    joblib.dump(obj, path)
    return path


def load_model(name: str) -> object:
    return joblib.load(MODELS / f"{name}.joblib")
