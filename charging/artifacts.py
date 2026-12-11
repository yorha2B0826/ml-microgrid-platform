"""File contracts shared by training and the HTTP service."""

import json
from tempfile import NamedTemporaryFile

import joblib

from charging.config import MODELS, REPORTS


def _replace(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as temp:
        staging = path.parent / temp.name
    try:
        write(staging)
        staging.chmod(0o644)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def save_model(name, value):
    _replace(MODELS / f"{name}.joblib", lambda path: joblib.dump(value, path, compress=3))


def save_report(name, value):
    def write(path):
        path.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )

    _replace(REPORTS / f"{name}.json", write)


def model(name):
    return joblib.load(MODELS / f"{name}.joblib")


def report(name):
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))
