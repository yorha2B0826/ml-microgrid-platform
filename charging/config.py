from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "acn_sessions.json"
MODELS = ROOT / "artifacts" / "models"
REPORTS = ROOT / "artifacts" / "reports"
FEATURES = ROOT / "data" / "features"
SEED = 42
