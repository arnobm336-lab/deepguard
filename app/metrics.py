import json
from pathlib import Path


def load_metrics(path: Path) -> dict | None:
    """Return evaluation metrics written by src/evaluate.py, or None if not evaluated yet."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
