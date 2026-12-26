"""Central configuration. Every value can be overridden with an environment variable."""
import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")
MODEL_NAME = "DeepGuard dual-branch detector"
MODEL_VERSION = "1.0"


def _path(name: str, default: Path) -> Path:
    p = Path(os.environ.get(name, str(default)))
    return p if p.is_absolute() else BACKEND_DIR / p


@dataclass(frozen=True)
class Settings:
    image_size: int = int(os.environ.get("IMAGE_SIZE", "128"))
    max_upload_mb: int = int(os.environ.get("MAX_UPLOAD_MB", "10"))
    min_dimension: int = 64
    seed: int = 42
    # Decision threshold on P(fake). Tune this on an EXTERNAL validation set
    # (generators/sources not used in training), not on the training split.
    # Lower = catches more fakes, at the cost of more real images flagged.
    fake_threshold: float = float(os.environ.get("FAKE_THRESHOLD", "0.5"))
    # Probabilities within +/- this margin of the threshold are reported as
    # UNCERTAIN instead of a confident REAL/FAKE (out-of-distribution guard).
    uncertain_margin: float = float(os.environ.get("UNCERTAIN_MARGIN", "0.10"))
    checkpoint_path: Path = _path("CHECKPOINT_PATH", BACKEND_DIR / "models/checkpoints/best_model.pth")
    metrics_path: Path = _path("METRICS_PATH", BACKEND_DIR / "models/metrics/metrics.json")
    data_dir: Path = _path("DATA_DIR", BACKEND_DIR / "data")
    cors_origins: tuple = tuple(
        o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
