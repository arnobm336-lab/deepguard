"""Step 1: validate raw images. Invalid files are MOVED to data/rejected/ (never deleted)."""
import shutil

from app.config import settings
from app.preprocessing import ImageValidationError, validate_image


def run() -> None:
    for label in ("real", "fake"):
        src, rej = settings.data_dir / "raw" / label, settings.data_dir / "rejected" / label
        kept = rejected = 0
        for p in sorted(src.glob("*")):
            if not p.is_file():
                continue
            try:
                validate_image(p.read_bytes(), max_bytes=10**9)
                kept += 1
            except ImageValidationError as exc:
                rej.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), rej / p.name)
                print(f"  rejected {p.name}: {exc}")
                rejected += 1
        print(f"{label}: kept {kept}, rejected {rejected}")


if __name__ == "__main__":
    run()
