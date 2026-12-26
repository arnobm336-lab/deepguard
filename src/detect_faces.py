"""Step 2: detect, crop and resize faces (128x128) from data/raw into data/processed (lossless PNG)."""
import torch

from app.config import settings
from app.face_detection import FaceDetector, NoFaceError
from app.preprocessing import ImageValidationError, validate_image


def run() -> None:
    detector = FaceDetector("cuda" if torch.cuda.is_available() else "cpu")
    for label in ("real", "fake"):
        src, dst = settings.data_dir / "raw" / label, settings.data_dir / "processed" / label
        dst.mkdir(parents=True, exist_ok=True)
        saved = skipped = 0
        for p in sorted(src.glob("*")):
            if not p.is_file():
                continue
            try:
                face = detector.crop(validate_image(p.read_bytes(), max_bytes=10**9))
                face.save(dst / f"{p.stem}.png")
                saved += 1
            except (NoFaceError, ImageValidationError):
                skipped += 1
        print(f"{label}: saved {saved}, skipped (no face / invalid) {skipped}")


if __name__ == "__main__":
    run()
