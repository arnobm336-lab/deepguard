"""Build the external (cross-generator) test set as face crops.

The external set must come from generators/sources that were NEVER used
in training. It is how you measure whether the model generalizes, and
where you pick FAKE_THRESHOLD from.

Example (from backend/):
    python -m src.prepare_external_test \
        --real-dir downloads/external/real \
        --fake-dir downloads/external/fake_flux \
        --max-per-class 2000

Then evaluate the current checkpoint on it:
    python -m src.evaluate_v2 --split external_test

Read threshold_analysis.recommended_threshold_youden in the output and
set FAKE_THRESHOLD to that value in the backend environment.
"""
import argparse
import hashlib
from pathlib import Path

import torch

from app.face_detection import FaceDetector, NoFaceError
from app.preprocessing import ImageValidationError, validate_image

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def iter_images(folder: Path):
    if folder.is_dir():
        yield from sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", type=Path, required=True)
    ap.add_argument("--fake-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("data/rebuilt_v2"))
    ap.add_argument("--max-per-class", type=int, default=2000)
    args = ap.parse_args()

    detector = FaceDetector("cuda" if torch.cuda.is_available() else "cpu")
    for label, folder in (("real", args.real_dir), ("fake", args.fake_dir)):
        if not folder.is_dir():
            raise SystemExit(f"{label} folder not found: {folder}")
        out_dir = args.data_root / "external_test" / label
        out_dir.mkdir(parents=True, exist_ok=True)
        added = skipped = 0
        for path in iter_images(folder):
            if added >= args.max_per_class:
                break
            try:
                img = validate_image(path.read_bytes(), max_bytes=10**9)
                img.thumbnail((1024, 1024))
                face = detector.crop(img)
            except (NoFaceError, ImageValidationError, OSError, ValueError, RuntimeError):
                skipped += 1
                continue
            digest = hashlib.sha256(face.tobytes()).hexdigest()[:16]
            face.save(out_dir / f"ext_{digest}.png", format="PNG")
            added += 1
        print(f"{label}: {added} external face crops -> {out_dir} (skipped {skipped})")

    print("Next: python -m src.evaluate_v2 --split external_test")


if __name__ == "__main__":
    main()
