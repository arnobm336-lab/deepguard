"""Add one new generator/source to the training dataset as face crops.

Use this once per new source (e.g. Stable Diffusion faces, Flux faces,
Midjourney faces) so the model stops being a single-generator detector.

Example (from backend/):
    python -m src.add_source_to_dataset \
        --real-dir downloads/sd_faces/real \
        --fake-dir downloads/sd_faces/fake \
        --source-name sd15 --max-per-class 20000

Images are MTCNN face-cropped exactly like the API does at inference,
deduplicated by pixel hash, and split deterministically into train/val
by hash (so re-running never leaks the same image into both splits).
Keep at least one generator family OUT of training entirely and put it
in external_test instead (see prepare_external_test.py) to measure
cross-generator performance honestly.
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


def digest_of(img) -> str:
    rgb = img.convert("RGB")
    return hashlib.sha256(f"{rgb.width}x{rgb.height}|".encode() + rgb.tobytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", type=Path, required=True)
    ap.add_argument("--fake-dir", type=Path, required=True)
    ap.add_argument("--source-name", required=True, help="short tag, e.g. sd15, flux, midjourney")
    ap.add_argument("--data-root", type=Path, default=Path("data/rebuilt_v2"))
    ap.add_argument("--max-per-class", type=int, default=20000)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    args = ap.parse_args()

    for label, folder in (("real", args.real_dir), ("fake", args.fake_dir)):
        if not folder.is_dir():
            raise SystemExit(f"{label} folder not found: {folder}")

    detector = FaceDetector("cuda" if torch.cuda.is_available() else "cpu")
    # Existing crop filenames are <digest16>.png; skip anything already present.
    existing = {p.stem for p in args.data_root.rglob("*.png")}
    counts = {"train": {"real": 0, "fake": 0}, "val": {"real": 0, "fake": 0}}
    skipped = {"duplicate": 0, "no_face": 0, "invalid": 0}

    for label, folder in (("real", args.real_dir), ("fake", args.fake_dir)):
        added = 0
        for path in iter_images(folder):
            if added >= args.max_per_class:
                break
            try:
                img = validate_image(path.read_bytes(), max_bytes=10**9)
                digest = digest_of(img)
                if digest[:16] in existing:
                    skipped["duplicate"] += 1
                    continue
                face = detector.crop(img)
            except NoFaceError:
                skipped["no_face"] += 1
                continue
            except (ImageValidationError, OSError, ValueError, RuntimeError):
                skipped["invalid"] += 1
                continue
            # Deterministic split by hash: same image always lands in same split.
            split = "val" if int(digest[:8], 16) / 0xFFFFFFFF < args.val_fraction else "train"
            out = args.data_root / split / label / f"{args.source_name}_{digest[:16]}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            face.save(out, format="PNG")
            existing.add(digest[:16])
            counts[split][label] += 1
            added += 1
        print(f"{label}: added {added} face crops from {folder}")

    print("Added:", counts)
    print("Skipped:", skipped)
    print("Next: retrain with  python -m src.train_v2 --data-root", args.data_root)


if __name__ == "__main__":
    main()
