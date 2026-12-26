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
import json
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
    # Crash guard: a segfault in MTCNN cannot be caught. Record the image
    # about to be processed; if the previous run died on it, skip it once.
    progress_file = args.data_root / f".add_source_{args.source_name}_progress.json"
    # Manifest of source paths already handled, so resumes skip them without
    # re-opening thousands of images (which exhausts RAM on this machine).
    manifest_file = args.data_root / f".add_source_{args.source_name}_done.txt"
    done_paths = set(manifest_file.read_text().splitlines()) if manifest_file.exists() else set()

    def mark_done(path) -> None:
        done_paths.add(str(path))
        try:
            manifest_file.parent.mkdir(parents=True, exist_ok=True)
            with manifest_file.open("a") as fh:
                fh.write(str(path) + "\n")
        except OSError:
            pass
    crash_suspect = None
    if progress_file.exists():
        try:
            crash_suspect = json.loads(progress_file.read_text()).get("path")
        except (OSError, ValueError):
            crash_suspect = None
        progress_file.unlink(missing_ok=True)
        if crash_suspect:
            print(f"Previous run died on {crash_suspect}; skipping it this time.")
    # Existing crop filenames are <digest16>.png; skip anything already present.
    existing = {p.stem for p in args.data_root.rglob("*.png")}
    counts = {"train": {"real": 0, "fake": 0}, "val": {"real": 0, "fake": 0}}
    skipped = {"duplicate": 0, "no_face": 0, "invalid": 0}

    for label, folder in (("real", args.real_dir), ("fake", args.fake_dir)):
        # Resume-aware cap: crops from earlier partial runs count toward the cap,
        # so re-running never walks deeper into the source folders than intended.
        already = sum(1 for split in ("train", "val")
                      for _ in (args.data_root / split / label).glob(f"{args.source_name}_*.png"))
        added = already
        if already:
            print(f"{label}: resuming, {already} crops from this source already present")
        for path in iter_images(folder):
            if added >= args.max_per_class:
                break
            if str(path) in done_paths:
                continue
            if crash_suspect and str(path) == crash_suspect:
                skipped["invalid"] += 1
                mark_done(path)
                continue
            progress_file.parent.mkdir(parents=True, exist_ok=True)
            try:
                progress_file.write_text(json.dumps({"path": str(path)}))
            except OSError:
                pass
            try:
                img = validate_image(path.read_bytes(), max_bytes=10**9)
                img.thumbnail((1024, 1024))  # huge images crash MTCNN on CPU
                digest = digest_of(img)
                if digest[:16] in existing:
                    skipped["duplicate"] += 1
                    mark_done(path)
                    continue
                face = detector.crop(img)
            except NoFaceError:
                skipped["no_face"] += 1
                mark_done(path)
                continue
            except (ImageValidationError, OSError, ValueError, RuntimeError, MemoryError):
                skipped["invalid"] += 1
                mark_done(path)
                continue
            # Deterministic split by hash: same image always lands in same split.
            split = "val" if int(digest[:8], 16) / 0xFFFFFFFF < args.val_fraction else "train"
            out = args.data_root / split / label / f"{args.source_name}_{digest[:16]}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            face.save(out, format="PNG")
            existing.add(digest[:16])
            mark_done(path)
            counts[split][label] += 1
            added += 1
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text("\n".join(sorted(done_paths)))
        print(f"{label}: {added} total face crops from {folder}")

    progress_file.unlink(missing_ok=True)
    print("Added:", counts)
    print("Skipped:", skipped)
    print("Next: retrain with  python -m src.train_v2 --data-root", args.data_root)


if __name__ == "__main__":
    main()
