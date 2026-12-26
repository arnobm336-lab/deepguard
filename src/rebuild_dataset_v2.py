"""
Conservative DeepGuard dataset rebuild.

- Reads the original 140k dataset using its existing train/valid/test folders.
- Validates images and face-crops them into a NEW output directory.
- Deduplicates exact decoded-pixel matches only (no destructive pHash deletion).
- Records cross-split exact duplicates and label conflicts.
- Audits data/raw/{real,fake} as the "new" sample. Because the user says these
  images came from the same original 140k dataset, unique unmatched files are
  NOT automatically assigned to train/val/test: their original split is unknown.
- Never modifies source images.

Run from backend:
python -m src.rebuild_dataset_v2 --original-root "downloads/real_vs_fake/real-vs-fake" --new-root "data/raw" --output-root "data/rebuilt_v2"
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import torch
from PIL import Image, ImageOps

from app.face_detection import FaceDetector, NoFaceError
from app.preprocessing import ImageValidationError, validate_image

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
LABELS = {"real", "fake"}


def pixel_digest(img: Image.Image) -> str:
    """Hash decoded, EXIF-corrected RGB pixels plus dimensions."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    payload = f"{rgb.width}x{rgb.height}|".encode() + rgb.tobytes()
    return hashlib.sha256(payload).hexdigest()


def iter_images(folder: Path):
    if folder.exists():
        yield from (p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)


def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-root", type=Path, required=True)
    ap.add_argument("--new-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--output-root", type=Path, default=Path("data/rebuilt_v2"))
    ap.add_argument("--max-images-per-class", type=int, default=0,
                    help="0 means all; useful for a small pipeline test")
    args = ap.parse_args()

    original = args.original_root
    if not original.is_dir():
        raise SystemExit(f"Original dataset folder not found: {original}")

    # Rebuild only this derived output; source folders remain untouched.
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise SystemExit(
            f"Output folder already exists and is not empty: {args.output_root}\n"
            "Rename/back it up, or choose a fresh --output-root. Nothing was deleted."
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        for label in LABELS:
            (args.output_root / split / label).mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Face detector device:", device)
    detector = FaceDetector(device)

    seen = {}  # digest -> first accepted (split,label,path)
    manifest, rejects, duplicate_rows, new_rows = [], [], [], []
    counts = {s: {l: 0 for l in LABELS} for s in ("train", "val", "test")}
    errors = 0

    # Original dataset split is retained; it is not randomly re-split.
    for original_split in ("train", "valid", "val", "test"):
        split = SPLIT_MAP[original_split]
        for label in ("real", "fake"):
            folder = original / original_split / label
            files = sorted(iter_images(folder))
            if args.max_images_per_class:
                files = files[:args.max_images_per_class]
            print(f"Scanning {original_split}/{label}: {len(files)} files")
            for idx, path in enumerate(files, 1):
                try:
                    raw = path.read_bytes()
                    img = validate_image(raw, max_bytes=10**9)
                    digest = pixel_digest(img)
                    if digest in seen:
                        prev = seen[digest]
                        duplicate_rows.append({
                            "duplicate_path": str(path), "kept_path": prev["path"],
                            "duplicate_split": split, "kept_split": prev["split"],
                            "duplicate_label": label, "kept_label": prev["label"],
                            "pixel_sha256": digest,
                            "cross_split": split != prev["split"],
                            "cross_label": label != prev["label"],
                        })
                        # Keep one copy only. Label conflicts are excluded entirely.
                        if label != prev["label"]:
                            rejects.append({"path": str(path), "label": label,
                                            "reason": "exact_pixel_duplicate_with_conflicting_label"})
                        continue

                    seen[digest] = {"split": split, "label": label, "path": str(path)}
                    try:
                        face = detector.crop(img)
                    except NoFaceError:
                        rejects.append({"path": str(path), "label": label, "reason": "no_face_detected"})
                        continue

                    out_name = f"{digest[:16]}.png"
                    out_path = args.output_root / split / label / out_name
                    face.save(out_path, format="PNG")
                    counts[split][label] += 1
                    manifest.append({
                        "output_path": str(out_path), "source_path": str(path),
                        "split": split, "label": label, "pixel_sha256": digest,
                        "source_group": "original_140k", "status": "included",
                    })
                except (ImageValidationError, OSError, ValueError) as exc:
                    rejects.append({"path": str(path), "label": label,
                                    "reason": f"invalid_or_processing_error: {type(exc).__name__}: {exc}"})
                if idx % 5000 == 0:
                    print(f"  processed {idx}/{len(files)}")

    # New raw sample is known to come from the same 140k dataset.
    # Exact pixel matches are reported as duplicates. Unmatched images remain
    # unassigned because their original split/identity is not known.
    for label in ("real", "fake"):
        for path in sorted(iter_images(args.new_root / label)):
            try:
                img = validate_image(path.read_bytes(), max_bytes=10**9)
                digest = pixel_digest(img)
                if digest in seen:
                    prev = seen[digest]
                    new_rows.append({
                        "path": str(path), "label": label, "pixel_sha256": digest,
                        "status": "exact_duplicate_of_original",
                        "matched_original_path": prev["path"],
                        "matched_original_split": prev["split"],
                        "matched_original_label": prev["label"],
                    })
                else:
                    new_rows.append({
                        "path": str(path), "label": label, "pixel_sha256": digest,
                        "status": "unassigned_same_source_split_unknown",
                        "matched_original_path": "",
                        "matched_original_split": "",
                        "matched_original_label": "",
                    })
            except Exception as exc:
                new_rows.append({"path": str(path), "label": label, "pixel_sha256": "",
                                 "status": f"invalid: {type(exc).__name__}: {exc}",
                                 "matched_original_path": "", "matched_original_split": "",
                                 "matched_original_label": ""})

    reports = args.output_root / "reports"
    write_csv(reports / "manifest.csv", manifest,
              ["output_path", "source_path", "split", "label", "pixel_sha256", "source_group", "status"])
    write_csv(reports / "rejected.csv", rejects, ["path", "label", "reason"])
    write_csv(reports / "exact_duplicates.csv", duplicate_rows,
              ["duplicate_path", "kept_path", "duplicate_split", "kept_split",
               "duplicate_label", "kept_label", "pixel_sha256", "cross_split", "cross_label"])
    write_csv(reports / "new_sample_audit.csv", new_rows,
              ["path", "label", "pixel_sha256", "status", "matched_original_path",
               "matched_original_split", "matched_original_label"])

    print("\nREBUILD COMPLETE")
    print("Included face crops:", counts)
    print("Rejected original images:", len(rejects))
    print("Exact duplicate pairs:", len(duplicate_rows))
    print("New sample audit rows:", len(new_rows))
    print("Output:", args.output_root)
    print("\nIMPORTANT: New unmatched images were NOT added to a split because they")
    print("come from the same 140k source and their original split is unknown.")
    print("Review reports before training. Source images were not modified.")


if __name__ == "__main__":
    main()
