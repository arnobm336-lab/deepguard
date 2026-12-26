#!/usr/bin/env python3
"""Read-only audit for a real-vs-fake image dataset.

Expected layout:
    DATASET_ROOT/
        train/real, train/fake
        valid/real, valid/fake   (or val/real, val/fake)
        test/real, test/fake

Creates CSV/JSON reports only. It never moves, edits, or deletes source images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from PIL import Image, ImageOps, UnidentifiedImageError
    import imagehash
except ImportError as exc:
    print("Missing dependency. Install with: python -m pip install Pillow ImageHash", file=sys.stderr)
    raise SystemExit(1) from exc

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLIT_ALIASES = {
    "train": "train",
    "valid": "valid",
    "val": "valid",
    "validation": "valid",
    "test": "test",
}
LABELS = {"real", "fake"}


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


class BKTree:
    """BK-tree for finding perceptual hashes within a Hamming distance."""
    def __init__(self) -> None:
        self.root: Optional[dict] = None

    @staticmethod
    def distance(a: int, b: int) -> int:
        return (a ^ b).bit_count()

    def add(self, value: int) -> None:
        if self.root is None:
            self.root = {"value": value, "children": {}}
            return
        node = self.root
        while True:
            distance = self.distance(value, node["value"])
            if distance == 0:
                return
            child = node["children"].get(distance)
            if child is None:
                node["children"][distance] = {"value": value, "children": {}}
                return
            node = child

    def search(self, value: int, radius: int) -> List[Tuple[int, int]]:
        if self.root is None:
            return []
        found: List[Tuple[int, int]] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = self.distance(value, node["value"])
            if distance <= radius:
                found.append((node["value"], distance))
            low, high = distance - radius, distance + radius
            for edge_distance, child in node["children"].items():
                if low <= edge_distance <= high:
                    stack.append(child)
        return found


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_images(root: Path) -> List[Tuple[Path, str, str]]:
    found: List[Tuple[Path, str, str]] = []
    for split_dir in root.iterdir():
        if not split_dir.is_dir() or split_dir.name.lower() not in SPLIT_ALIASES:
            continue
        split = SPLIT_ALIASES[split_dir.name.lower()]
        for label_dir in split_dir.iterdir():
            if not label_dir.is_dir() or label_dir.name.lower() not in LABELS:
                continue
            label = label_dir.name.lower()
            for path in label_dir.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    found.append((path, split, label))
    return sorted(found, key=lambda item: str(item[0]).lower())


def inspect_image(path: Path) -> dict:
    """Validate an image and return basic properties and hashes."""
    result = {
        "sha256": "",
        "phash": "",
        "width": "",
        "height": "",
        "format": "",
        "mode": "",
        "size_bytes": path.stat().st_size,
        "status": "ok",
        "error": "",
    }
    try:
        with Image.open(path) as image:
            result["format"] = image.format or ""
            image.verify()
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            result["width"], result["height"] = image.size
            result["mode"] = image.mode
            if image.width < 32 or image.height < 32:
                result["status"] = "suspicious_small_image"
            result["phash"] = str(imagehash.phash(image.convert("RGB")))
        result["sha256"] = sha256_file(path)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        result["status"] = "corrupt_or_unreadable"
        result["error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # Keep auditing other files if one decoder fails.
        result["status"] = "inspection_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def write_csv(path: Path, rows: Iterable[dict], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit a real-vs-fake dataset without changing source images.")
    parser.add_argument("--dataset-root", required=True, help="Folder containing train/valid/test folders")
    parser.add_argument("--output-dir", default="dataset_audit_report", help="Where to save audit reports")
    parser.add_argument("--phash-distance", type=int, default=6,
                        help="Flag perceptual-hash pairs at or below this Hamming distance (default: 6)")
    args = parser.parse_args()

    root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not root.is_dir():
        print(f"ERROR: Dataset folder does not exist: {root}", file=sys.stderr)
        return 2
    if args.phash_distance < 0 or args.phash_distance > 16:
        print("ERROR: --phash-distance must be between 0 and 16 for the default 64-bit pHash.", file=sys.stderr)
        return 2

    discovered = discover_images(root)
    if not discovered:
        print("ERROR: No images found. Expected train/real, train/fake, valid/real, valid/fake, test/real, test/fake.", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(discovered):,} candidate images. Inspecting files...")

    records: List[dict] = []
    for index, (path, split, label) in enumerate(discovered, start=1):
        info = inspect_image(path)
        records.append({
            "relative_path": str(path.relative_to(root)),
            "split": split,
            "label": label,
            **info,
            "duplicate_group": "",
        })
        if index % 500 == 0 or index == len(discovered):
            print(f"  Inspected {index:,}/{len(discovered):,}")

    # Pair map merges exact-hash and perceptual-hash findings for each image pair.
    pair_info: Dict[Tuple[int, int], dict] = {}

    # Exact byte-for-byte duplicates.
    sha_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, record in enumerate(records):
        if record["sha256"]:
            sha_to_indices[record["sha256"]].append(i)
    for indices in sha_to_indices.values():
        if len(indices) > 1:
            for pos, i in enumerate(indices):
                for j in indices[pos + 1:]:
                    key = (min(i, j), max(i, j))
                    pair_info.setdefault(key, {"sha256_identical": False, "phash_distance": ""})
                    pair_info[key]["sha256_identical"] = True

    # Perceptual duplicates. Search only prior hashes to avoid duplicate pair records.
    print("Checking near-duplicates with perceptual hashes...")
    tree = BKTree()
    phash_to_indices: Dict[int, List[int]] = defaultdict(list)
    for i, record in enumerate(records):
        if not record["phash"]:
            continue
        value = int(record["phash"], 16)
        for old_value, distance in tree.search(value, args.phash_distance):
            for j in phash_to_indices[old_value]:
                key = (min(i, j), max(i, j))
                pair_info.setdefault(key, {"sha256_identical": False, "phash_distance": ""})
                previous = pair_info[key]["phash_distance"]
                if previous == "" or distance < previous:
                    pair_info[key]["phash_distance"] = distance
        tree.add(value)
        phash_to_indices[value].append(i)

    # Connected components make it easier to keep related duplicates together later.
    union_find = UnionFind(len(records))
    pair_rows: List[dict] = []
    for (i, j), details in sorted(pair_info.items()):
        a, b = records[i], records[j]
        union_find.union(i, j)
        cross_split = a["split"] != b["split"]
        cross_label = a["label"] != b["label"]
        pair_rows.append({
            "path_1": a["relative_path"],
            "split_1": a["split"],
            "label_1": a["label"],
            "path_2": b["relative_path"],
            "split_2": b["split"],
            "label_2": b["label"],
            "sha256_identical": details["sha256_identical"],
            "phash_distance": details["phash_distance"],
            "cross_split": cross_split,
            "cross_label": cross_label,
        })

    components: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(records)):
        components[union_find.find(i)].append(i)
    duplicate_components = [members for members in components.values() if len(members) > 1]
    duplicate_components.sort(key=lambda members: min(members))
    for group_number, members in enumerate(duplicate_components, start=1):
        group_id = f"DUP{group_number:05d}"
        for i in members:
            records[i]["duplicate_group"] = group_id

    # Write per-image report and duplicate-pair report.
    image_fields = [
        "relative_path", "split", "label", "status", "error", "width", "height",
        "format", "mode", "size_bytes", "sha256", "phash", "duplicate_group"
    ]
    pair_fields = [
        "path_1", "split_1", "label_1", "path_2", "split_2", "label_2",
        "sha256_identical", "phash_distance", "cross_split", "cross_label"
    ]
    write_csv(output_dir / "image_audit.csv", records, image_fields)
    write_csv(output_dir / "duplicate_pairs.csv", pair_rows, pair_fields)

    split_label_counts = Counter((r["split"], r["label"]) for r in records)
    status_counts = Counter(r["status"] for r in records)
    cross_split_pairs = sum(1 for row in pair_rows if row["cross_split"])
    cross_label_pairs = sum(1 for row in pair_rows if row["cross_label"])
    exact_pairs = sum(1 for row in pair_rows if row["sha256_identical"])
    near_only_pairs = sum(1 for row in pair_rows if not row["sha256_identical"] and row["phash_distance"] != "")

    summary = {
        "dataset_root": str(root),
        "total_candidate_images": len(records),
        "split_label_counts": {
            f"{split}/{label}": split_label_counts[(split, label)]
            for split in ("train", "valid", "test") for label in ("real", "fake")
        },
        "file_status_counts": dict(status_counts),
        "duplicate_pair_count": len(pair_rows),
        "exact_duplicate_pair_count": exact_pairs,
        "perceptual_near_duplicate_pair_count_excluding_exact": near_only_pairs,
        "duplicate_group_count": len(duplicate_components),
        "cross_split_duplicate_pair_count": cross_split_pairs,
        "cross_label_duplicate_pair_count": cross_label_pairs,
        "phash_hamming_distance_threshold": args.phash_distance,
        "reports": ["image_audit.csv", "duplicate_pairs.csv", "summary.json"],
        "important_limitations": [
            "Perceptual-hash matches are candidates for manual review, not proof that two images are duplicates.",
            "This script does not verify whether a face is real or AI-generated.",
            "This script does not identify the same person across different photographs; use consent-aware identity grouping or face-embedding review for that.",
            "This script does not establish image licenses or consent; record and verify those separately.",
            "A low duplicate count does not prove that the dataset is free from train/test leakage."
        ]
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nAUDIT SUMMARY")
    print(f"Total images: {len(records):,}")
    for split in ("train", "valid", "test"):
        print(f"  {split:5s} | real: {split_label_counts[(split, 'real')]:,} | fake: {split_label_counts[(split, 'fake')]:,}")
    print(f"Corrupt/unreadable: {status_counts.get('corrupt_or_unreadable', 0):,}")
    print(f"Suspicious tiny images: {status_counts.get('suspicious_small_image', 0):,}")
    print(f"Exact duplicate pairs: {exact_pairs:,}")
    print(f"Perceptual near-duplicate pairs (excluding exact): {near_only_pairs:,}")
    print(f"Duplicate groups: {len(duplicate_components):,}")
    print(f"Duplicate pairs across different splits: {cross_split_pairs:,}")
    print(f"Duplicate pairs with conflicting real/fake labels: {cross_label_pairs:,}")
    print(f"\nReports saved in: {output_dir}")
    print("No source images were changed.")

    if cross_split_pairs:
        print("WARNING: Review duplicate_pairs.csv. Similar images appear across train/valid/test.")
    if cross_label_pairs:
        print("WARNING: Review cross-label matches. Some duplicates may have conflicting labels.")
    if status_counts.get("corrupt_or_unreadable", 0):
        print("WARNING: Remove or quarantine unreadable images only after manually reviewing the report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
