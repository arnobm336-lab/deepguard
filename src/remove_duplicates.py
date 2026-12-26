"""Remove exact duplicates (MD5) from data/processed. Near-duplicates are only REPORTED, never deleted."""
import csv
import hashlib

import imagehash
from PIL import Image

from app.config import settings

NEAR_DUP_DISTANCE = 8  # out of 256 bits (16x16 pHash): strict, because aligned faces look alike


def run() -> None:
    report = []
    for label in ("real", "fake"):
        folder = settings.data_dir / "processed" / label
        seen_md5: set[str] = set()
        hashes: list[tuple[int, str]] = []
        exact = kept = 0
        for p in sorted(folder.glob("*")):
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            if digest in seen_md5:
                p.unlink()  # derived file only; data/raw is never touched
                exact += 1
                continue
            seen_md5.add(digest)
            with Image.open(p) as im:
                val = int(str(imagehash.phash(im, hash_size=16)), 16)
            for other_val, other_name in hashes:
                dist = bin(val ^ other_val).count("1")
                if dist <= NEAR_DUP_DISTANCE:
                    report.append((label, p.name, other_name, dist))
            hashes.append((val, p.name))
            kept += 1
        print(f"{label}: removed {exact} exact duplicates, kept {kept}")

    out = settings.data_dir / "near_duplicate_report.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "similar_to", "hash_distance"])
        w.writerows(report)
    print(f"{len(report)} possible near-duplicate pairs written to {out} (nothing deleted for these)")


if __name__ == "__main__":
    run()