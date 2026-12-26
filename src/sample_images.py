"""Copy (never move/delete) a random sample of N images per class into data/raw.

Example:
  python -m src.sample_images --real-src downloads/<real folder> --fake-src downloads/<fake folder> --n 2000
"""
import argparse
import random
import shutil
from pathlib import Path

from app.config import settings

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def sample(src: Path, dst: Path, n: int, seed: int) -> None:
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found under {src}")
    random.Random(seed).shuffle(files)
    dst.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(files[:n]):
        shutil.copy2(p, dst / f"{dst.name}_{i:05d}{p.suffix.lower()}")
    print(f"{dst}: copied {min(n, len(files))} of {len(files)} images found")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-src", type=Path, required=True)
    ap.add_argument("--fake-src", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    sample(a.real_src, settings.data_dir / "raw/real", a.n, settings.seed)
    sample(a.fake_src, settings.data_dir / "raw/fake", a.n, settings.seed)
