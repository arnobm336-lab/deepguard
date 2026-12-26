"""Step 4: 80/10/10 split of data/processed into data/train, data/val, data/test (fixed seed).

Limitation: FFHQ and StyleGAN images carry no identity labels, so the split cannot be identity-aware.
Exact and near duplicates were removed beforehand to limit leakage.
"""
import random
import shutil

from app.config import settings


def run() -> None:
    for split in ("train", "val", "test"):  # derived folders: safe to rebuild
        shutil.rmtree(settings.data_dir / split, ignore_errors=True)
    for label in ("real", "fake"):
        files = sorted(p for p in (settings.data_dir / "processed" / label).glob("*") if p.is_file())
        random.Random(settings.seed).shuffle(files)
        n_train, n_val = int(len(files) * 0.8), int(len(files) * 0.1)
        parts = {"train": files[:n_train], "val": files[n_train:n_train + n_val], "test": files[n_train + n_val:]}
        for split, items in parts.items():
            out = settings.data_dir / split / label
            out.mkdir(parents=True, exist_ok=True)
            for p in items:
                shutil.copy2(p, out / p.name)
        print(label, {k: len(v) for k, v in parts.items()})


if __name__ == "__main__":
    run()
