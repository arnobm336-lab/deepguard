"""Evaluate a trained checkpoint on a selected ImageFolder split."""
import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets

from app.config import settings
from app.inference import Predictor
from app.preprocessing import eval_transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=settings.data_dir / "rebuilt_v2")
    ap.add_argument("--split", choices=["test", "external_test"], default="test")
    ap.add_argument("--output", type=Path, default=Path("models/metrics/rebuilt_v2_metrics.json"))
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()

    folder = a.data_root / a.split
    if not folder.is_dir():
        raise SystemExit(f"Split folder not found: {folder}")
    predictor = Predictor(settings.checkpoint_path)
    if not predictor.ready:
        raise SystemExit(predictor.error)

    ds = datasets.ImageFolder(folder, transform=eval_transform)
    if not ds.samples:
        raise SystemExit(f"No images found in {folder}")
    remap = {i: predictor.class_to_idx[name] for name, i in ds.class_to_idx.items()}
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=2)
    preds, labels = [], []
    with torch.inference_mode():
        for x, y in loader:
            logits = predictor.model(x.to(predictor.device))
            preds.extend(logits.argmax(1).cpu().tolist())
            labels.extend([remap[int(v)] for v in y])

    names = ["real", "fake"]
    idx_to_name = {v: k for k, v in predictor.class_to_idx.items()}
    label_names = [idx_to_name[i] for i in sorted(idx_to_name)]
    fake_idx = predictor.class_to_idx["fake"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, pos_label=fake_idx, average="binary", zero_division=0
    )
    result = {
        "split": a.split,
        "data_root": str(a.data_root.resolve()),
        "num_images": len(labels),
        "accuracy": accuracy_score(labels, preds),
        "fake_precision": precision,
        "fake_recall": recall,
        "fake_f1": f1,
        "confusion_matrix_labels": label_names,
        "confusion_matrix": confusion_matrix(labels, preds, labels=sorted(idx_to_name)).tolist(),
        "classification_report": classification_report(
            labels, preds, labels=sorted(idx_to_name), target_names=label_names,
            output_dict=True, zero_division=0
        ),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("Saved:", a.output)


if __name__ == "__main__":
    main()
