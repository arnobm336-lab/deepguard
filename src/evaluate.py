"""Evaluate the saved checkpoint and write models/metrics/metrics.json (read by /api/model-info).

data/test            -> "in_distribution" (same sources as training)
data/external_test   -> "cross_source"    (optional, a source never used in training)
"""
import json

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets

from app.config import settings
from app.inference import Predictor
from app.preprocessing import eval_transform


def evaluate_folder(predictor: Predictor, folder) -> dict:
    ds = datasets.ImageFolder(folder, transform=eval_transform)
    # translate this folder's labels into the checkpoint's class indices
    remap = {i: predictor.class_to_idx[name] for name, i in ds.class_to_idx.items()}
    preds, labels = [], []
    with torch.inference_mode():
        for x, y in DataLoader(ds, batch_size=64, num_workers=2):
            out = predictor.model(x.to(predictor.device)).argmax(1).cpu()
            preds += out.tolist()
            labels += [remap[int(v)] for v in y]
    fake = predictor.class_to_idx["fake"]  # FAKE is the positive class
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, pos_label=fake, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f1, "num_images": len(labels)}


def main() -> None:
    predictor = Predictor(settings.checkpoint_path)
    if not predictor.ready:
        raise SystemExit(predictor.error)
    metrics = {"positive_class": "fake", "in_distribution": evaluate_folder(predictor, settings.data_dir / "test")}
    ext = settings.data_dir / "external_test"
    if ext.is_dir() and any(ext.iterdir()):
        metrics["cross_source"] = evaluate_folder(predictor, ext)
    settings.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    settings.metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
