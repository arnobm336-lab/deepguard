"""Train DeepGuard using a rebuilt dataset root (train/val/test ImageFolder layout)."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets

from app.config import MODEL_VERSION, settings
from app.model import DeepFakeDetector
from app.preprocessing import eval_transform, train_transform


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / max(total, 1), correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=settings.data_dir / "rebuilt_v2")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checkpoint", type=Path, default=settings.checkpoint_path)
    a = ap.parse_args()

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| data:", a.data_root)

    train_ds = datasets.ImageFolder(a.data_root / "train", transform=train_transform)
    val_ds = datasets.ImageFolder(a.data_root / "val", transform=eval_transform)
    if train_ds.class_to_idx != val_ds.class_to_idx:
        raise SystemExit("Train/validation class folders differ.")
    if set(train_ds.class_to_idx) != {"fake", "real"}:
        raise SystemExit(f"Expected real/fake classes; found {train_ds.class_to_idx}")
    print("class_to_idx:", train_ds.class_to_idx)
    print("train:", len(train_ds), "validation:", len(val_ds))
    if not len(train_ds) or not len(val_ds):
        raise SystemExit("Train and validation folders must both contain images.")

    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True,
                          num_workers=a.workers, pin_memory=torch.cuda.is_available())
    val_dl = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False,
                        num_workers=a.workers, pin_memory=torch.cuda.is_available())

    model = DeepFakeDetector(pretrained=True).to(device)
    # Inverse-frequency class weights (in case real/fake counts differ) and
    # label smoothing, which improves calibration and reduces the model's
    # overconfident "99% REAL" answers on out-of-distribution images.
    counts = torch.bincount(torch.tensor(train_ds.targets), minlength=2).float()
    class_weights = (counts.sum() / (2 * counts.clamp(min=1))).to(device)
    print("class counts:", counts.tolist(), "weights:", class_weights.tolist())
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=a.epochs)
    best_acc = -1.0
    a.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, a.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_dl, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        print(f"epoch {epoch:02d}/{a.epochs} | train loss {train_loss:.4f} acc {train_acc:.2%} "
              f"| val loss {val_loss:.4f} acc {val_acc:.2%}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "trained": True, "version": MODEL_VERSION, "state_dict": model.state_dict(),
                "config": {"embed_dim": 128, "image_size": settings.image_size},
                "class_to_idx": dict(train_ds.class_to_idx),
                "val_accuracy": val_acc, "data_root": str(a.data_root.resolve()),
                "epoch": epoch,
            }, a.checkpoint)
            print("  saved best checkpoint:", a.checkpoint)
    print(f"Training complete. Best validation accuracy: {best_acc:.2%}")


if __name__ == "__main__":
    main()
