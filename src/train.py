"""Train the dual-branch model. The best checkpoint is chosen on VALIDATION accuracy only."""
import argparse
import random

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
    train = optimizer is not None
    model.train(train)
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()

    random.seed(settings.seed); np.random.seed(settings.seed); torch.manual_seed(settings.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_ds = datasets.ImageFolder(settings.data_dir / "train", transform=train_transform)
    val_ds = datasets.ImageFolder(settings.data_dir / "val", transform=eval_transform)
    assert train_ds.class_to_idx == val_ds.class_to_idx, "class folders differ between train and val"
    print("class_to_idx:", train_ds.class_to_idx)  # saved in the checkpoint, used by the API
    train_dl = DataLoader(train_ds, a.batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, a.batch_size, shuffle=False, num_workers=2)

    model = DeepFakeDetector(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=a.epochs)

    best = 0.0
    settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        tl, ta = run_epoch(model, train_dl, criterion, device, optimizer)
        vl, va = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        print(f"epoch {epoch:02d} | train loss {tl:.4f} acc {ta:.2%} | val loss {vl:.4f} acc {va:.2%}")
        if va > best:
            best = va
            torch.save({
                "trained": True,
                "version": MODEL_VERSION,
                "state_dict": model.state_dict(),
                "config": {"embed_dim": 128, "image_size": settings.image_size},
                "class_to_idx": dict(train_ds.class_to_idx),
                "val_accuracy": va,
            }, settings.checkpoint_path)
            print(f"  saved best checkpoint (val acc {va:.2%})")
    print(f"done. best val accuracy {best:.2%} -> {settings.checkpoint_path}")


if __name__ == "__main__":
    main()
