from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch import nn, optim
from tqdm import tqdm

from .data import build_image_loaders
from .models import se_resnet18


def train_model(
    model: nn.Module,
    dataloaders,
    dataset_sizes,
    device: torch.device,
    epochs: int,
    lr: float,
    output: str | Path,
) -> tuple[nn.Module, dict[str, list[float]]]:
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 40], gamma=0.1)

    since = time.time()
    best_weights = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        for phase in ("train", "val"):
            model.train() if phase == "train" else model.eval()
            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in tqdm(dataloaders[phase], desc=phase):
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data).item()

            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects / dataset_sizes[phase]
            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_acc"].append(epoch_acc)
            print(f"{phase}: loss={epoch_loss:.4f}, acc={epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_weights = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), output)

    elapsed = time.time() - since
    print(f"Training finished in {elapsed / 60:.1f} min; best val acc={best_acc:.4f}")
    model.load_state_dict(best_weights)
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SE-ResNet on the CUB-style course dataset.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output", default="best_cnn_model.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloaders, dataset_sizes, class_names = build_image_loaders(
        args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = se_resnet18(num_classes=len(class_names)).to(device)
    train_model(model, dataloaders, dataset_sizes, device, args.epochs, args.lr, args.output)


if __name__ == "__main__":
    main()

