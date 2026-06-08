from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


def list_classes(train_dir: str | Path, limit: int | None = None) -> list[str]:
    train_dir = Path(train_dir)
    classes = sorted(
        item.name for item in train_dir.iterdir()
        if item.is_dir()
    )
    if limit is not None:
        classes = classes[:limit]
    return classes


def load_feature_vectors(
    data_dir: str | Path,
    selected_classes: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Load course-provided .pt features for selected classes."""
    data_dir = Path(data_dir)
    class_to_label = {class_name: i for i, class_name in enumerate(selected_classes)}
    features: list[np.ndarray] = []
    labels: list[int] = []

    for class_name in tqdm(selected_classes, desc=f"Loading features from {data_dir.name}"):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            continue
        for file_name in os.listdir(class_dir):
            if not file_name.endswith(".pt"):
                continue
            feature = torch.load(class_dir / file_name, map_location="cpu")
            features.append(feature.numpy().flatten())
            labels.append(class_to_label[class_name])

    return np.asarray(features), np.asarray(labels)


def build_image_loaders(
    data_root: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[dict[str, DataLoader], dict[str, int], list[str]]:
    """Create train/val ImageFolder dataloaders for CUB-style folders."""
    data_root = Path(data_root)
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    data_transforms = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]),
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]),
    }

    image_datasets = {
        split: datasets.ImageFolder(data_root / split, data_transforms[split])
        for split in ("train", "val")
    }
    loaders = {
        split: DataLoader(
            image_datasets[split],
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
        )
        for split in ("train", "val")
    }
    sizes = {split: len(image_datasets[split]) for split in ("train", "val")}
    return loaders, sizes, image_datasets["train"].classes

