"""
Part 1 — Data Pipeline
Loads chest X-ray dataset, applies transforms, and fixes class imbalance
with WeightedRandomSampler.
"""

import os
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np


# ImageNet mean/std (used for pretrained ResNet normalization)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def make_weighted_sampler(dataset):
    """Build a WeightedRandomSampler that balances class frequencies."""
    targets = [label for _, label in dataset.samples]
    class_counts = torch.bincount(torch.tensor(targets))
    # Weight per class = 1 / count; assign each sample its class weight
    weights = 1.0 / class_counts.float()
    sample_weights = weights[torch.tensor(targets)]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def get_dataloaders(data_dir: str, batch_size: int = 32, num_workers: int = 4):
    """
    Returns (train_loader, val_loader, test_loader, class_names).

    Expected layout:
        data_dir/
            train/NORMAL/   train/PNEUMONIA/
            val/NORMAL/     val/PNEUMONIA/
            test/NORMAL/    test/PNEUMONIA/
    """
    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, "train"),
        transform=TRAIN_TRANSFORMS,
    )
    val_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, "val"),
        transform=VAL_TRANSFORMS,
    )
    test_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, "test"),
        transform=VAL_TRANSFORMS,
    )

    class_names = train_dataset.classes  # ['NORMAL', 'PNEUMONIA']

    # Print class distributions
    for split_name, ds in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        targets = [label for _, label in ds.samples]
        counts = torch.bincount(torch.tensor(targets))
        print(f"[{split_name}] " + " | ".join(
            f"{class_names[i]}: {counts[i].item()}" for i in range(len(class_names))
        ))

    sampler = make_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,         # replaces shuffle=True
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader, class_names


def show_batch(loader, class_names, n=8, save_path=None):
    """Visualize one batch of images (un-normalized)."""
    images, labels = next(iter(loader))
    images = images[:n]
    labels = labels[:n]

    # Undo ImageNet normalization for display
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    images_display = (images * std + mean).clamp(0, 1)

    fig, axes = plt.subplots(1, n, figsize=(2 * n, 3))
    for ax, img, lbl in zip(axes, images_display, labels):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(class_names[lbl.item()], fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Batch visualization saved to {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "chest_xray")

    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        DATA_DIR, batch_size=32
    )
    print(f"\nClasses: {class_names}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}")

    show_batch(train_loader, class_names, save_path="sample_batch.png")
