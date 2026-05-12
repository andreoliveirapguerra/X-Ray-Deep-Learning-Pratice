"""
Part 4 — Evaluation
Load best checkpoint, run inference on test set, compute clinical metrics,
and plot confusion matrix + ROC curve.
"""

import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (works without a display)

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
)

from dataset import get_dataloaders
from model import build_model

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "best_model.pth")


@torch.no_grad()
def run_inference(model, loader, device):
    """Return (all_labels, all_preds, all_probs) arrays over the full loader."""
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []   # softmax probabilities for each class

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu()
        preds = probs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds.numpy())
        all_probs.extend(probs.numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


def plot_confusion_matrix(labels, preds, class_names, save_path="confusion_matrix.png"):
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_roc_curve(labels, probs, pos_label_index, class_names, save_path="roc_curve.png"):
    """
    Plot ROC curve for the positive class (Pneumonia).
    `pos_label_index` is the index of the PNEUMONIA class in class_names.
    """
    pos_probs = probs[:, pos_label_index]
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(
        labels,
        pos_probs,
        pos_label=pos_label_index,
        name=f"ResNet18 ({class_names[pos_label_index]})",
        ax=ax,
    )
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_title("ROC Curve — Pneumonia Detection")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"ROC curve saved to {save_path}")
    plt.close()


def evaluate(data_dir: str, checkpoint_path: str = CHECKPOINT_PATH, batch_size: int = 32, num_workers: int = 4):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    # Load checkpoint
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}\nRun train.py first.")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint.get("class_names", ["NORMAL", "PNEUMONIA"])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}  (val_loss={checkpoint['val_loss']:.4f})")
    print(f"Classes: {class_names}\n")

    # Data — we only need test_loader
    _, _, test_loader, _ = get_dataloaders(data_dir, batch_size=batch_size, num_workers=num_workers)

    # Model
    model = build_model(num_classes=len(class_names), freeze_backbone=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Inference
    labels, preds, probs = run_inference(model, test_loader, device)

    # ------------------------------------------------------------------ #
    # Metrics
    # ------------------------------------------------------------------ #
    print("=" * 50)
    print("Classification Report")
    print("=" * 50)
    print(classification_report(labels, preds, target_names=class_names, digits=4))

    # AUC-ROC (using probability of the positive class: PNEUMONIA)
    pneumonia_idx = class_names.index("PNEUMONIA")
    auc = roc_auc_score(labels, probs[:, pneumonia_idx])
    print(f"AUC-ROC (Pneumonia vs Normal): {auc:.4f}")

    # Clinical note
    print()
    print("Clinical note:")
    print("  Recall (sensitivity) for PNEUMONIA is the most critical metric —")
    print("  a missed pneumonia is far worse than a false alarm.")

    # ------------------------------------------------------------------ #
    # Plots
    # ------------------------------------------------------------------ #
    out_dir = os.path.dirname(os.path.abspath(__file__))
    plot_confusion_matrix(labels, preds, class_names, save_path=os.path.join(out_dir, "confusion_matrix.png"))
    plot_roc_curve(labels, probs, pneumonia_idx, class_names, save_path=os.path.join(out_dir, "roc_curve.png"))

    # ------------------------------------------------------------------ #
    # Success criteria check
    # ------------------------------------------------------------------ #
    from sklearn.metrics import accuracy_score, recall_score
    acc = accuracy_score(labels, preds)
    recall_pneumonia = recall_score(labels, preds, pos_label=pneumonia_idx)

    print("\n" + "=" * 50)
    print("Success Criteria")
    print("=" * 50)
    targets = {"Accuracy ≥ 85%": (acc, 0.85), "Pneumonia Recall ≥ 90%": (recall_pneumonia, 0.90), "AUC-ROC ≥ 0.90": (auc, 0.90)}
    for name, (value, threshold) in targets.items():
        status = "PASS" if value >= threshold else "FAIL"
        print(f"  [{status}] {name}: {value:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate chest X-ray pneumonia detector")
    parser.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "data", "chest_xray"))
    parser.add_argument("--checkpoint", default=CHECKPOINT_PATH)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    evaluate(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
