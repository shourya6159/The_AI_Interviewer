#!/usr/bin/env python3

from pathlib import Path
import json
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image


# ==================================================
# CONFIGURATION
# ==================================================

SIZE = 300
ROOT = Path(".")

EPOCHS = 30
BATCH_SIZE = 16
NUM_WORKERS = 2
SEED = 42

MODEL_FILE = "clothing_best_300_gray.pth"
ONNX_FILE = "clothing_300_gray.onnx"
LABEL_FILE = "clothing_labels_300_gray.json"

random.seed(SEED)
torch.manual_seed(SEED)


# ==================================================
# GRAYSCALE IMAGE LOADER
# ==================================================

def pil_loader(path):
    """Composite transparency onto white and return grayscale."""
    with Image.open(path) as img:
        rgba = img.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba.size,
            (255, 255, 255, 255),
        )

        rgb = Image.alpha_composite(
            background, rgba
        ).convert("RGB")

        return rgb.convert("L")


# ==================================================
# MODEL ARCHITECTURE
# Input shape: [batch, 1, 300, 300]
# ==================================================

def conv_block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(
            cin,
            cout,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class TinyClothingCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.features = nn.Sequential(
            conv_block(1, 16, 2),
            conv_block(16, 24, 2),
            conv_block(24, 32, 2),
            conv_block(32, 48, 2),
            conv_block(48, 64, 2),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


# ==================================================
# TRANSFORMS
# ==================================================

train_tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
    ),
    transforms.ToTensor(),
])

eval_tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
])


# ==================================================
# LOAD TRAIN AND VALIDATION DATA ONLY
# The test directory is deliberately not loaded here.
# ==================================================

train_ds = datasets.ImageFolder(
    ROOT / "train",
    transform=train_tf,
    loader=pil_loader,
)

val_ds = datasets.ImageFolder(
    ROOT / "val",
    transform=eval_tf,
    loader=pil_loader,
)

class_names = train_ds.classes
num_classes = len(class_names)

if set(class_names) != {"shirt", "suit", "tshirt"}:
    raise ValueError(
        f"Expected shirt, suit and tshirt folders; "
        f"found {class_names}"
    )

if val_ds.classes != class_names:
    raise ValueError(
        "Train and validation class folders differ."
    )

if not train_ds or not val_ds:
    raise ValueError(
        "Training and validation datasets must not be empty."
    )

for split_name, dataset in [
    ("train", train_ds),
    ("val", val_ds),
]:
    counts = torch.bincount(
        torch.tensor(dataset.targets),
        minlength=num_classes,
    )

    if (counts == 0).any():
        raise ValueError(
            f"{split_name} is missing a class."
        )

print("Classes:", train_ds.class_to_idx)
print(
    f"Images: train={len(train_ds)}, "
    f"val={len(val_ds)}"
)

sample, _ = train_ds[0]
assert sample.shape == (1, SIZE, SIZE)
print("Input tensor shape:", tuple(sample.shape))


# ==================================================
# DEVICE AND DATA LOADERS
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
)

val_loader = DataLoader(
    val_ds,
    batch_size=32,
    shuffle=False,
    num_workers=0,
)


# ==================================================
# EVALUATION
# ==================================================

@torch.inference_mode()
def evaluate(model, loader):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    confusion = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.long,
    )

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        predictions = logits.argmax(dim=1)

        total_loss += F.cross_entropy(
            logits,
            labels,
            reduction="sum",
        ).item()

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        indices = (
            labels.cpu() * num_classes
            + predictions.cpu()
        )

        confusion += torch.bincount(
            indices,
            minlength=num_classes * num_classes,
        ).reshape(num_classes, num_classes)

    support = confusion.sum(dim=1).float()
    true_positive = confusion.diag().float()

    recalls = true_positive / support.clamp_min(1)
    present = support > 0

    balanced_accuracy = recalls[present].mean().item()
    accuracy = correct / max(total, 1)
    average_loss = total_loss / max(total, 1)

    return (
        average_loss,
        accuracy,
        balanced_accuracy,
        recalls.tolist(),
    )


# ==================================================
# MODEL AND CLASS-WEIGHTED LOSS
# ==================================================

model = TinyClothingCNN(num_classes).to(device)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters()),
)

counts = torch.bincount(
    torch.tensor(train_ds.targets),
    minlength=num_classes,
).float()

class_weights = counts.sum() / (
    num_classes * counts
)

class_weights = class_weights.to(device)

print("Class counts and loss weights:")

for name, count, weight in zip(
    class_names,
    counts.tolist(),
    class_weights.tolist(),
):
    print(
        f"  {name:8s}: {int(count):5d} images, "
        f"weight={weight:.3f}"
    )

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01,
)

best_val_bal_acc = -1.0


# ==================================================
# TRAINING
# ==================================================

for epoch in range(1, EPOCHS + 1):
    model.train()

    running_loss = 0.0
    total_seen = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = F.cross_entropy(
            logits,
            labels,
            weight=class_weights,
        )

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        total_seen += labels.size(0)

    train_loss = running_loss / max(total_seen, 1)

    (
        val_loss,
        val_accuracy,
        val_balanced_accuracy,
        val_recalls,
    ) = evaluate(model, val_loader)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"train loss={train_loss:.4f} | "
        f"val loss={val_loss:.4f} | "
        f"val accuracy={val_accuracy:.2%} | "
        f"val balanced accuracy="
        f"{val_balanced_accuracy:.2%}"
    )

    print(
        "  Validation recall:",
        {
            name: f"{recall:.2%}"
            for name, recall in zip(
                class_names, val_recalls
            )
        },
    )

    if val_balanced_accuracy > best_val_bal_acc:
        best_val_bal_acc = val_balanced_accuracy

        torch.save(
            {
                "state_dict": model.state_dict(),
                "classes": class_names,
                "class_to_idx": train_ds.class_to_idx,
                "image_size": SIZE,
                "input_channels": 1,
                "val_balanced_accuracy": val_balanced_accuracy,
            },
            MODEL_FILE,
        )

        print("  Saved new best checkpoint.")


# ==================================================
# EXPORT THE BEST CHECKPOINT TO ONNX
# ==================================================

try:
    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=False,
    )
except TypeError:
    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
    )

model = TinyClothingCNN(num_classes).cpu().eval()
model.load_state_dict(checkpoint["state_dict"])

with open(LABEL_FILE, "w", encoding="utf-8") as f:
    json.dump(
        train_ds.class_to_idx,
        f,
        indent=2,
    )

dummy = torch.zeros(1, 1, SIZE, SIZE)

torch.onnx.export(
    model,
    dummy,
    ONNX_FILE,
    input_names=["image"],
    output_names=["logits"],
    opset_version=18,
    dynamo=False,
)

print("\nTraining complete.")
print("Best validation balanced accuracy:",
      f"{best_val_bal_acc:.2%}")
print("Checkpoint:", MODEL_FILE)
print("ONNX model:", ONNX_FILE)
print("Class mapping:", LABEL_FILE)
print("Input format: grayscale [1, 1, 300, 300]")