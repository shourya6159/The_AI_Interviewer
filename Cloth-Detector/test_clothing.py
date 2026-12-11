#!/usr/bin/env python3

from pathlib import Path
import argparse
import time
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image


SIZE = 300
DEFAULT_CHECKPOINT = "clothing_best_300_gray.pth"


# --------------------------------------------------
# Model architecture (must match training)
# --------------------------------------------------

def conv_block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(
            cin, cout, kernel_size=3,
            stride=stride, padding=1, bias=False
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


# --------------------------------------------------
# Grayscale preprocessing (matches training)
# --------------------------------------------------

def pil_loader(path):
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        background = Image.new(
            "RGBA", rgba.size, (255, 255, 255, 255)
        )
        rgb = Image.alpha_composite(
            background, rgba
        ).convert("RGB")
        return rgb.convert("L")


image_transform = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
])


# --------------------------------------------------
# Load model
# --------------------------------------------------

def load_model(checkpoint_path):
    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path.resolve()}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    try:
        checkpoint = torch.load(
            path, map_location=device, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    classes = checkpoint["classes"]

    if (
        checkpoint.get("image_size", SIZE) != SIZE
        or checkpoint.get("input_channels", 1) != 1
    ):
        raise ValueError(
            "This script requires a 300x300 grayscale checkpoint."
        )

    model = TinyClothingCNN(len(classes)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model, classes, device


@torch.inference_mode()
def predict_tensor(model, tensor, device):
    logits = model(tensor.unsqueeze(0).to(device))
    return torch.softmax(logits, dim=1)[0].cpu()


# --------------------------------------------------
# Single-image mode
# --------------------------------------------------

def classify_image(path, model, classes, device):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    image = pil_loader(str(path))
    tensor = image_transform(image)
    probs = predict_tensor(model, tensor, device)

    for i in torch.argsort(probs, descending=True).tolist():
        print(f"{classes[i]:8s}: {probs[i].item() * 100:.2f}%")

    best = int(probs.argmax())
    print(f"\nPREDICTION: {classes[best].upper()}")


# --------------------------------------------------
# Live webcam mode
# IMPORTANT: called only when --live is specified.
# --------------------------------------------------

def live_detection(model, classes, device, camera=0, smooth=5):
    try:
        import cv2
    except ImportError:
        raise SystemExit(
            "Install OpenCV with: "
            "python3 -m pip install opencv-python"
        )

    # No VideoCapture is created anywhere outside this function.
    cap = cv2.VideoCapture(camera, cv2.CAP_V4L2)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot open camera {camera}. Try --camera 1."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    recent = deque(maxlen=smooth)
    previous_time = time.perf_counter()
    fps = 0.0

    print("Live detection running. Press Q or Esc to quit.")

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                print("Unable to read camera frame.")
                break

            frame = cv2.flip(frame, 1)

            # BGR -> grayscale -> resize to 300x300.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(
                gray, (SIZE, SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            # Shape: [1, 300, 300], range: [0, 1].
            tensor = (
                torch.from_numpy(small.copy())
                .unsqueeze(0)
                .float()
                / 255.0
            )

            probs = predict_tensor(model, tensor, device)
            recent.append(probs)
            averaged = torch.stack(list(recent)).mean(dim=0)

            best = int(averaged.argmax())
            name = classes[best]
            confidence = averaged[best].item() * 100

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous_time, 1e-9)
            fps = (
                instant_fps if fps == 0
                else 0.85 * fps + 0.15 * instant_fps
            )
            previous_time = now

            cv2.rectangle(
                frame, (10, 10), (630, 125), (20, 20, 20), -1
            )

            cv2.putText(
                frame,
                f"{name.upper()} ({confidence:.1f}%)",
                (20, 43),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (70, 240, 100), 2, cv2.LINE_AA,
            )

            scores = sorted(
                [
                    (classes[i], averaged[i].item() * 100)
                    for i in range(len(classes))
                ],
                key=lambda x: x[1],
                reverse=True,
            )

            score_text = " | ".join(
                f"{label}: {score:.1f}%"
                for label, score in scores
            )

            cv2.putText(
                frame, score_text, (20, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (255, 255, 255), 1, cv2.LINE_AA,
            )

            cv2.putText(
                frame, f"Loop: {fps:.1f} FPS | Q to quit",
                (20, 108), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (220, 220, 220), 1, cv2.LINE_AA,
            )

            cv2.imshow("300x300 Grayscale Clothing Classifier", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


# --------------------------------------------------
# Test-set evaluation (no webcam)
# --------------------------------------------------

def evaluate_test_set(test_dir, model, classes, device):
    path = Path(test_dir)

    if not path.is_dir():
        raise FileNotFoundError(
            f"Test directory not found: {path.resolve()}"
        )

    ds = datasets.ImageFolder(
        path,
        transform=image_transform,
        loader=pil_loader,
    )

    if ds.classes != classes:
        raise ValueError(
            f"Class mismatch: model={classes}, test={ds.classes}"
        )

    if len(ds) == 0:
        raise ValueError("Test dataset is empty.")

    loader = DataLoader(
        ds, batch_size=16, shuffle=False, num_workers=0
    )

    n = len(classes)
    matrix = torch.zeros(n, n, dtype=torch.long)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            predictions = logits.argmax(1)

            total_loss += F.cross_entropy(
                logits, labels, reduction="sum"
            ).item()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            indices = labels.cpu() * n + predictions.cpu()
            matrix += torch.bincount(
                indices, minlength=n * n
            ).reshape(n, n)

    support = matrix.sum(1).float()
    tp = matrix.diag().float()
    predicted = matrix.sum(0).float()

    recall = tp / support.clamp_min(1)
    precision = tp / predicted.clamp_min(1)
    f1 = (
        2 * precision * recall
        / (precision + recall).clamp_min(1e-12)
    )

    balanced = recall[support > 0].mean().item()

    print(f"Test images: {total}")
    print(f"Test loss: {total_loss / total:.4f}")
    print(f"Overall accuracy: {correct / total:.2%}")
    print(f"Balanced accuracy: {balanced:.2%}")

    print("\nPer-class metrics:")
    for i, label in enumerate(classes):
        print(
            f"{label:8s} "
            f"Precision={precision[i].item():.2%} "
            f"Recall={recall[i].item():.2%} "
            f"F1={f1[i].item():.2%}"
        )

    print("\nConfusion matrix (rows=true, columns=predicted):")
    print("true/pred".ljust(12) + "".join(
        label.rjust(10) for label in classes
    ))

    for label, row in zip(classes, matrix.tolist()):
        print(label.ljust(12) + "".join(
            str(x).rjust(10) for x in row
        ))


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
    )

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--live",
        action="store_true",
        help="Open the webcam for live detection.",
    )
    modes.add_argument(
        "--image",
        help="Classify one image.",
    )

    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--smooth", type=int, default=5)
    parser.add_argument("--test-dir", default="test")

    args = parser.parse_args()

    if args.smooth < 1:
        parser.error("--smooth must be >= 1")

    model, classes, device = load_model(args.checkpoint)

    print("Model:", Path(args.checkpoint).resolve())
    print("Device:", device)
    print("Classes:", classes)

    # Webcam is accessed only in this branch.
    if args.live:
        live_detection(
            model, classes, device,
            camera=args.camera,
            smooth=args.smooth,
        )
    elif args.image:
        classify_image(args.image, model, classes, device)
    else:
        # Default mode tests only ./test. No camera access.
        evaluate_test_set(
            args.test_dir, model, classes, device
        )


if __name__ == "__main__":
    main()