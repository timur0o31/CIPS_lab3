import argparse
import csv
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

LAB = Path(__file__).resolve().parent
SEED = 42
VAL_SIZE = 6000
BATCH_SIZE = 128
IMAGE_SIZE = 28

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))

def prepare_image(image):
    gray = image.convert('L')
    pixels = np.asarray(gray)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) > 127:
        gray = ImageOps.invert(gray)
    foreground = gray.point(lambda x: 255 if x > 24 else 0)
    bounds = foreground.getbbox()
    if bounds is None:
        raise ValueError("Image must contain a visible digit")
    digit = gray.crop(bounds)
    factor = 20 / max(digit.size)
    size = tuple(max(1, round(side * factor)) for side in digit.size)
    digit = digit.resize(size, Image.Resampling.BILINEAR)
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
    canvas.paste(digit, tuple((IMAGE_SIZE - side) // 2 for side in size))
    return torch.from_numpy(np.array(canvas)).unsqueeze(0)

def split_indices(size, validation_size):
    if not 0 < validation_size < size:
        raise ValueError("Both training and validation split must be nonempty")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(SEED))
    return order[validation_size:], order[:validation_size]

def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    size = len(loader.dataset)
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc="Training", disable=not training):
            images = images.to(device, dtype=torch.float32).div_(255)
            labels = labels.to(device)
            if training:
                reduced = F.interpolate(images[::2], size=(8, 8), mode="area")
                images[::2] = F.interpolate(reduced, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
                optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * labels.numel()
            correct += (logits.detach().argmax(dim=1) == labels).sum()
    return loss_sum.item() / size, correct.item() / size

def train_classifier(cache, results, epochs, device):
    if __package__:
        from .figures import save_training_curves
    else:
        from figures import save_training_curves

    torch.manual_seed(SEED)
    print("Подготовка изображений MNIST…", flush=True)
    source = MNIST(cache, train=True, download=True)
    images = torch.stack([prepare_image(Image.fromarray(image.numpy())) for image in source.data])
    train_indices, val_indices = split_indices(len(source), VAL_SIZE)
    training = TensorDataset(images[train_indices], source.targets[train_indices])
    validation = TensorDataset(images[val_indices], source.targets[val_indices])
    batches = DataLoader(training, batch_size=BATCH_SIZE, shuffle=True)
    clean_batches = DataLoader(training, batch_size=BATCH_SIZE)
    validation_batches = DataLoader(validation, batch_size=BATCH_SIZE)

    results.mkdir(parents=True, exist_ok=True)
    model = DigitCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss = float("inf")
    history = []
    print(f"{device} | train={len(training)} | val={len(validation)} | epochs={epochs}", flush=True)

    for epoch in range(1, epochs + 1):
        run_epoch(model, batches, loss_fn, device, optimizer)
        train_loss, train_accuracy = run_epoch(model, clean_batches, loss_fn, device)
        val_loss, val_accuracy = run_epoch(model, validation_batches, loss_fn, device)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "val_loss": val_loss, "val_accuracy": val_accuracy,
        })
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({"epoch": epoch, "state_dict": model.state_dict()}, results / "best.pt")
        print(
            f"{epoch:02}/{epochs:02} | train loss {train_loss:.4f}, acc {train_accuracy:.2%} | "
            f"val loss {val_loss:.4f}, acc {val_accuracy:.2%}", flush=True,
        )

    with (results / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    save_training_curves(history, results / "training.png")


def load_checkpoint(checkpoint, device):
    model = DigitCNN().to(device)
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(weights["state_dict"])
    return model.eval(), weights["epoch"]


def evaluate_test_set(test_manifest, results, device):
    if __package__:
        from .figures import save_confusion, save_predictions
    else:
        from figures import save_confusion, save_predictions

    with test_manifest.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    if not records:
        raise ValueError("Test manifest contains no images")

    images = []
    for sample in records:
        with Image.open(test_manifest.parent / sample["file"]) as image:
            images.append(prepare_image(image))
    batch = torch.stack(images)
    labels = torch.tensor([int(sample["label"]) for sample in records], device=device)
    model, best_epoch = load_checkpoint(results / "best.pt", device)
    with torch.inference_mode():
        logits = model(batch.to(device, dtype=torch.float32).div_(255))
        scores, predicted = logits.softmax(dim=1).max(dim=1)
        loss = F.cross_entropy(logits, labels).item()
    predictions = predicted.cpu().numpy()
    expected = labels.cpu().numpy()
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (expected, predictions), 1)
    correct = int(np.trace(confusion))

    for sample, digit, confidence in zip(records, predictions, scores.cpu().tolist(), strict=True):
        sample["predicted"] = int(digit)
        sample["probability"] = round(confidence, 6)
    with (results / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "checkpoint_epoch": best_epoch, "count": len(records), "correct": correct,
        "accuracy": correct / len(records), "loss": loss, "confusion": confusion.tolist(),
    }
    (results / "test_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    save_confusion(confusion, results / "confusion.png")
    save_predictions(batch[:, 0].numpy(), expected, predictions, results / "predictions.png")
    print(f"Test: {correct}/{len(records)} ({summary['accuracy']:.2%}), loss {loss:.4f}")


def predict_digit(path, checkpoint, device):
    model, _ = load_checkpoint(checkpoint, device)
    with Image.open(path) as image:
        prepared = prepare_image(image)
    with torch.inference_mode():
        inputs = prepared.unsqueeze(0).to(device, dtype=torch.float32).div_(255)
        score, digit = model(inputs).softmax(dim=1).max(dim=1)
    print(f"{path.name}: digit {digit.item()} (softmax {score.item():.2%})")


def show_history(results):
    with (results / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("В history.csv нет результатов обучения.")

    best = min(rows, key=lambda row: float(row["val_loss"]))
    print("Эпоха   Train loss   Val loss   Train acc   Val acc   Δ Val acc, п.п.")
    previous_accuracy = None
    for row in rows:
        accuracy = float(row["val_accuracy"])
        change = "—"
        if previous_accuracy is not None:
            change = f"{100 * (accuracy - previous_accuracy):+.2f}"
        marker = "  ← min val_loss" if row is best else ""
        print(
            f"{row['epoch']:>5}   {float(row['train_loss']):10.5f}   "
            f"{float(row['val_loss']):8.5f}   {float(row['train_accuracy']):9.2%}   "
            f"{accuracy:7.2%}   {change:>9}{marker}"
        )
        previous_accuracy = accuracy


def main():
    parser = argparse.ArgumentParser(description="Classify handwritten digits with a small CNN.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--results", type=Path, default=LAB / "results")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("history", help="Сравнить эпохи по results/history.csv")
    download = commands.add_parser("download", help="Скачать и проверить MNIST без обучения")
    training = commands.add_parser("train")
    for command in (download, training):
        command.add_argument("--cache", type=Path, default=LAB / "data")
    training.add_argument("--epochs", type=int, default=12)
    testing = commands.add_parser("evaluate")
    testing.add_argument("--manifest", type=Path, default=LAB / "data" / "test" / "labels.csv")
    inference = commands.add_parser("predict")
    inference.add_argument("image", type=Path)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(4)
    try:
        if args.command == "history":
            show_history(args.results)
        elif args.command == "download":
            dataset = MNIST(root=args.cache, train=True, download=True)
            print(f"MNIST: {len(dataset)} обучающих изображений. Папка: {dataset.raw_folder}")
        elif args.command == "train":
            if args.epochs < 1:
                parser.error("--epochs must be positive")
            train_classifier(args.cache, args.results, args.epochs, device)
        elif args.command == "evaluate":
            evaluate_test_set(args.manifest, args.results, device)
        else:
            predict_digit(args.image, args.results / "best.pt", device)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
