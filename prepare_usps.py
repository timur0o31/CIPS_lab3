import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from torchvision.datasets import USPS

DATA = Path(__file__).resolve().parent / "data"
SEED = 42
PER_DIGIT = 6


def select_indices(labels):
    rng = np.random.default_rng(SEED)
    indices = []
    for digit in range(10):
        candidates = np.flatnonzero(labels == digit)
        indices.extend(rng.choice(candidates, size=PER_DIGIT, replace=False))
    rng.shuffle(indices)
    return indices


def main():
    dataset = USPS(root=DATA / "USPS", train=False, download=True)
    indices = select_indices(np.asarray(dataset.targets))
    test = DATA / "test"
    manifest = test / "labels.csv"

    with TemporaryDirectory(dir=DATA) as folder:
        staging = Path(folder)
        (staging / "images").mkdir()
        with (staging / "labels.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["file", "label", "source_index"])
            for number, index in enumerate(indices, start=1):
                image, label = dataset[int(index)]
                name = f"images/{number:02d}.png"
                image.save(staging / name)
                writer.writerow([name, label, index])

        files = sorted((staging / "images").glob("*.png")) + [staging / "labels.csv"]
        for source in files:
            target = test / source.relative_to(staging)
            if target.exists() and target.read_bytes() != source.read_bytes():
                raise FileExistsError(f"В папке уже есть другой файл: {target}")

        (test / "images").mkdir(parents=True, exist_ok=True)
        for source in files:
            source.replace(test / source.relative_to(staging))

    print(f"USPS: {len(indices)} из {len(dataset)} изображений, по {PER_DIGIT} на цифру.")
    print(f"Разметка: {manifest}")


if __name__ == "__main__":
    main()
