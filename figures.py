import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def save_training_curves(history, path):
    epochs = [row["epoch"] for row in history]
    best_epoch = min(history, key=lambda row: row["val_loss"])["epoch"]
    figure, panels = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, metric, title in zip(panels, ("loss", "accuracy"), ("Кросс-энтропия", "Accuracy"), strict=True):
        for split, name, color in (("train", "Обучение", "#176f84"), ("val", "Валидация", "#d15a32")):
            values = [row[f"{split}_{metric}"] for row in history]
            axis.plot(epochs, values, marker="o", markersize=3, color=color, label=name)
        axis.axvline(best_epoch, color="#686b76", linestyle="--", linewidth=1, label="Выбранная эпоха")
        axis.set(title=title, xlabel="Эпоха", xticks=epochs)
        axis.grid(alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    panels[1].yaxis.set_major_formatter(PercentFormatter(1))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_confusion(matrix, path):
    figure, axis = plt.subplots(figsize=(6, 5.2), layout="constrained")
    image = axis.imshow(matrix, cmap="Blues", vmin=0)
    for (row, column), value in np.ndenumerate(matrix):
        color = "white" if value > matrix.max() * 0.55 else "#23334a"
        axis.text(column, row, value, ha="center", va="center", color=color, fontsize=9)
    axis.set(
        title="Матрица ошибок на независимом тесте",
        xlabel="Предсказанный класс", ylabel="Истинный класс",
        xticks=range(10), yticks=range(10)  )
    figure.colorbar(image, ax=axis, shrink=0.78, label="Изображений")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_predictions(images, labels, predictions, path):
    mistakes = np.flatnonzero(labels != predictions)
    examples = np.flatnonzero(labels == predictions)
    indices = np.concatenate((mistakes[:5], examples))[:10]
    figure, axes = plt.subplots(2, 5, figsize=(8.2, 3.8), layout="constrained")
    figure.suptitle("Разметка → предсказание на независимом тесте")
    for index, axis in enumerate(axes.flat):
        axis.set_axis_off()
        if index < len(indices):
            sample = indices[index]
            expected, predicted = int(labels[sample]), int(predictions[sample])
            axis.imshow(images[sample], cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"{expected} → {predicted}", color="#126147" if expected == predicted else "#aa3028")
    figure.savefig(path, dpi=160)
    plt.close(figure)