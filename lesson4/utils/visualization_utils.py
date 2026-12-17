"""Графики точности, ошибок классификации, градиентов и карт признаков."""

import matplotlib
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .comparison_utils import ROOT


def save_plot(figure, filename):
    """Сохранить PNG без открытия отдельного окна."""
    folder = ROOT / "plots"
    folder.mkdir(exist_ok=True)
    figure.savefig(folder / filename, dpi=130, bbox_inches="tight")
    plt.close(figure)


def plot_curves(histories, filename, title):
    """Показать на соседних графиках точность на train и test."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for axis, key, label in zip(axes, ("train_accuracy", "test_accuracy"), ("Train", "Test")):
        for name, rows in histories.items():
            epochs = [row["epoch"] for row in rows]
            axis.plot(epochs, [row[key] * 100 for row in rows], marker=".", label=name)
        axis.set(title=label, xlabel="Эпоха", ylabel="Точность, %")
        axis.grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.suptitle(title)
    save_plot(figure, filename)


def plot_confusion(labels, predictions):
    """Показать для каждой модели число ошибок по классам CIFAR-10."""
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for axis, (name, predicted) in zip(axes, predictions.items()):
        matrix = confusion_matrix(labels, predicted, labels=range(10))
        display = ConfusionMatrixDisplay(matrix)
        display.plot(ax=axis, colorbar=False, cmap="Blues", values_format="d", text_kw={"fontsize": 8})
        axis.set(title=name, xlabel="Ответ модели", ylabel="Верный класс")
    save_plot(figure, "cifar_confusion.png")


def plot_gradients(gradients, filename):
    """Показать средний модуль градиента на первой и последней эпохах."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for name, rows in gradients.items():
        for axis, epoch in zip(axes, (1, rows[-1]["epoch"])):
            values = [row["mean_abs_grad"] for row in rows if row["epoch"] == epoch]
            axis.plot(range(1, len(values) + 1), values, marker="o", label=name)
            axis.set(yscale="log", title=f"Эпоха {epoch}", xlabel="Номер слоя с весами")
            axis.grid(alpha=0.25)
    axes[0].set_ylabel("Средний модуль градиента")
    axes[1].legend(fontsize=8)
    save_plot(figure, filename)


@torch.no_grad()
def plot_features(models, image, filename, first_layer):
    """Для одной цифры показать четыре канала каждой обученной сети."""
    figure, axes = plt.subplots(len(models), 5, figsize=(9, 7), layout="constrained")
    for row, (name, model) in zip(axes, models.items()):
        model.eval()
        # Первые два модуля — свёртка и ReLU. Для глубины берём выход всей CNN.
        features = model.features[:2] if first_layer else model.features
        maps = features(image.unsqueeze(0))[0]
        row[0].imshow(image[0], cmap="gray")
        row[0].set_ylabel(name)
        for axis, channel in zip(row[1:], maps[:4]):
            axis.imshow(channel, cmap="viridis")
        for axis in row:
            axis.set(xticks=[], yticks=[])
    axes[0, 0].set_title("Вход")
    for number, axis in enumerate(axes[0, 1:], start=1):
        axis.set_title(f"Канал {number}")
    save_plot(figure, filename)
