"""Графики из таблиц экспериментов."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .experiment_utils import LESSON_DIR


def save_plot(figure, filename):
    """Сохранить PNG без открытия окна."""
    folder = LESSON_DIR / "plots"
    folder.mkdir(exist_ok=True)
    figure.savefig(folder / filename, dpi=130, bbox_inches="tight")
    plt.close(figure)


def plot_accuracy(histories, filename, title):
    """Построить рядом кривые точности на обучении и тесте."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    for axis, key, label in zip(axes, ("train_accuracy", "test_accuracy"), ("Train", "Test")):
        for name, rows in histories.items():
            axis.plot([row["epoch"] for row in rows], [100 * row[key] for row in rows], label=name)
        axis.set(title=label, xlabel="Эпоха", ylabel="Точность, %")
        axis.grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.suptitle(title)
    save_plot(figure, filename)
