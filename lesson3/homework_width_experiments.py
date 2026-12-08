"""Сравнение ширины и перебор формы трёх скрытых слоёв на MNIST."""

import logging

if __package__:
    from .utils.experiment_utils import configure_run, load_data, run_experiment, save_rows
    from .utils.visualization_utils import plt, save_plot
else:
    from utils.experiment_utils import configure_run, load_data, run_experiment, save_rows
    from utils.visualization_utils import plt, save_plot


WIDTHS = {"Узкая": [64, 32, 16], "Средняя": [256, 128, 64],
          "Широкая": [1024, 512, 256], "Очень широкая": [2048, 1024, 512]}
SCALES = (64, 128)
EPOCHS = 8


def compare_widths(data):
    """Сравнить четыре заданных набора ширин."""
    summaries, history = [], []
    for name, hidden in WIDTHS.items():
        _, rows, summary = run_experiment(name, data, hidden, epochs=EPOCHS)
        summaries.append({"hidden": str(hidden), **summary})
        history.extend({"run": name, **row} for row in rows)

    save_rows("width_experiments", "width_summary.csv", summaries)
    save_rows("width_experiments", "width_epochs.csv", history)
    figure, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    names = list(WIDTHS)
    for axis, key, ylabel, multiplier in (
        (axes[0], "test_accuracy", "Точность Test, %", 100),
        (axes[1], "train_seconds", "Обучение, с", 1),
        (axes[2], "parameters", "Параметры, млн", 1e-6),
    ):
        axis.bar(names, [row[key] * multiplier for row in summaries])
        axis.tick_params(axis="x", labelrotation=25)
        axis.set_ylabel(ylabel)
    save_plot(figure, "width_comparison.png")


def search_widths(data):
    """Перебрать два масштаба для сужения, расширения и постоянной ширины."""
    summaries, grid = [], []
    schemes = ("Сужение", "Постоянная", "Расширение")
    for base in SCALES:
        scores = []
        for scheme, hidden in zip(schemes, ([base, base // 2, base // 4], [base // 2] * 3,
                                            [base // 4, base // 2, base])):
            _, _, summary = run_experiment(f"{scheme} {base}", data, hidden, epochs=EPOCHS)
            summaries.append({"scheme": scheme, "scale": base, "hidden": str(hidden), **summary})
            scores.append(100 * summary["val_accuracy"])
        grid.append(scores)

    best = max(summaries, key=lambda row: row["val_accuracy"])
    logging.info("Лучшая сетка по validation: %s | test %.1f%%", best["hidden"], best["test_accuracy"] * 100)
    save_rows("width_experiments", "grid_search.csv", summaries)
    figure, axis = plt.subplots(figsize=(6.2, 3.4), layout="constrained")
    image = axis.imshow(grid, cmap="Blues", aspect="auto")
    for i, scores in enumerate(grid):
        for j, score in enumerate(scores):
            axis.text(j, i, f"{score:.1f}", ha="center", va="center", color="black",
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75})
    axis.set(xticks=range(len(schemes)), xticklabels=schemes,
             yticks=range(len(SCALES)), yticklabels=SCALES, ylabel="Масштаб")
    figure.colorbar(image, ax=axis, label="Точность Validation, %")
    save_plot(figure, "width_heatmap.png")


def main():
    """Обучить четыре заданные сети и шесть конфигураций перебора."""
    configure_run()
    data = load_data("MNIST")
    compare_widths(data)
    search_widths(data)


if __name__ == "__main__":
    main()
