"""Сравнение Dropout, BatchNorm, L2 и меняющегося Dropout на MNIST."""

import numpy as np
from torch import nn

if __package__:
    from .utils.experiment_utils import configure_run, load_data, run_experiment, save_rows
    from .utils.visualization_utils import plot_accuracy, plt, save_plot
else:
    from utils.experiment_utils import configure_run, load_data, run_experiment, save_rows
    from utils.visualization_utils import plot_accuracy, plt, save_plot


HIDDEN = [128, 128, 128]
EPOCHS = 16
FIXED = {
    "Без регуляризации": {},
    "Dropout 0.1": {"dropout": 0.1},
    "Dropout 0.3": {"dropout": 0.3},
    "Dropout 0.5": {"dropout": 0.5},
    "BatchNorm 0.1": {"batch_norm": True},
    "Dropout + BatchNorm": {"dropout": 0.3, "batch_norm": True},
    "L2": {"weight_decay": 0.001},
}
ADAPTIVE = {
    "Dropout 0.5 → 0.1": {"dropout": 0.5, "final_dropout": 0.1},
    "BatchNorm 0.01": {"batch_norm": True, "momentum": 0.01},
    "BatchNorm 0.5": {"batch_norm": True, "momentum": 0.5},
    "Меняющийся Dropout + BN": {"dropout": 0.5, "final_dropout": 0.1, "batch_norm": True},
}


def accuracy_variation(rows):
    """Оценить колебания validation accuracy за последние пять переходов между эпохами."""
    recent = [row["val_accuracy"] for row in rows[-6:]]
    changes = [abs(b - a) for a, b in zip(recent, recent[1:])]
    return sum(changes) / len(changes)


def collect_weights(model):
    """Взять веса каждого полносвязного слоя отдельно, включая выходной."""
    return [layer.weight.detach().numpy().ravel() for layer in model if isinstance(layer, nn.Linear)]


def plot_weight_histograms(weights):
    """Сравнить распределения весов при одинаковых границах столбцов."""
    figure, axes = plt.subplots(3, 4, figsize=(12, 7.8), sharex=True, sharey=True, layout="constrained")
    limit = max(abs(layer).max() for layers in weights.values() for layer in layers)
    bins = np.linspace(-limit, limit, 37)
    for axis, (name, layers) in zip(axes.flat, weights.items()):
        axis.hist(np.concatenate(layers), bins=bins, density=True)
        axis.set_title(name, fontsize=9)
    for axis in list(axes.flat)[len(weights):]:
        axis.set_visible(False)
    figure.supxlabel("Значение веса")
    figure.supylabel("Плотность")
    save_plot(figure, "regularization_weight_histograms.png")


def plot_layer_weights(weights):
    """Показать влияние выбранных способов на каждый из четырёх линейных слоёв."""
    names = ("Без регуляризации", "L2", "Dropout 0.5 → 0.1", "Меняющийся Dropout + BN")
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for name in names:
        values = [float(np.abs(layer).mean()) for layer in weights[name]]
        axis.plot(range(1, len(values) + 1), values, marker="o", label=name)
    axis.set(xticks=(1, 2, 3, 4), xlabel="Номер линейного слоя", ylabel="Средний модуль веса")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    save_plot(figure, "regularization_layer_weights.png")


def compare_regularization(data):
    """Сравнить заданные методы на одной архитектуре и записать результаты."""
    histories, weights = {}, {}
    summaries, layer_rows = [], []
    for name, options in {**FIXED, **ADAPTIVE}.items():
        model, rows, summary = run_experiment(name, data, HIDDEN, epochs=EPOCHS, **options)
        histories[name] = rows
        weights[name] = collect_weights(model)
        for number, layer in enumerate(weights[name], start=1):
            layer_rows.append({"run": name, "layer": number, "mean_abs": float(np.abs(layer).mean()),
                               "std": float(layer.std())})
        summaries.append({"dropout_start": rows[0]["dropout"],
                          "batch_norm_momentum": options.get("momentum", 0.1) if options.get("batch_norm") else "",
                          "weight_decay": options.get("weight_decay", 0.0),
                          "val_accuracy_change": accuracy_variation(rows), **summary})

    save_rows("regularization_experiments", "summary.csv", summaries)
    save_rows("regularization_experiments", "epochs.csv",
              [{"run": name, **row} for name, rows in histories.items() for row in rows])
    save_rows("regularization_experiments", "layer_weights.csv", layer_rows)
    plot_accuracy({name: histories[name] for name in FIXED}, "regularization_accuracy.png", "MNIST · регуляризация")
    adaptive_names = ("Без регуляризации", "BatchNorm 0.1", *ADAPTIVE)
    plot_accuracy({name: histories[name] for name in adaptive_names}, "regularization_adaptive.png",
                  "MNIST · меняющийся Dropout и настройки BatchNorm")
    plot_weight_histograms(weights)
    plot_layer_weights(weights)


def main():
    """Загрузить MNIST и запустить сравнение."""
    configure_run()
    compare_regularization(load_data("MNIST"))


if __name__ == "__main__":
    main()
