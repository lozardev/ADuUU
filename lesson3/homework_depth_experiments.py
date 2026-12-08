"""Сравнение глубины на MNIST и CIFAR-10."""

import argparse
import logging

if __package__:
    from .utils.experiment_utils import configure_run, load_data, run_experiment, save_rows
    from .utils.visualization_utils import plot_accuracy
else:
    from utils.experiment_utils import configure_run, load_data, run_experiment, save_rows
    from utils.visualization_utils import plot_accuracy


DEPTHS = (1, 2, 3, 5, 7)
HIDDEN_WIDTH = 128
EPOCHS = 16


def overfitting_start(rows):
    """Найти начало двух подряд ростов val loss при падении train loss."""
    consecutive = 0
    for previous, current in zip(rows, rows[1:]):
        if current["val_loss"] > previous["val_loss"] and current["train_loss"] < previous["train_loss"]:
            consecutive += 1
            if consecutive == 2:
                return current["epoch"] - 1
        else:
            consecutive = 0
    return None


def compare_depth(name):
    """Сравнить пять глубин и проверить Dropout и BatchNorm на выбранной сети."""
    data = load_data(name)
    histories, summaries = {}, []
    for depth in DEPTHS:
        label = f"Слоёв: {depth}"
        hidden = [HIDDEN_WIDTH] * (depth - 1)
        _, rows, summary = run_experiment(label, data, hidden, epochs=EPOCHS)
        histories[label] = rows
        summaries.append({"depth": depth, "method": "baseline", "overfit_epoch": overfitting_start(rows), **summary})

    best = max(summaries, key=lambda row: row["val_accuracy"])
    logging.info("%s | лучшая глубина по validation: %d", name, best["depth"])
    candidates = [row for row in summaries if row["depth"] > 1]
    # Если победил линейный классификатор, для регуляризации берём лучшую сеть со скрытым слоем.
    best_hidden = max(candidates, key=lambda row: row["val_accuracy"])
    regularized = {"Без регуляризации": histories[best_hidden["run"]]}
    depth = best_hidden["depth"]
    for method, options in (("Dropout", {"dropout": 0.3}), ("BatchNorm", {"batch_norm": True})):
        _, rows, summary = run_experiment(method, data, [HIDDEN_WIDTH] * (depth - 1), epochs=EPOCHS, **options)
        regularized[method] = rows
        summaries.append({"depth": depth, "method": method, "overfit_epoch": overfitting_start(rows), **summary})

    tag = name.lower().replace("-", "")
    all_runs = {**histories, "Dropout": regularized["Dropout"], "BatchNorm": regularized["BatchNorm"]}
    history = [{"run": label, **row} for label, rows in all_runs.items() for row in rows]
    save_rows("depth_experiments", f"{tag}_summary.csv", summaries)
    save_rows("depth_experiments", f"{tag}_epochs.csv", history)
    plot_accuracy(histories, f"depth_{tag}.png", f"{name} · сравнение глубины")
    plot_accuracy(regularized, f"depth_{tag}_regularization.png", f"{name} · регуляризация сети из {depth} слоёв")


def main():
    """По умолчанию проверить оба набора, при необходимости выбрать один."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("MNIST", "CIFAR-10"))
    dataset = parser.parse_args().dataset
    configure_run()
    for name in (dataset,) if dataset else ("MNIST", "CIFAR-10"):
        compare_depth(name)


if __name__ == "__main__":
    main()
