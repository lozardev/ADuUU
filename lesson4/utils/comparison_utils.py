"""Запуск группы моделей на одних данных и сохранение результатов."""

import csv
import logging
from pathlib import Path
from statistics import mean

import torch

from .training_utils import SEED, train


ROOT = Path(__file__).resolve().parents[1]


def save_rows(folder, filename, rows):
    """Сохранить таблицу в отдельную папку эксперимента."""
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare(models, data, group, epochs):
    """Сравнить модели с одинаковыми батчами, оптимизатором и числом эпох."""
    folder = ROOT / "results" / group
    histories, predictions, gradients = {}, {}, {}
    summaries = []
    for name, model in models.items():
        logging.info("%s | %s", group, name)
        torch.manual_seed(SEED)
        rows, grad, predicted, summary = train(model, data, epochs)
        histories[name] = rows
        gradients[name] = grad
        predictions[name] = predicted
        # Среднее изменение точности валидации в конце обучения.
        recent = [row["val_accuracy"] for row in rows[-4:]]
        changes = [abs(a - b) for a, b in zip(recent, recent[1:])]
        summaries.append({"model": name, **summary, "val_change": mean(changes) if changes else 0.0})

    save_rows(folder, "summary.csv", summaries)
    for filename, records in (("epochs.csv", histories), ("gradients.csv", gradients)):
        rows = []
        for name, measurements in records.items():
            for measurement in measurements:
                rows.append({"model": name, **measurement})
        save_rows(folder, filename, rows)
    return histories, predictions, gradients
