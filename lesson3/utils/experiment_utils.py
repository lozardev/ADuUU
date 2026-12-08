"""Данные, обучение и таблицы для трёх экспериментов урока."""

import csv
import logging
from pathlib import Path
from tempfile import gettempdir
from time import perf_counter

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from .model_utils import make_model, parameter_count, set_dropout


LESSON_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(gettempdir()) / "aduuu-lesson3-data"
SEED = 42
BATCH_SIZE = 128
TRAIN_SIZE, VALIDATION_SIZE, TEST_SIZE = 3072, 768, 1024


def configure_run():
    """Включить логирование и ограничить число потоков для запуска на CPU."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(min(4, torch.get_num_threads()))


def to_tensors(dataset, indices):
    """Один раз преобразовать выбранные картинки в тензоры для всех запусков."""
    images, labels = zip(*(dataset[int(index)] for index in indices))
    return TensorDataset(torch.stack(images), torch.tensor(labels))


def load_data(name, root=DATA_DIR):
    """Взять фиксированные подвыборки, сохранив доли классов."""
    dataset_class, channels = {"MNIST": (datasets.MNIST, 1), "CIFAR-10": (datasets.CIFAR10, 3)}[name]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * channels, (0.5,) * channels)])
    source = dataset_class(root, train=True, transform=transform, download=True)
    test_source = dataset_class(root, train=False, transform=transform)
    labels = np.asarray(source.targets)
    train, remaining = train_test_split(
        np.arange(len(source)), train_size=TRAIN_SIZE, random_state=SEED, stratify=labels,
    )
    validation, _ = train_test_split(
        remaining, train_size=VALIDATION_SIZE, random_state=SEED, stratify=labels[remaining],
    )
    test, _ = train_test_split(
        np.arange(len(test_source)), train_size=TEST_SIZE, random_state=SEED, stratify=test_source.targets,
    )
    return to_tensors(source, train), to_tensors(source, validation), to_tensors(test_source, test)


@torch.no_grad()
def evaluate(model, loader, criterion):
    """Посчитать среднюю ошибку и долю правильных ответов без обучения."""
    model.eval()
    loss_sum, correct = 0.0, 0
    for images, labels in loader:
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return loss_sum / len(loader.dataset), correct / len(loader.dataset)


def train_epoch(model, loader, criterion, optimizer):
    """Выполнить один проход по обучающим батчам."""
    model.train()
    for images, labels in loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()


def run_experiment(name, data, hidden_sizes, *, epochs, dropout=0.0, batch_norm=False,
                   momentum=0.1, weight_decay=0.0, final_dropout=None):
    """Обучить одну сеть и записать метрики каждой эпохи."""
    torch.manual_seed(SEED)
    train, validation, test = data
    model = make_model(train[0][0].numel(), hidden_sizes, dropout, batch_norm, momentum)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED))
    train_eval, val_eval, test_eval = [DataLoader(part, batch_size=BATCH_SIZE) for part in data]

    rows, train_time = [], 0.0
    for epoch in range(1, epochs + 1):
        current_dropout = dropout
        if final_dropout is not None:
            progress = (epoch - 1) / max(epochs - 1, 1)
            current_dropout = dropout + (final_dropout - dropout) * progress
            set_dropout(model, current_dropout)

        start = perf_counter()
        train_epoch(model, train_loader, criterion, optimizer)
        train_time += perf_counter() - start

        train_loss, train_accuracy = evaluate(model, train_eval, criterion)
        val_loss, val_accuracy = evaluate(model, val_eval, criterion)
        test_loss, test_accuracy = evaluate(model, test_eval, criterion)
        rows.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                     "val_loss": val_loss, "val_accuracy": val_accuracy, "test_loss": test_loss,
                     "test_accuracy": test_accuracy, "dropout": current_dropout})
        if epoch == 1 or epoch == epochs:
            logging.info("%s | эпоха %d/%d | train %.1f%% | val %.1f%% | test %.1f%%",
                         name, epoch, epochs, train_accuracy * 100, val_accuracy * 100, test_accuracy * 100)

    summary = {"run": name, "parameters": parameter_count(model), "train_seconds": round(train_time, 3),
               **rows[-1]}
    logging.info("%s | %.2f с обучения | %d параметров", name, train_time, summary["parameters"])
    return model, rows, summary


def save_rows(group, filename, rows):
    """Записать результаты эксперимента в обычный CSV."""
    folder = LESSON_DIR / "results" / group
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
