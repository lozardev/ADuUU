"""Общий цикл обучения для всех сравнений на CPU."""

import logging
from pathlib import Path
from statistics import median
from tempfile import gettempdir
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10, MNIST


SEED = 42
BATCH_SIZE = 128
DATA_DIR = Path(gettempdir()) / "aduuu-lesson3-data"


def configure():
    """Включить журнал и ограничить параллелизм на CPU."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(min(4, torch.get_num_threads()))


def load_data(name):
    """Взять одинаковые для всех моделей изображения из кэша урока 3."""
    dataset = {"MNIST": MNIST, "CIFAR-10": CIFAR10}[name]
    train = dataset(DATA_DIR, train=True, download=True)
    test = dataset(DATA_DIR, train=False, download=True)

    def subset(source, start, end):
        images = torch.as_tensor(source.data[start:end])
        if name == "MNIST":
            images = images.unsqueeze(1)
        else:
            images = images.permute(0, 3, 1, 2)
        # Общий диапазон яркости [-1, 1] и порядок осей (N, C, H, W).
        images = images.float() / 127.5 - 1
        labels = torch.as_tensor(source.targets[start:end], dtype=torch.long)
        return TensorDataset(images, labels)

    return subset(train, 0, 2048), subset(train, 2048, 2560), subset(test, 0, 1024)


@torch.no_grad()
def evaluate(model, dataset):
    """Получить ошибку, точность и предсказания без обновления весов."""
    model.eval()
    images, labels = dataset.tensors
    logits = torch.cat([model(batch) for batch in images.split(BATCH_SIZE)])
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item()
    loss = nn.functional.cross_entropy(logits, labels).item()
    return loss, accuracy, predictions


@torch.no_grad()
def inference_ms(model, dataset):
    """Медиана трёх замеров прямого прохода по тесту в мс на картинку."""
    model.eval()
    batches = dataset.tensors[0].split(BATCH_SIZE)
    model(batches[0])
    times = []
    for _ in range(3):
        start = perf_counter()
        for images in batches:
            model(images)
        times.append((perf_counter() - start) * 1000 / len(dataset))
    return median(times)


def train(model, data, epochs):
    """Обучить сеть и записать метрики и средние модули градиентов весов."""
    train_set, validation, test = data
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    history, gradients = [], []
    training_seconds = 0

    for epoch in range(1, epochs + 1):
        model.train()
        totals = {}
        start = perf_counter()
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            # Для сравнения слоёв берём среднее по весам, исключая смещения.
            for name, weight in model.named_parameters():
                if weight.ndim >= 2:
                    value = weight.grad.abs().mean().item()
                    totals[name] = totals.get(name, 0.0) + value
            optimizer.step()
        training_seconds += perf_counter() - start

        for name, total in totals.items():
            gradients.append({"epoch": epoch, "layer": name, "mean_abs_grad": total / len(loader)})
        train_loss, train_acc, _ = evaluate(model, train_set)
        val_loss, val_acc, _ = evaluate(model, validation)
        test_loss, test_acc, predictions = evaluate(model, test)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
            "val_loss": val_loss, "val_accuracy": val_acc,
            "test_loss": test_loss, "test_accuracy": test_acc,
        })
        logging.info("Эпоха %d/%d | train %.1f%% | val %.1f%% | test %.1f%%",
                     epoch, epochs, train_acc * 100, val_acc * 100, test_acc * 100)

    summary = {
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_seconds": round(training_seconds, 3),
        "inference_ms_per_image": round(inference_ms(model, test), 5),
        **history[-1],
    }
    return history, gradients, predictions, summary
