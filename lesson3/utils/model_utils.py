"""Сборка полносвязной сети из обычных слоёв PyTorch."""

from torch import nn


def make_model(input_size, hidden_sizes, dropout=0.0, batch_norm=False, momentum=0.1):
    """Соединить скрытые слои и добавить выход на 10 классов."""
    layers = [nn.Flatten()]
    for width in hidden_sizes:
        layers.append(nn.Linear(input_size, width))
        if batch_norm:
            layers.append(nn.BatchNorm1d(width, momentum=momentum))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        input_size = width
    layers.append(nn.Linear(input_size, 10))
    return nn.Sequential(*layers)


def parameter_count(model):
    """Посчитать число обучаемых чисел, включая веса и смещения."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def set_dropout(model, probability):
    """Задать одинаковую вероятность выключения для всех слоёв Dropout."""
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = probability
