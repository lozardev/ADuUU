"""Полносвязные классификаторы для MNIST и CIFAR-10."""

from torch import nn


class FullyConnected(nn.Module):
    """Развернуть картинку в вектор и получить 10 оценок классов."""

    def __init__(self, input_size, hidden_sizes):
        super().__init__()
        layers = [nn.Flatten()]
        for size in hidden_sizes:
            layers.extend([nn.Linear(input_size, size), nn.ReLU()])
            input_size = size
        layers.append(nn.Linear(input_size, 10))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
