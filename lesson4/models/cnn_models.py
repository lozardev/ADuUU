"""Простые CNN и три вида блоков с прямой связью."""

from torch import nn


class BasicBlock(nn.Module):
    """Две свёртки 3x3. При включённой связи добавляем вход перед ReLU."""

    def __init__(self, channels, residual=True):
        super().__init__()
        self.residual = residual
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        result = self.layers(x)
        if self.residual:
            result = result + x
        return result.relu()


class BottleneckBlock(nn.Module):
    """Сначала уменьшаем число каналов вдвое, затем восстанавливаем его."""

    def __init__(self, channels):
        super().__init__()
        middle = channels // 2
        self.layers = nn.Sequential(
            nn.Conv2d(channels, middle, 1),
            nn.ReLU(),
            nn.Conv2d(middle, middle, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(middle, channels, 1),
        )

    def forward(self, x):
        return (x + self.layers(x)).relu()


class WideBlock(nn.Module):
    """Внутри блока вдвое больше каналов, чем на входе и выходе."""

    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(2 * channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return (x + self.layers(x)).relu()


class SimpleCNN(nn.Module):
    """Две свёртки, после каждой уменьшаем ширину и высоту вдвое."""

    def __init__(self, input_channels=1, kernels=(3, 3), widths=(12, 16)):
        super().__init__()
        first, second = widths
        k1, k2 = kernels
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, first, k1, padding=k1 // 2, bias=False),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(first, second, k2, padding=k2 // 2),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # После двух пуллингов у MNIST остаётся 7x7, у CIFAR-10 — 8x8.
        side = 8 if input_channels == 3 else 7
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(second * side * side, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


class DeepCNN(SimpleCNN):
    """Две начальные свёртки и дополнительные пары без прямой связи."""

    def __init__(self, pairs):
        super().__init__()
        for _ in range(pairs):
            self.features.append(BasicBlock(16, residual=False))


class ResidualCNN(SimpleCNN):
    """Та же основа с прямыми связями. Вариант с Dropout для CIFAR-10."""

    def __init__(self, input_channels=1, block=BasicBlock, dropout=0.0):
        super().__init__(input_channels)
        self.features.append(block(16))
        self.features.append(block(16))
        if dropout > 0:
            self.classifier.insert(0, nn.Dropout(dropout))
