"""Задание 3. Сравнение своих слоёв и вариантов Residual-блока на MNIST."""

from copy import deepcopy

import torch
from torch import nn
from torchvision.ops import SqueezeExcitation

if __package__:
    from .models.cnn_models import BasicBlock, BottleneckBlock, ResidualCNN, SimpleCNN, WideBlock
    from .models.custom_layers import CenteredConv, ChannelAttention, MixedPool, Swish
    from .utils.comparison_utils import compare
    from .utils.training_utils import SEED, configure, load_data
    from .utils.visualization_utils import plot_curves
else:
    from models.cnn_models import BasicBlock, BottleneckBlock, ResidualCNN, SimpleCNN, WideBlock
    from models.custom_layers import CenteredConv, ChannelAttention, MixedPool, Swish
    from utils.comparison_utils import compare
    from utils.training_utils import SEED, configure, load_data
    from utils.visualization_utils import plot_curves


def compare_layers(data):
    """В каждой копии базовой CNN меняем одну операцию после инициализации."""
    torch.manual_seed(SEED)
    baseline = SimpleCNN()
    models = {"Стандартная CNN": baseline}
    conv = CenteredConv(1, 12)
    conv.load_state_dict(baseline.features[0].state_dict())
    # Места 0, 1, 2 в SimpleCNN занимают свёртка, активация и pooling.
    for name, position, layer in (
        ("Свёртка", 0, conv),
        ("Swish", 1, Swish()),
        ("SiLU", 1, nn.SiLU()),
        ("MixedPool", 2, MixedPool()),
        ("AvgPool", 2, nn.AvgPool2d(2)),
    ):
        model = deepcopy(baseline)
        model.features[position] = layer
        models[name] = model

    for name, attention in (("Attention", ChannelAttention()), ("SE", SqueezeExcitation(16, 4))):
        model = deepcopy(baseline)
        model.features.append(attention)
        models[name] = model

    history, _, _ = compare(models, data, "custom_layers", epochs=5)
    plot_curves(history, "custom_layers.png", "MNIST · стандартные и собственные слои")


def compare_blocks(data):
    """Во всех моделях используются два блока одного вида и одинаковый вход."""
    models = {}
    for block in (BasicBlock, BottleneckBlock, WideBlock):
        torch.manual_seed(SEED)
        models[block.__name__] = ResidualCNN(block=block)
    history, _, _ = compare(models, data, "residual_blocks", epochs=8)
    plot_curves(history, "residual_blocks.png", "MNIST · варианты Residual-блоков")


if __name__ == "__main__":
    configure()
    mnist = load_data("MNIST")
    compare_layers(mnist)
    compare_blocks(mnist)
