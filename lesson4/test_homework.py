"""Проверка моделей и собственных слоёв на маленьких тензорах без скачивания данных."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .homework_cnn_architecture_analysis import kernel_models
    from .models.cnn_models import BasicBlock, BottleneckBlock, DeepCNN, ResidualCNN, WideBlock
    from .models.custom_layers import CenteredConv, ChannelAttention, MixedPool, Swish
    from .models.fc_models import FullyConnected
else:
    from homework_cnn_architecture_analysis import kernel_models
    from models.cnn_models import BasicBlock, BottleneckBlock, DeepCNN, ResidualCNN, WideBlock
    from models.custom_layers import CenteredConv, ChannelAttention, MixedPool, Swish
    from models.fc_models import FullyConnected


class LayerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(2, 3, 5, 5, dtype=torch.double, requires_grad=True)

    def check_layer(self, actual, expected, *inputs):
        """Сравнить значения и градиенты с обычными операциями PyTorch."""
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        result = torch.autograd.grad(actual, inputs, grad)
        reference = torch.autograd.grad(expected, inputs, grad)
        for value, correct in zip(result, reference):
            torch.testing.assert_close(value, correct)

    def test_centered_convolution(self):
        conv = CenteredConv(3, 4).double()
        weights = conv.weight
        centered = weights - weights.mean(dim=(1, 2, 3), keepdim=True)
        reference = F.conv2d(self.x, centered, padding=1)
        self.check_layer(conv(self.x), reference, self.x, weights)

    def test_attention(self):
        reference = self.x * F.adaptive_avg_pool2d(self.x, 1).sigmoid()
        self.check_layer(ChannelAttention()(self.x), reference, self.x)

    def test_swish(self):
        self.check_layer(Swish()(self.x), F.silu(self.x), self.x)

    def test_pooling(self):
        reference = (F.avg_pool2d(self.x, 2) + F.max_pool2d(self.x, 2)) / 2
        self.check_layer(MixedPool()(self.x), reference, self.x)


class ModelTests(unittest.TestCase):
    def test_equal_parameter_budget(self):
        for model in kernel_models().values():
            self.assertEqual(sum(p.numel() for p in model.parameters()), 14975)
            self.assertEqual(model(torch.rand(2, 1, 28, 28)).shape, (2, 10))

    def test_depth_and_skip(self):
        for pairs in (0, 1, 2):
            model = DeepCNN(pairs)
            count = sum(isinstance(layer, nn.Conv2d) for layer in model.modules())
            self.assertEqual(count, 2 + 2 * pairs)
        torch.manual_seed(42)
        plain = DeepCNN(2)
        torch.manual_seed(42)
        residual = ResidualCNN()
        for a, b in zip(plain.parameters(), residual.parameters()):
            torch.testing.assert_close(a, b)

    def test_classifier_shapes(self):
        images = torch.randn(3, 3, 32, 32)
        fc = FullyConnected(3072, [256, 128, 128, 64])
        self.assertEqual(fc(images).shape, (3, 10))
        for block in (BasicBlock, BottleneckBlock, WideBlock):
            model = ResidualCNN(input_channels=3, block=block)
            logits = model(images)
            self.assertEqual(logits.shape, (3, 10))
            logits.sum().backward()
            for parameter in model.parameters():
                self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == "__main__":
    unittest.main()
