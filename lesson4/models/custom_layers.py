"""Четыре учебных слоя с явно заданными прямым и обратным проходами."""

import torch
from torch import nn
from torch.nn import functional as F


class CenteredConvFunction(torch.autograd.Function):
    """Свёртка 3x3 с вычитанием среднего из каждого фильтра."""

    @staticmethod
    def forward(ctx, x, weight):
        centered = weight - weight.mean(dim=(1, 2, 3), keepdim=True)
        ctx.save_for_backward(x, centered)
        return F.conv2d(x, centered, padding=1)

    @staticmethod
    def backward(ctx, grad):
        x, centered = ctx.saved_tensors
        dx = torch.nn.grad.conv2d_input(x.shape, centered, grad, padding=1)
        dw = torch.nn.grad.conv2d_weight(x, centered.shape, grad, padding=1)
        # Учитываем, что среднее фильтра зависит от каждого его веса.
        dw = dw - dw.mean(dim=(1, 2, 3), keepdim=True)
        return dx, dw


class CenteredConv(nn.Conv2d):
    """Обучаемые фильтры с нулевой суммой коэффициентов."""

    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, 3, padding=1, bias=False)

    def forward(self, x):
        return CenteredConvFunction.apply(x, self.weight)


class AttentionFunction(torch.autograd.Function):
    """Внимание по каналам. Средняя активация определяет вес канала."""

    @staticmethod
    def forward(ctx, x):
        gate = x.mean(dim=(2, 3), keepdim=True).sigmoid()
        ctx.save_for_backward(x, gate)
        return x * gate

    @staticmethod
    def backward(ctx, grad):
        x, gate = ctx.saved_tensors
        # Вход влияет и на саму активацию, и на вес всего канала.
        through_gate = (grad * x).mean(dim=(2, 3), keepdim=True)
        return grad * gate + through_gate * gate * (1 - gate)


class ChannelAttention(nn.Module):
    """Умножить каждый канал на его коэффициент от 0 до 1."""

    def forward(self, x):
        return AttentionFunction.apply(x)


class SwishFunction(torch.autograd.Function):
    """Активация x * sigmoid(x) и её производная по правилу произведения."""

    @staticmethod
    def forward(ctx, x):
        sigmoid = x.sigmoid()
        ctx.save_for_backward(x, sigmoid)
        return x * sigmoid

    @staticmethod
    def backward(ctx, grad):
        x, sigmoid = ctx.saved_tensors
        return grad * (sigmoid + x * sigmoid * (1 - sigmoid))


class Swish(nn.Module):
    """Реализация аналога nn.SiLU."""

    def forward(self, x):
        return SwishFunction.apply(x)


class MixedPoolFunction(torch.autograd.Function):
    """Среднее между максимумом и средним значением в окне 2x2."""

    @staticmethod
    def forward(ctx, x):
        maximum, indices = F.max_pool2d(x, 2, return_indices=True)
        ctx.save_for_backward(indices)
        ctx.input_shape = x.shape
        return (maximum + F.avg_pool2d(x, 2)) / 2

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        # Половина градиента идёт в максимум, вторая делится между четырьмя пикселями.
        dx = F.max_unpool2d(grad / 2, indices, 2, output_size=ctx.input_shape)
        average_grad = (grad / 8).repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        height, width = average_grad.shape[-2:]
        dx[:, :, :height, :width] += average_grad
        return dx


class MixedPool(nn.Module):
    """Уменьшить карту признаков с помощью двух видов pooling."""

    def forward(self, x):
        return MixedPoolFunction.apply(x)
