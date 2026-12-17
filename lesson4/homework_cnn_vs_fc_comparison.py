"""Задание 1. Полносвязная сеть и CNN на MNIST и CIFAR-10."""

import torch

if __package__:
    from .models.cnn_models import ResidualCNN, SimpleCNN
    from .models.fc_models import FullyConnected
    from .utils.comparison_utils import compare
    from .utils.training_utils import SEED, configure, load_data
    from .utils.visualization_utils import plot_confusion, plot_curves, plot_gradients
else:
    from models.cnn_models import ResidualCNN, SimpleCNN
    from models.fc_models import FullyConnected
    from utils.comparison_utils import compare
    from utils.training_utils import SEED, configure, load_data
    from utils.visualization_utils import plot_confusion, plot_curves, plot_gradients


def compare_mnist():
    """Сравнить три модели на одинаковых изображениях цифр."""
    data = load_data("MNIST")
    torch.manual_seed(SEED)
    models = {
        "FC": FullyConnected(28 * 28, [128, 64]),
        "CNN": SimpleCNN(),
        "Residual CNN": ResidualCNN(),
    }
    history, _, _ = compare(models, data, "mnist_comparison", epochs=8)
    plot_curves(history, "mnist_accuracy.png", "MNIST · полносвязная и свёрточные сети")


def compare_cifar():
    """Сравнить глубокую FC и две одинаковые CNN с Dropout и без него."""
    data = load_data("CIFAR-10")
    torch.manual_seed(SEED)
    fc = FullyConnected(3 * 32 * 32, [256, 128, 128, 64])
    torch.manual_seed(SEED)
    cnn = ResidualCNN(input_channels=3)
    torch.manual_seed(SEED)
    regularized = ResidualCNN(input_channels=3, dropout=0.3)
    models = {"FC": fc, "Residual CNN": cnn, "Residual + Dropout": regularized}
    history, predictions, gradients = compare(models, data, "cifar_comparison", epochs=8)
    plot_curves(history, "cifar_accuracy.png", "CIFAR-10 · влияние Dropout")
    plot_confusion(data[2].tensors[1], predictions)
    plot_gradients(gradients, "cifar_gradients.png")


if __name__ == "__main__":
    configure()
    compare_mnist()
    compare_cifar()
