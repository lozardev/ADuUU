"""Задание 2. Сравнение ядер и глубины свёрточной сети на MNIST."""

import torch

if __package__:
    from .models.cnn_models import DeepCNN, ResidualCNN, SimpleCNN
    from .utils.comparison_utils import compare
    from .utils.training_utils import SEED, configure, load_data
    from .utils.visualization_utils import plot_curves, plot_features, plot_gradients
else:
    from models.cnn_models import DeepCNN, ResidualCNN, SimpleCNN
    from utils.comparison_utils import compare
    from utils.training_utils import SEED, configure, load_data
    from utils.visualization_utils import plot_curves, plot_features, plot_gradients


def kernel_models():
    """Числа каналов подобраны так, чтобы у всех сетей было 14 975 параметров."""
    return {
        "3x3": SimpleCNN(kernels=(3, 3), widths=(17, 23)),
        "5x5": SimpleCNN(kernels=(5, 5), widths=(19, 15)),
        "7x7": SimpleCNN(kernels=(7, 7), widths=(5, 20)),
        "1x1 + 3x3": SimpleCNN(kernels=(1, 3), widths=(7, 27)),
    }


def compare_kernels(data):
    """Сравнить четыре пары ядер при одинаковом размере входа и выхода."""
    torch.manual_seed(SEED)
    models = kernel_models()
    history, _, _ = compare(models, data, "architecture_analysis/kernels", epochs=6)
    plot_curves(history, "kernels_accuracy.png", "MNIST · размер ядра")
    plot_features(models, data[2][0][0], "kernels_first_layer.png", first_layer=True)


def compare_depth(data):
    """Сравнить 2, 4 и 6 свёрток и прямую связь при тех же шести свёртках."""
    models = {}
    for pairs in (0, 1, 2):
        torch.manual_seed(SEED)
        models[f"Свёрток: {2 + 2 * pairs}"] = DeepCNN(pairs)
    # С одинаковым seed все веса двух шестислойных сетей изначально совпадают.
    torch.manual_seed(SEED)
    models["6 + Residual"] = ResidualCNN()
    history, _, gradients = compare(models, data, "architecture_analysis/depth", epochs=6)
    plot_curves(history, "depth_accuracy.png", "MNIST · глубина CNN")
    plot_gradients(gradients, "depth_gradients.png")
    plot_features(models, data[2][0][0], "depth_feature_maps.png", first_layer=False)


if __name__ == "__main__":
    configure()
    mnist = load_data("MNIST")
    compare_kernels(mnist)
    compare_depth(mnist)
