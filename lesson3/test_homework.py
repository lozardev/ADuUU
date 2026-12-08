"""Небольшие проверки сети и цикла обучения без загрузки изображений."""

import unittest

import torch
from torch import nn
from torch.utils.data import TensorDataset

if __package__:
    from .homework_depth_experiments import overfitting_start
    from .utils.experiment_utils import run_experiment
    from .utils.model_utils import make_model, parameter_count
else:
    from homework_depth_experiments import overfitting_start
    from utils.experiment_utils import run_experiment
    from utils.model_utils import make_model, parameter_count


class HomeworkTests(unittest.TestCase):
    def test_linear_model(self):
        model = make_model(4, [])
        self.assertEqual(model(torch.ones(3, 1, 2, 2)).shape, (3, 10))
        self.assertEqual(parameter_count(model), 4 * 10 + 10)

    def test_hidden_layers_and_batch_norm(self):
        model = make_model(4, [8, 5], dropout=0.3, batch_norm=True, momentum=0.01)
        self.assertEqual(sum(isinstance(layer, nn.Linear) for layer in model), 3)
        self.assertEqual([layer.p for layer in model if isinstance(layer, nn.Dropout)], [0.3, 0.3])
        self.assertEqual([layer.momentum for layer in model if isinstance(layer, nn.BatchNorm1d)], [0.01, 0.01])

    def test_run_with_changing_dropout(self):
        generator = torch.Generator().manual_seed(1)
        images = torch.randn(30, 1, 2, 2, generator=generator)
        labels = torch.arange(30) % 10
        data = [TensorDataset(images[i:i + 10], labels[i:i + 10]) for i in (0, 10, 20)]
        model, history, summary = run_experiment("Проверка", data, [8], epochs=2, dropout=0.5, final_dropout=0.1)
        self.assertAlmostEqual(history[0]["dropout"], 0.5)
        self.assertAlmostEqual(history[-1]["dropout"], 0.1)
        self.assertAlmostEqual(next(layer.p for layer in model if isinstance(layer, nn.Dropout)), 0.1)
        self.assertTrue(0 <= summary["test_accuracy"] <= 1)

    def test_find_overfitting_epoch(self):
        rows = [{"epoch": epoch, "train_loss": train, "val_loss": val}
                for epoch, train, val in [(1, 1.0, 1.2), (2, 0.8, 1.1), (3, 0.7, 1.2), (4, 0.6, 1.3)]]
        self.assertEqual(overfitting_start(rows), 3)
        self.assertIsNone(overfitting_start(rows[:3]))


if __name__ == "__main__":
    unittest.main()
