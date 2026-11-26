from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as error:
    raise unittest.SkipTest("PyTorch is not installed") from error


ROOT = Path(__file__).resolve().parents[1]
COPIES = [
    ROOT / backbone / "utils" / "mss_loss.py"
    for backbone in ("DLinear", "PatchTST", "CycleNet", "iTransformer", "SimpleTM")
]


def load_loss_module():
    spec = importlib.util.spec_from_file_location("release_mss_loss", COPIES[0])
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TinyForecaster(torch.nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.projection = torch.nn.Linear(channels, channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.projection(values)


class DLinearForecaster(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.Linear_Seasonal = torch.nn.Linear(8, 4)
        self.Linear_Trend = torch.nn.Linear(8, 4)


class CycleNetForecaster(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cycleQueue = torch.nn.Parameter(torch.zeros(8, 3))
        self.model = torch.nn.Sequential(
            torch.nn.Linear(8, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 4),
        )


class MSSLossTest(unittest.TestCase):
    def test_all_backbones_ship_the_same_loss(self):
        reference = COPIES[0].read_bytes()
        self.assertTrue(all(path.read_bytes() == reference for path in COPIES[1:]))

    def test_mse_dispatch_matches_pytorch(self):
        module = load_loss_module()
        model = TinyForecaster(3)
        inputs = torch.randn(2, 16, 3)
        targets = torch.randn(2, 16, 3)
        predictions = model(inputs)
        actual = module.training_loss("MSE", predictions, targets, model)
        self.assertTrue(torch.equal(actual, F.mse_loss(predictions, targets)))

    def test_mssloss_is_finite_and_differentiable(self):
        torch.manual_seed(7)
        module = load_loss_module()
        model = TinyForecaster(3)
        inputs = torch.randn(2, 16, 3)
        targets = torch.randn(2, 16, 3)
        loss = module.training_loss("MSSLoss", model(inputs), targets, model)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_dlinear_uses_both_forecasting_projections(self):
        module = load_loss_module()
        model = DLinearForecaster()
        expected = [
            *model.Linear_Seasonal.parameters(),
            *model.Linear_Trend.parameters(),
        ]
        actual = module._output_parameters(model)
        self.assertEqual([id(parameter) for parameter in actual], [id(parameter) for parameter in expected])

    def test_cyclenet_uses_the_full_forecasting_module(self):
        module = load_loss_module()
        model = CycleNetForecaster()
        expected = list(model.model.parameters())
        actual = module._output_parameters(model)
        self.assertEqual([id(parameter) for parameter in actual], [id(parameter) for parameter in expected])


if __name__ == "__main__":
    unittest.main()
