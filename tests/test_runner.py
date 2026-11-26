from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    spec = importlib.util.spec_from_file_location("release_runner", ROOT / "run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load_runner()

    def test_main_matrix_has_a_configuration(self):
        for backbone in self.runner.BACKBONES:
            for dataset in self.runner.DATASET_NAMES:
                for horizon in self.runner.HORIZONS:
                    with self.subTest(backbone=backbone, dataset=dataset, horizon=horizon):
                        workdir, entrypoint, options = self.runner.model_options(
                            backbone, dataset, horizon
                        )
                        self.assertTrue(workdir.is_dir())
                        self.assertTrue((workdir / entrypoint).is_file())
                        self.assertEqual(options["pred_len"], horizon)

    def test_paired_commands_change_only_loss_and_artifact_paths(self):
        args = dict(
            backbone="DLinear",
            dataset="ETTh1",
            horizon=96,
            seed=2023,
            data_root=ROOT / "dataset",
            output_root=ROOT / "outputs",
            must_find_data=False,
        )
        _, mse, _ = self.runner.command_for(loss="MSE", **args)
        _, mss, _ = self.runner.command_for(loss="MSSLoss", **args)

        def normalize(command):
            values = list(command)
            for flag in ("--loss", "--model_id", "--checkpoints"):
                values[values.index(flag) + 1] = f"<{flag}>"
            return values

        self.assertEqual(normalize(mse), normalize(mss))

    def test_release_contains_no_shell_launchers(self):
        self.assertEqual(list(ROOT.rglob("*.sh")), [])


if __name__ == "__main__":
    unittest.main()
