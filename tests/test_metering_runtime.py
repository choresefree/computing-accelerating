"""Exercise startup and cleanup at the training process boundary."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is required for metering tests") from exc

from metering.probe import Probe
from metering.runtime import Meter

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "training-metering"


class MeteringRuntimeTest(unittest.TestCase):
    def test_zip_is_opt_in_and_counts_only_completed_backwards(self):
        prefix = "TEST-METER:"
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "metering.zip"
            env = {k: v for k, v in os.environ.items() if not k.startswith("TRAIN_OBS_")}
            env.update(WORLD_SIZE="1", RANK="0", TRAIN_OBS_LOG_PREFIX=prefix)

            def run(*args):
                return subprocess.check_output(
                    [sys.executable, "-B", *args], cwd=directory, env=env, text=True, timeout=60
                )

            run(EXAMPLE / "export.py", bundle)
            env.update(PYTHONPATH=str(bundle), TRAIN_OBS_BACKEND="metering")
            run("-c", "import metering, sys; assert 'metering.runtime' not in sys.modules")
            env["TRAIN_OBS_ENABLED"] = "1"
            output = run(EXAMPLE / "toy.py")

        rows = [
            json.loads(line[len(prefix) :])
            for line in output.splitlines()
            if line.startswith(prefix)
        ]
        self.assertTrue(rows)
        self.assertEqual(rows[0]["total"], "7")
        self.assertEqual(sum(row["final"] for row in rows), 1)
        final = rows[-1]
        self.assertTrue(final["final"])
        self.assertEqual(final["metering_status"], "estimated")
        self.assertEqual((final["total_params"], final["trainable_params"]), ("9", "9"))
        self.assertEqual(final["total"], "245")
        self.assertEqual(
            final["breakdown"], {"text": "35", "vision": "140", "action": "0", "other": "70"}
        )

    def test_partial_probe_install_restores_torch_and_does_not_abort_training(self):
        original_cat = torch.cat
        enter = Probe.__enter__

        def fail(probe):
            enter(probe)
            raise RuntimeError("interrupted probe setup")

        model = torch.nn.Linear(1, 1)
        with patch.object(Probe, "__enter__", fail), patch("metering.runtime.diagnostic") as report:
            meter = Meter()
            model(torch.ones(1, 1)).sum().backward()
        self.assertTrue(meter.failed)
        self.assertIsNotNone(model.weight.grad)
        self.assertIs(torch.cat, original_cat)
        self.assertFalse(model._forward_hooks)
        self.assertEqual(report.call_args.args, ("unsupported",))
