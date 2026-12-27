"""Exercise vendor output formats without a device or PyTorch installation."""

import unittest
from unittest.mock import patch

from benchmarks.availability import smi
from benchmarks.performance.communication.vendor import parse_results


class InventoryTests(unittest.TestCase):
    def test_smi_csv(self):
        output = '3, "Card, XL", 1.2, 24576, N/A\n'
        for kind, tool in (("gpu", "nvidia-smi"), ("ppu", "ppu-smi")):
            with (
                self.subTest(kind=kind),
                patch.object(smi.subprocess, "check_output", return_value=output) as query,
            ):
                (device,) = smi.inventory(kind)
                command = query.call_args.args[0]
                self.assertEqual(command[0], tool)
                self.assertTrue(command[1].startswith(f"--query-{kind}="))
                self.assertEqual(device["smi_index"], 3)
                self.assertEqual(device["model"], "Card, XL")
                self.assertEqual(device["total_MiB"], 24576)
                self.assertIsNone(device["used_MiB"])


class CollectiveTests(unittest.TestCase):
    def test_three_rank_gather(self):
        # For three ranks the shard sizes differ due to NCCL's 16-byte alignment.
        for backend, op, counts in (
            ("nccl", "none", [1398100, 2796200, 5592404, 11184808]),
            ("pccl", "null", [1398101, 2796202, 5592405, 11184810]),
        ):
            with self.subTest(backend=backend):
                report = "\n".join(
                    f"{n * 12} {n} float {op} -1 200 80 53.33 0 180 90 60 0" for n in counts
                )
                rows = parse_results(report, backend, "all_gather", 3)
                self.assertEqual(len(rows), 8)
                self.assertEqual(rows[0]["size_bytes"], counts[0] * 12)
                self.assertEqual(rows[0]["mode"], "out-of-place")
                self.assertEqual(rows[1]["mode"], "in-place")
                self.assertEqual(rows[1]["busbw_GB_s"], 60)

    def test_bad_report_rejects_entire_measurement(self):
        report = "\n".join(
            f"{m << 20} {m << 18} float sum -1 200 80 80 0 180 90 90 0" for m in (16, 32, 64, 128)
        )
        self.assertEqual(len(parse_results(report, "nccl", "all_reduce", 2)), 8)
        for bad in (
            report[:-1] + "1",
            report.rsplit("\n", 1)[0],
            report.replace("180", "nan"),
            "# pccl-tests version 1\n" + report,
        ):
            with self.subTest(report=bad), self.assertRaises(ValueError):
                parse_results(bad, "nccl", "all_reduce", 2)
