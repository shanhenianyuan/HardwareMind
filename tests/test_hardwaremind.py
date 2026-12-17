import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from hardwaremind import inventory as hm


class ProbeTests(unittest.TestCase):
    def test_local_snapshot(self):
        result = hm.scan("local", [Path.cwd()])
        json.dumps(result)
        self.assertGreater(result["compute"]["memory"], 0)
        self.assertGreater(result["compute"]["cpu"], 0)
        self.assertLessEqual(result["compute"]["cpu"], result["compute"]["threads"])
        self.assertGreater(result["disks"][0]["total"], 0)
        self.assertTrue(result["disks"][0]["mount"])

    def test_unavailable_path(self):
        result = hm.scan("local", [Path("/dev/null/invalid"), Path.cwd()])
        self.assertEqual(len(result["disks"]), 1)
        self.assertIn("/dev/null/invalid", result["warnings"][-1])

    @patch("hardwaremind.inventory.shutil.which", return_value="nvidia-smi")
    @patch("hardwaremind.inventory.subprocess.run")
    def test_nvidia(self, run, which):
        run.return_value.stdout = (
            "00000000:ab:00.0, NVIDIA A100, 550, 40960, 0, 8.0, 90, 400.00\n"
        )
        cards, _ = hm.accelerators()
        card = next(c for c in cards if c["bus"] == "0000:ab:00.0")
        self.assertEqual(card["memory"], 40 * 2**30)
        self.assertEqual(card["free"], 0)
        self.assertEqual(card["capability"], "8.0")

    @patch("hardwaremind.inventory.shutil.which", return_value="nvidia-smi")
    @patch(
        "hardwaremind.inventory.subprocess.run",
        side_effect=subprocess.TimeoutExpired("nvidia-smi", 3),
    )
    def test_driver_timeout(self, run, which):
        result = hm.scan("local", [Path.cwd()])
        self.assertIn("timed out", result["warnings"][-1])
        self.assertTrue(result["disks"])


class BenchmarkTests(unittest.TestCase):
    def test_missing_peer(self):
        from hardwaremind import workloads as benchmarks

        with self.assertRaises(benchmarks.Skip):
            benchmarks.network(None)

    def test_median(self):
        from hardwaremind import workloads as benchmarks

        with patch.object(
            benchmarks, "clock", side_effect=[0, 0, 1, 1, 1, 1, 3, 3, 3, 3, 7, 7]
        ):
            result = benchmarks.measure(lambda: None, 1e9, "GB/s")
        self.assertEqual(result["samples"], [1, 0.5, 0.25])
        self.assertEqual(result["value"], 0.5)

    def test_isolated_failures(self):
        report = {"compute": {"cpu": 2, "available": 0}}
        from hardwaremind.runner import run

        result = run(report, ["/dev/null/invalid"], None, 0)
        self.assertEqual(
            [r["status"] for r in result],
            ["skipped", "skipped", "skipped", "skipped", "skipped", "error", "skipped"],
        )
