import unittest
from unittest.mock import Mock, patch

from hardwaremind.gpu.backends import LAYERS, grade
from hardwaremind.gpu.graph import exercise, select, validate


class EvidenceTests(unittest.TestCase):
    def test_discovery_is_not_execution(self):
        reports = grade({k: {"compiler": "present"} for k in LAYERS}, [])
        self.assertEqual([r["grade"] for r in reports], ["E1"] * 5)

    def test_case_scope(self):
        tools = {k: {} for k in LAYERS}
        result = {
            "name": "GPU graph",
            "status": "ok",
            "details": {
                "device": "npu:1",
                "cases": {
                    "valid": {"layer": "Unified DSL", "validated": True},
                    "failed": {"layer": "General graph", "validated": False},
                },
            },
        }
        self.assertEqual(grade(tools, [result])[1]["grade"], "E2")
        result["rates"] = {"valid": {"samples": [1, 2, 3]}}
        rows = grade(tools, [result])
        self.assertEqual([r["grade"] for r in rows], ["E0", "E3", "E0", "E0", "E0"])
        self.assertEqual(rows[1]["evidence"][0]["target"], "npu:1")
        result["status"] = "error"
        self.assertEqual(grade(tools, [result])[1]["grade"], "E0")

    def test_vendor_selection(self):
        for name in ("musa", "mlu", "npu", "cuda"):
            torch = Mock()
            runtime = getattr(torch, name)
            runtime.device_count.return_value = 2
            with patch.dict("os.environ", HARDWAREMIND_RUNTIME=name):
                self.assertEqual(select(torch, 1)[0], name + ":1")
                runtime.set_device.assert_called_once_with(1)

    def test_cpu_reference_harness(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional PyTorch reference")
        torch.set_num_threads(2)
        details = {}
        rates = exercise(torch, "cpu", lambda: None, details, dsl=False)
        self.assertEqual(details["failures"], {})
        self.assertEqual(len(rates), 27)
        self.assertTrue(all(len(r["host_ms"]) == 3 for r in rates.values()))
        from hardwaremind.gpu.graph import memory_paths

        memory_paths(torch, "cpu", lambda: None, details, rates)
        self.assertEqual(len(rates), 39, details["failures"])
        with self.assertRaises(AssertionError):
            validate(
                torch, torch.zeros(2), torch.ones(2).double(), "cpu", torch.float32
            )

    def test_offline_triton(self):
        import os

        if not os.getenv("HM_TEST_TRITON"):
            self.skipTest("Set HM_TEST_TRITON=1 with Triton 3.2")
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile

        from hardwaremind.gpu.dsl import _rms

        for width in (255, 256):
            for dtype in ("*fp32", "*bf16", "*fp16"):
                with self.subTest(width=width, dtype=dtype):
                    src = ASTSource(
                        fn=_rms,
                        signature={"x": dtype, "y": dtype},
                        constants={"N": width, "BLOCK": 256},
                    )
                    compiled = compile(src, target=GPUTarget("cuda", 80, 32))
                    self.assertIn("tt.reduce", compiled.asm["ttir"])
                    self.assertTrue(compiled.asm["cubin"])
