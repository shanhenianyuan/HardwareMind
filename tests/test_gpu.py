import ctypes as ct
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hardwaremind.gpu import inventory, micro, timing


class ProfileTests(unittest.TestCase):
    def test_driver_absent(self):
        with patch.object(inventory, "cuda_devices", side_effect=OSError("no driver")):
            result = inventory.inspect_gpu()
        self.assertEqual(result["devices"], [])
        self.assertEqual(result["driver_error"], "no driver")

    def test_driver_attributes(self):
        class Driver:
            def cuInit(self, flags):
                return 0

            def cuDeviceGetCount(self, ptr):
                ptr._obj.value = 1
                return 0

            def cuDeviceGet(self, ptr, index):
                return 0

            def cuDeviceGetPCIBusId(self, buf, size, dev):
                buf.value = b"0000:AB:00.0"
                return 0

            def cuDeviceGetName(self, buf, size, dev):
                buf.value = b"Test device"
                return 0

            def cuDeviceGetAttribute(self, ptr, key, dev):
                if key == 38:
                    return 1
                ptr._obj.value = {16: 108, 10: 32, 75: 8, 76: 0}.get(key, 0)
                return 0

        with patch.object(ct, "CDLL", return_value=Driver()):
            (device,) = inventory.cuda_devices()
        self.assertEqual(device["bus"], "0000:ab:00.0")
        self.assertEqual(device["capability"], "8.0")
        self.assertEqual(device["groups"]["Execution"]["SM count"], 108)
        self.assertIsNone(device["groups"]["Cache and global memory"]["L2 bytes"])

    def test_event_scaling(self):
        data = timing.sample(
            lambda: None, lambda launch, n: 2 * n, 1_000_000_000, "GB/s"
        )
        self.assertEqual(data["value"], 500)
        self.assertEqual(data["repeats"], 10)
        self.assertEqual(data["ms_per_launch"], [2, 2, 2])

    def test_zero_time(self):
        with self.assertRaises(ValueError):
            timing.sample(lambda: None, lambda launch, n: 0, 1, "GB/s")

    @unittest.skipUnless(
        os.getenv("NVRTC_LIBRARY"), "Set NVRTC_LIBRARY for offline compilation"
    )
    def test_nvrtc(self):
        lib = ct.CDLL(os.environ["NVRTC_LIBRARY"])
        source = Path(micro.__file__).with_name("probes.cu").read_bytes()
        for target in ("compute_80", "compute_90"):
            with self.subTest(target=target):
                prog = ct.c_void_p()
                self.assertEqual(
                    lib.nvrtcCreateProgram(
                        ct.byref(prog), source, b"probes.cu", 0, None, None
                    ),
                    0,
                )
                try:
                    options = (ct.c_char_p * 2)(
                        b"--std=c++14", f"--gpu-architecture={target}".encode()
                    )
                    code = lib.nvrtcCompileProgram(prog, 2, options)
                    size = ct.c_size_t()
                    lib.nvrtcGetProgramLogSize(prog, ct.byref(size))
                    log = ct.create_string_buffer(size.value)
                    lib.nvrtcGetProgramLog(prog, log)
                    self.assertEqual(code, 0, log.value)
                    self.assertEqual(lib.nvrtcGetPTXSize(prog, ct.byref(size)), 0)
                    ptx = ct.create_string_buffer(size.value)
                    lib.nvrtcGetPTX(prog, ptx)
                    for op in (
                        b"mma.sync.aligned.m16n8k16",
                        b"fma.rn.f32",
                        b"shfl.sync",
                        b"ld.volatile.shared",
                        b"ld.volatile.global",
                    ):
                        self.assertIn(op, ptx.value, op)
                    if shutil.which("ptxas"):
                        with tempfile.TemporaryDirectory() as folder:
                            path = Path(folder) / "test.ptx"
                            path.write_bytes(ptx.value)
                            subprocess.run(
                                [
                                    "ptxas",
                                    "-arch=" + target.replace("compute", "sm"),
                                    str(path),
                                    "-o",
                                    str(path.with_suffix(".cubin")),
                                ],
                                check=True,
                            )
                finally:
                    lib.nvrtcDestroyProgram(ct.byref(prog))


class ScopeTests(unittest.TestCase):
    def test_gpu_only(self):
        from hardwaremind.service import Target

        with (
            patch("hardwaremind.runner.subprocess.run") as execute,
            patch(
                "hardwaremind.service.scan",
                return_value={"compute": {"available": 2**30, "cpu": 4}},
            ),
        ):
            execute.return_value.stdout = '{"status":"skipped","note":"fixture"}'
            result = Target("test", (Path.cwd(),), gpu=2).profile("gpu")
        self.assertEqual(
            [x["name"] for x in result["benchmarks"]],
            ["GPU graph", "GPU", "GPU kernels"],
        )
        self.assertTrue(all(x["target"] == 2 for x in result["benchmarks"]))
        self.assertEqual(execute.call_count, 3)
