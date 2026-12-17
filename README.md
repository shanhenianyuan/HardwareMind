# HardwareMind

Profile Linux hosts for model execution. HardwareMind combines device inventory, GPU microbenchmarks and framework workloads in one portable JSON report. The local dashboard reads the same report as the CLI.

## Quick start

Use Python 3.10+ on the target host. Inventory and the dashboard use the standard library. Run from the repository or install the package with `python -m pip install .` to get the `hardwaremind` command.

```sh
python -m hardwaremind --name inference-01 --port 8765
python -m hardwaremind --json > inventory.json
python -m hardwaremind --gpu-only --gpu 0 > gpu.json
python -m hardwaremind --benchmark --path . --path /tmp > full.json
```

Open `http://127.0.0.1:8765` on the host. The dashboard starts with a read-only scan. Select **GPU only** or **All workloads** and click **Run benchmarks** on an idle host. Export results before rescanning. Imported reports stay in the browser. A rescan returns to the local host. Reports include machine identifiers and paths. Keep the unauthenticated server on loopback.

### Optional dependencies

| Workload | Setup |
| --- | --- |
| CPU FP32 matrix multiplication | `python -m pip install '.[cpu]'` |
| GPU tensor and layout tests | Install a [PyTorch build](https://pytorch.org/get-started/locally/) matching CUDA or ROCm. Verify `torch.cuda.is_available()`. |
| CUDA instruction and memory tests | Install a compatible NVIDIA driver, CUDA toolkit with NVRTC and CuPy. For CUDA 12 use `python -m pip install '.[cuda12]'`. Install only one CuPy distribution. |
| NVIDIA telemetry | Make the GPU and nvidia-smi visible to the process. Driver attributes also use libcuda.so.1. |

Each optional backend runs independently. Inspect every workload status. A successful CLI exit means a report was produced, even when a workload failed or was skipped. Use the visible runtime ordinal for `--gpu`. Repeat per device and match PCI addresses when visibility masks remap devices.

## GPU coverage

| Layer | Evidence |
| --- | --- |
| Driver | SM count, warp width, launch limits, register and shared memory budgets, L1 support, L2 capacity, clocks, memory bus, ECC and copy engines |
| Core execution | Four FP32 FMA chains per lane, warp XOR shuffle with add, packed float4 add |
| Matrix instructions | Explicit warp-level FP16 inputs and FP32 accumulation using m16n8k16 MMA on CUDA compute capability 8.0+ |
| GEMM | FP64, FP32, FP16, BF16 and TF32-allowed modes where available. Compare contiguous and transposed operands, square, skinny and misaligned shapes |
| Layout | Strided FP32 vector reads and bidirectional FP16 NCHW / NHWC conversion |
| Memory | Shared-memory read strides, randomized dependent loads from 16 KiB to 64 MiB, device copies and pinned host transfers |
| Toolchain | Compiler versions, framework build targets, runtime versions, NVRTC options and per-kernel resource attributes |

CUDA driver and custom instruction probes are NVIDIA-specific. PyTorch workloads can also run on ROCm. PCI enumeration alone cannot establish framework support. See [measurement methodology](ARCHITECTURE.md) before comparing systems.

## Host workloads

CPU and memory inventory uses Linux affinity, procfs and cgroup v2 limits at the mount root. Nested or legacy groups can reduce actual capacity. CPU GEMM and a single-thread 96 MiB memory copy use warmup followed by the median of three intervals of at least 0.5 s.

Each configured directory receives a temporary 64 MiB direct I/O file. Sequential writes include fsync. Reads use the same file. The 1 MiB random block repeats. Virtualization, caching below the filesystem and deduplication can affect results. Multiple paths may share capacity.

Network inventory reports cumulative byte counters and link metadata. For a TCP upload, run the receiver on an authorized peer in an isolated network. Restrict TCP port 18765 to the sender. Replace the example address with the receiver's IPv4 address.

```sh
# Receiver
python -m hardwaremind --receive 192.168.1.20
# Sender
python -m hardwaremind --benchmark --peer 192.168.1.20
```

The unauthenticated receiver waits 60 seconds for one connection and discards 256 MiB. Start it closer to the network phase if GPU compilation takes longer. The single-stream result includes the completion acknowledgement. Local loopback does not measure NIC throughput.

## Validation

Run `python -m unittest -v`. Set `NVRTC_LIBRARY` to the absolute path of libnvrtc.so to compile the probes for compute_80 and compute_90 offline. With ptxas on PATH the test also assembles both targets. Hardware validation requires a separate run of `--gpu-only` on a compatible device.

## Cross-vendor profiling and backend grades

See [compiler analysis, evidence levels and platform coverage](OPENASSEMBLER.md). Install the vendor-specific PyTorch distribution before running a device test. The CLI and dashboard accept the same runtime selection at startup.

```sh
python -m hardwaremind --runtime npu --gpu 0 --gpu-only > ascend.json
python -m hardwaremind --runtime musa --gpu 0 --gpu-only > musa.json
python -m hardwaremind --runtime mlu --gpu 0 --gpu-only > mlu.json
python -m hardwaremind --runtime cuda --gpu 0 --gpu-only > compatible.json
```

The GPU graph worker tests a residual MLP and its constituent operations. A compatible Triton installation enables the RMS candidate. Inspect backends for device-scoped evidence and benchmarks for validation errors, case failures, timing samples, host submission costs and speedups. A scan without benchmarks can only report discovery. To run the optional offline DSL compilation test, install Triton 3.2 and set HM_TEST_TRITON=1. The CPU reference test requires PyTorch.
