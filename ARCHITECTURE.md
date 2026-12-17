# Architecture and measurement contract

## Control flow

1. The CLI and HTTP adapters create an immutable `service.Target`. Its profile method selects read-only inventory, GPU-only workloads or a full run.
2. `inventory` collects Linux resources. `gpu.inventory` reads CUDA driver attributes by visible device ordinal. Unsupported attributes remain null. PCI devices and runtime-visible devices are separate lists because virtual devices and partitions can share a physical address.
3. `runner` schedules sequential subprocesses using the current Python interpreter. `worker` loads one registered workload. Optional GPU libraries are imported inside the selected backend. Each GPU suite has a 120-second timeout. Other workloads receive 25 seconds each. The HTTP adapter serializes requests for local measurements.
4. `gpu.tensor` measures PyTorch operations. `gpu.micro` builds `probes.cu` through CuPy and NVRTC. Both use `gpu.timing` for device-event timing. Host workloads live in `workloads`.
5. The dashboard and CLI consume the same version 1 snapshot. The optional gpu, mode and benchmarks fields extend the original inventory format.

The HTTP API exposes GET /api/scan, POST /api/benchmark and POST /api/benchmark/gpu. POST requires the X-HardwareMind header with value benchmark. The server selects paths, device and peer at startup.

## Interpreting results

- Each workload records a target, elapsed wall time, status and note. Successful cases include a rates map with units. GPU entries retain three samples, per-launch milliseconds, operation count or byte count, and repetition count. Details capture backend metadata and individual failures. Check case failures even when a suite succeeds.
- GPU event timing excludes initial compilation, allocation and warmup. A pilot selects 1 to 128 launches targeting about 20 ms per sample. Use the median. Event times can include dispatch gaps for small kernels. Repeat under stable power, temperature and background load.
- Arithmetic counts two FLOPs per FMA. Warp MMA counts 2 x 16 x 8 x 16 FLOPs per warp instruction. The accumulator chain measures dependent throughput. Framework GEMM uses 2MNK and records operand strides in elements. NT uses a transposed view of the right operand. TF32 permission does not prove instruction selection. A finite-output check and a sampled dot product catch gross errors.
- Vector rates count unique input and output bytes. Packed float4 rates count both reads and writes. Layout conversions and device or host copies count payload once. Short device copies can be cache-resident.
- The pointer chase visits a shuffled cycle with one node every 128 bytes. Each launch performs at least one full traversal. The measured latency includes dependent addressing and loop overhead. Cache policy, translation and contention affect the result. Working-set sizes cannot identify exact L1, L2 or DRAM hit rates. Shared read strides change bank access patterns and the test also includes accumulation.
- Runtime kernel attributes expose compiler resource allocation including registers and local/shared bytes. These values cannot establish achieved occupancy, spills or instruction issue rates. Use a hardware profiler to confirm those counters.

## Extending the package

Add a backend under hardwaremind/gpu or a host workload in workloads. Register the callable and target in runner. Return a note, rates and optional details, or raise Skip with a precise reason. Keep dependencies lazy, validate outputs outside timing, state byte and operation conventions, and add a test for missing hardware. Package any new kernel sources in pyproject.toml.
