# From compiler ownership to accelerator evidence

## Sources and scope

This analysis uses Qingyang Lucas Fang's [project abstract and reported experiments](https://github.com/lucialuka/openassembler.lucaf.me/blob/762ff0ab77d1758770b94f6d6c8bf9c4b2a1c06a/src/data/openAssemblerData.ts), the [compiler architecture](https://github.com/lucialuka/OpenAssembler/blob/5843eba325442bc1de788df4ccc318a9f2a74157/docs/ARCHITECTURE.md), [model contract](https://github.com/lucialuka/OpenAssembler/blob/5843eba325442bc1de788df4ccc318a9f2a74157/docs/MODELS.md) and [published evidence](https://github.com/lucialuka/OpenAssembler/tree/5843eba325442bc1de788df4ccc318a9f2a74157/docs/evidence). The [linked manuscript](https://arxiv.org/abs/2612.18701v1) was inaccessible during implementation. Numerical claims below come from project materials and have not been independently reproduced.

## What changes when the compiler owns the binary?

**Attribution.** A frontend can select a tile and still delegate register allocation, instruction order and encoding to another compiler. OpenAssembler targets SM80 directly. It schedules and encodes SASS, inserts it into a cubin container and audits executable ownership. Container provenance, graph coverage and actual executed instructions are separate questions. HardwareMind records which call was made and hashes exposed Triton artifacts. A hash identifies an artifact. Proving that the device executed it requires a launch trace correlated with that binary. A vendor PyTorch operation may internally fall back even when the returned tensor is on the expected device.

**Dependency and resource constraints.** Independent arithmetic chains expose issue capacity while a single dependency chain exposes latency. On SM80 the project distinguishes same-pipe, cross-pipe and predicate dependencies, and uses scoreboards for variable completion. Aligned register groups constrain allocation. Overlapping global transfers, shared loads and matrix operations can hide latency until live ranges grow enough to force spills or reduce resident work. Therefore a faster matrix instruction need not yield a faster projection. Measure register use, shape and data movement with the workload. Never transfer SM80 stall counts, warp size or bank assumptions to another vendor.

**Numerics.** The project describes lane-level validation and hardware hazards missed by emulation. A model checksum can hide compensating lane errors. HardwareMind quantizes inputs once, converts those exact values to FP64 for the CPU reference, checks device, dtype and shape and compares every output element at first execution and after each timed group. Absolute and relative tolerances are 0.002, 0.01 and 0.05 for FP32, FP16 and BF16. This validates specific inputs, without claiming bit-exact accumulation or coverage of denormals, exceptions and concurrency hazards.

**Shape policies.** The project reports 42 specific policies and 1.033–2.460x relative to its own reference. A single global ranking would lose that denominator. Compare identical shapes and inputs. A width of 255 exercises masked tails while 256 is aligned. The row count also changes in the MLP suite, so cross-shape timing differences cannot isolate alignment. Only compare candidates within one case. The transpose experiment preserves logical weights and changes physical strides. It excludes the one-time packing cost. Include that cost separately when weights change per request.

**Whole-model execution.** The upstream system captures fixed shapes, lowers forward and training phases and can replay graphs. Its reported 429 to 52 microseconds concerns host enqueue for one small decoder case. Device service time and end-to-end throughput require separate measurements. HardwareMind runs a complete synthetic residual MLP forward pass. It changes only RMS normalization in the DSL candidate and retains eager projections, activation and residual. There is no whole-model native compilation, graph replay or training claim here.

For a baseline normalization fraction f and local speedup s, the idealized end-to-end speedup with all other costs unchanged is 1 / (1 - f + f / s). With f = 0.1 and s = 2, that gives about 1.053x. Extra launches, layout conversions or synchronization can erase the gain. Compare standalone RMS and full MLP ratios separately. Never infer f from isolated operation timings alone.

## What to measure on a new accelerator

| Layer | Recommended priority | Current executable evidence | Remaining gate |
| --- | --- | --- | --- |
| General graph | S / required | PyTorch residual MLP, projection, reduction, RMS, transposed weights and copies | Verify runtime placement with vendor traces |
| Unified DSL | A / first migration | Triton RMS alone and inside the same model | Test the exact vendor distribution. FlagTree and TileLang package discovery alone provides no execution evidence |
| Vendor native | A / measured bottlenecks | Ascend RMS via torch_npu when available | Compare direct Ascend C, MACA or MUSA kernels with equivalent precision, shape and synchronization |
| Compiler IR | B / advanced tuning | Tool discovery and optional Triton stage hashes | Run a documented pass with before/after IR, output validation and matched timing |
| Instruction | C / conditional research | Existing SM80+ inline PTX MMA probe via NVRTC | Require a documented target ISA, supported assembler, device validation and instruction attribution |

These letters rank engineering investment. The dashboard's E grades measure evidence, separately for each layer. E0 means no observed evidence, E1 a package or executable was found, E2 a validated case, E3 a validated case with three timing samples. The row summarizes the strongest case. Expand the list to check its device and scope. E3 on one operator cannot certify a compiler stack. The generic IR tools opt and mlir-opt provide no vendor attribution.

## Device qualification

Install the vendor-matched framework and driver in an isolated environment. Select the corresponding PyTorch namespace. Test one visible ordinal at a time.

| Target | Runtime | Limits |
| --- | --- | --- |
| Huawei Ascend | npu / torch_npu | RMS vendor binding is distinct from a custom Ascend C kernel |
| Moore Threads | musa / torch_musa | Portable cases only unless a compatible Triton provider is installed |
| Cambricon | mlu / torch_mlu | Portable cases only unless a compatible Triton provider is installed |
| MetaX MACA | cuda only for builds exposing torch.cuda | Check the reported model and vendor build. No direct MACA compiler adapter |
| CUDA / ROCm | cuda | The CuPy instruction suite requires NVIDIA CUDA |

Auto selection tries npu, musa, mlu and cuda in order. On mixed hosts set the runtime explicitly. Explicit npu, musa and mlu runs exclude CUDA-specific suites. If a provider lacks a required operator, preserve the failure and investigate its effect on the full graph. Never substitute CPU timings.

The portable suite uses three groups of eight calls. Synchronized wall time includes framework and device work. Host submission time includes any implicit synchronization. First-call time may include initialization, compilation or a cache hit. The eager/candidate ratio uses median synchronized times. Pageable copies and stride-four reads report logical payload. These sizes do not reveal cache capacities. Dedicated CUDA tests are described in [the measurement contract](ARCHITECTURE.md).
