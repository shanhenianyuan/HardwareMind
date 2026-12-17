# HardwareMind

Intelligent awareness of hardware compute characteristics for optimizing model execution strategies.

> Research notes and materials — continuously updated.

## Linux 环境快速探测

在目标环境中使用 Python 3.10+，无需第三方包、管理员权限或外部服务。

```bash
python3 hardwaremind.py --name '当前计算环境'
```

浏览器访问本机 `127.0.0.1:8765`，打开页面时自动扫描，点击「重新探测」刷新本机快照。可通过 `--port` 修改端口。服务仅监听回环地址，无身份认证，请勿直接暴露到公网。

默认探测当前目录的文件系统。可重复指定 `--path` 检查模型、缓存和数据集目录。不同路径可能共享同一存储，容量不能直接相加。

### 其他环境

只需将 hardwaremind.py 放到目标机器，在目标机器执行以下命令，然后将结果文件传回本机，在仪表盘中选择「导入报告」。导入在浏览器内完成，重新探测会返回仪表盘服务所在机器。报告包含主机名、目录和硬件信息，请按内部资产信息保管。

```bash
python3 hardwaremind.py --name inference-01 --path . --path /tmp --json > environment.json
```

### 数据范围

- CPU 和内存来自 procfs、进程亲和性和挂载根目录的 cgroup v2 配额。嵌套组或 cgroup v1 可能高估容量。内存余量按系统可用量与组内剩余配额取较小值。
- 扫描 sysfs 的显示和计算加速类 PCI 设备，可能包含仅显示用途的设备。可见不代表模型框架可用。NVIDIA 通过兼容的 nvidia-smi 读取 CUDA 计算能力、显存、利用率与功率上限，查询限时三秒。其他设备仅显示系统公开的基本参数。容器需要映射相应设备与驱动。
- 网卡统计排除 lo。RDMA 标志来自设备目录，不验证端到端通信。存储介质来自块设备队列，虚拟挂载可能无法识别。
- 默认只读枚举，需手动启动压测。若路径指向失联的网络文件系统，系统调用可能阻塞。

运行 `python3 -m unittest -v` 验证探测器。仪表盘提供 `GET /api/scan` 返回与 CLI 相同的版本 1 JSON，同时扫描会返回 HTTP 429。

## 实测性能

压测时将 benchmarks.py 与 hardwaremind.py 放在同一目录。在仪表盘点击「开始压测」，或直接运行以下命令。CPU 矩阵测试需要 NumPy，GPU 测试需要与驱动匹配的 PyTorch。缺失依赖时对应项跳过，其余继续。

```bash
python3 hardwaremind.py --benchmark --gpu 0 --path . > benchmark.json
```

- CPU 使用 NumPy FP32 方阵乘法，GPU 使用指定 PyTorch 可见设备执行 FP16 方阵乘法并同步。按每次 2N³ 次浮点操作估算。内存测试使用单线程复制 96 MiB，仅计有效载荷。以上均预热一次，再进行三轮至少 0.5 秒的测试，取中位数。
- 每个路径顺序写入并回读 64 MiB 匿名临时文件，使用相同的随机 1 MiB 数据块、队列深度 1、直接 I/O 和写后 fsync。文件系统不支持时不回退到缓存模式。虚拟化、底层缓存及去重仍会影响结果。
- 在空闲环境运行。每项独立子进程，超时 25 秒。结果是当前负载下的短时吞吐量，不能推算长时间稳定性、模型请求速度或硬件峰值。导出 JSON 保留样本，重新探测会替换当前报告。

### 两机网络

仅在可信隔离网络使用。接收端无认证，限制防火墙只允许测试机访问 TCP 18765。在授权接收机上运行下列命令，将示例地址替换为接收机实际 IPv4 地址。

```bash
python3 hardwaremind.py --receive 192.168.1.20
```

60 秒内在发送机运行以下命令，或用同一 --peer 参数启动仪表盘再点击压测。接收机只接收一次 256 MiB 数据，不落盘，重测前需重新启动。结果为单向 TCP 应用层吞吐，含末尾确认。回环测试仅验证流程。

```bash
python3 hardwaremind.py --benchmark --peer 192.168.1.20
```
