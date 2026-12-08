# CNPUSoftware 1.0

本目录用于开发面向 `VCU128QuadCNPUSharedSPMConfig` 的 CNPU 推理软件。

| 目录 | 职责 |
| --- | --- |
| `offline/` | 模型导入、共用算子、编译打包、校验和性能分析。 |
| `online/` | Rocket 上的运行时、调度和设备驱动，以及 Host 的提交和结果回收。 |
| `tests/` | 新框架的离线测试、板级用例、固定样本 ID 和负载定义。 |

CNPU 的 ISA 和 MMIO 头文件在 [`generators/cnpu`](../../generators/cnpu)，实验 ELF 通过 [`software/cfos`](../cfos) 的 SDK 构建和运行。板级流程见 [Chipyard 到 VCU128 FPGA](../../CHIPYARD_TO_FPGA.md)。

## 开发准备

在已初始化 Conda 的 shell 中，从 Chipyard 根目录加载项目环境并运行：

```sh
source env.sh && source scripts/chipyard-build-resources.sh
make -C software/cnpu_software prepare
make -C software/cnpu_software check
```

`prepare` 检查四个 SimpleNNs 导出目录中的 `manifest.json` 是否可读，并创建本地的 `models/` 和 `runs/` 产物目录。数据默认来自 `~/proj/SimpleNNs/for_npu`，可通过 `CNPU_DATA_ROOT=/path/to/for_npu` 覆盖。`BUILD_DIR` 可覆盖默认的 `build/cnpu_software/`。

`check` 运行现有共用算子、ResNet50 和 ViT-B/16 的 Python 离线回归。这些回归可以在没有板卡的机器上运行。完整程序包检查需要相应的旧版 v2 程序包，可以通过 `CNPU_TEST_BUNDLES` 指定包含各模型目录的根路径。缺少程序包时，测试会报告对应检查被跳过。

## 产物约定

后续生成的模型包放在 `build/cnpu_software/models/<model>/`，其 `bundle.json` 记录源导出、编译目标和执行变体。实验 ELF 和调度性能表放在 `build/cnpu_software/`。每次板测的 `run.json`、结果和按需采集的 trace 放在 `build/cnpu_software/runs/<run-id>/`。

当前目录提供开发准备和回归入口。已有模型编译器和执行器继续通过各自的 `tests/vcu128_cnpu_*` 目录使用。
