# Chipyard 到 VCU128 FPGA

这份指南适用于 pve 上通过 PCIe 连接的 VCU128。Chipyard 生成 SoC RTL，Vivado 平台工程负责板级综合和烧写，CFOS 负责加载和运行实验 ELF。只改实验软件时，重新构建 ELF 就可以在同一张 bitstream、同一 CFOS 会话里继续做实验。

| 这次改了什么 | 从哪一步开始 |
| --- | --- |
| Chipyard Config、RTL 或加速器硬件 | 重新导入 RTL，在 Vivado 生成并烧写 bitstream，恢复 PCIe 后启动 CFOS。 |
| 实验代码、模型权重或输入 | 构建有变化的实验 ELF 或数据，使用当前 CFOS 会话提交下一轮。 |
| 只需要分析已有输出 | 使用实验的 Host 校验脚本离线检查结果文件。 |

## 文件在哪里

| 位置 | 用途 |
| --- | --- |
| [Chipyard CNPU Configs](generators/chipyard/src/main/scala/config/CNPUConfigs.scala) | VCU128 的 Rocket、CNPU、FBus、CFOS BRAM 和启动地址配置。 |
| [CNPU 子模块](generators/cnpu/README.md) | CNPU RTL、仿真测试、模型打包工具和 [MMIO / 指令协议](generators/cnpu/ISA.md)。 |
| [VCU128 Vivado 平台](../../xilinx_proj/vcu128_chipyard_platform/README.md) | pve 上的固定工程 `~/xilinx_proj/vcu128_chipyard_platform/vcu128_chipyard_platform.xpr`，包含板级 RTL、XDC、XDMA、HBM、FBus bridge 和导入脚本。 |
| [PCIe 热烧录](../../xilinx_proj/FPGA_PCIE.md) | pve 上的 `~/xilinx_proj/fpga_pcie.py` 使用说明，覆盖烧写前下线和烧写后恢复 XDMA。 |
| [CFOS](software/cfos/README.md) | 驻留固件、Host CLI、实验 SDK、板级内存 profile 和双 hart 示例。 |
| [CNPU MLP 上板实验](tests/vcu128_cnpu_mlp/README.md) | 在 CFOS 上跑双 CNPU 核 SharedSPM 推理。支持 MNIST、CIFAR-10 全量和小样本回归。 |
| [早期 SharedSPM 上板测试](tests/vcu128_cnpu_sharedspm/) | 使用一次性板级 START 的 bring-up 测试，保留作历史参考。日常实验使用 CFOS ABI。 |
| [Chipyard 自带 FPGA 流程](fpga/) | Chipyard 的 FPGA shell、构建目标和脚本。pve 上的 VCU128 XDMA/HBM 平台入口见下文。 |

## 首次准备环境

下面的命令使用 pve 上的默认目录。若 checkout 放在别处，调整 `chipyard`。Chipyard 的 Conda 环境提供 RTL 构建和 RISC-V 交叉编译工具。CFOS Host CLI 用自己的 Python 环境。

```bash
chipyard="$HOME/proj/chipyard"
platform="$HOME/xilinx_proj/vcu128_chipyard_platform"
pcie="$HOME/xilinx_proj/fpga_pcie.py"
cfos="$chipyard/software/cfos"
cfos_python="$cfos/.venv/bin/python"
cd "$chipyard"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
source env.sh
source scripts/chipyard-build-resources.sh
```

第一次使用 CFOS 时创建 venv，并构建固件和双 hart 示例。

```bash
/usr/bin/python3 -m venv "$cfos/.venv"
"$cfos_python" -m pip install -r "$cfos/requirements.txt"
make -C "$cfos" all examples
```

## 改了硬件时

当前板级 wrapper 对应 `VCU128QuadCNPUSharedSPMConfig`，有两个 Rocket hart、四个 CNPU 核和 256-bit ChipTop 内存 AXI。下文的双核 MLP 实验使用此前的 `VCU128DualRocketCNPUSharedSPMConfig`。新 Config 可以沿用同一板级工程，只要与板级 wrapper 的 `ChipTop` 接口兼容，并保留 FBus、CFOS 启动和内存布局约定。板级综合顶层固定为 `xdma_chipyard_hbm_top`。

### 生成并导入 RTL

等 Vivado 构建结束，关闭平台工程。运行以下命令生成 RTL、检查 `ChipTop` 端口和内存区间、整批替换工程的 `chipyard_rtl/`，并按新清单更新 `sources_1`。导入成功后，脚本会打印实际导入的源文件数和要打开的 `.xpr`。工程顶层文件由板级工程维护，生成的 `ChipTop.sv` 随每轮 RTL 一起更新。

```bash
config=VCU128QuadCNPUSharedSPMConfig
"$platform/scripts/import_chipyard_rtl.sh" --chipyard-root "$chipyard" \
  --config "$config"
```

也可以分两步，先在 Chipyard 内生成 RTL，再导入明确指定的生成目录。

```bash
make -C "$chipyard/sims/verilator" verilog CONFIG="$config" &&
"$platform/scripts/import_chipyard_rtl.sh" --chipyard-root "$chipyard" \
  --config "$config" \
  --generated "$chipyard/sims/verilator/generated-src/chipyard.harness.TestHarness.$config"
```

外部模块需要先用 SpinalHDL 等工具生成 HDL 时，用 `--pre-build /path/to/generator` 让脚本在 Chipyard elaboration 前调用生成程序。导入完成后，`chipyard_rtl/rtl_package.json` 记录 Config、版本和文件哈希。 [平台导入选项与恢复说明](../../xilinx_proj/vcu128_chipyard_platform/README.md)

### 在 Vivado 构建并热烧录

1. 用 Vivado 2025.2 重新打开 `vcu128_chipyard_platform.xpr`。首次使用新 Config 时先做 **Open Elaborated Design**，确认顶层、`ChipTop` 和目标加速器层级。然后用现有 `synth_1`、`impl_1` 完成综合、实现和 **Generate Bitstream**。`impl_1` 已配置 **Post-Route Phys Opt Design**，directive 为 **Explore**。检查最终时序、DRC 和 CDC。
2. 停止使用 FPGA 的 Host 程序，等 DMA 完成。在 pve 上按下面的顺序热烧录。固定使用本轮在 `vcu128_chipyard_platform.runs/impl_1/xdma_chipyard_hbm_top.bit` 生成的文件。两条 sudo 命令之间需要在 GUI 里操作。

   ```bash
   sudo "$pcie" pre-program
   # Vivado Hardware Manager → Program Device，选择本轮生成的 .bit。
   # 等 Vivado 显示 End of startup status: HIGH，再运行下一条。
   sudo "$pcie" post-program
   "$pcie" status
   ls -l /dev/xdma0_{user,h2c_0,c2h_0}
   ```

3. 确认设备重新枚举且绑定 `xdma`，再启动 CFOS。 [PCIe 热烧录与恢复说明](../../xilinx_proj/FPGA_PCIE.md)

## 用 CFOS 跑实验

CFOS（Chipyard FPGA OS）是 Rocket 上的驻留运行时。它从 BootROM DTB 发现 hart，每轮通过 mailbox 接收一个实验 ELF。实验返回后，hart 回到 CFOS 等待下一轮。CNPU 的配置和任务调度由实验 ELF 负责。

| 内存区间（上界不包含） | 用途 |
| --- | --- |
| `0x08000000–0x08020000` | 128 KiB BRAM。板级 START 的入口是 `0x08000000`，CFOS 固件、mailbox 和常驻栈都放在这里。 |
| `0x2_0000_0000–0x4_0000_0000` | 8 GiB HBM，最后一个可用字节为 `0x3_FFFF_FFFF`。实验的代码、数据、栈和输入输出共享这片窗口。 |

新烧写后执行一次 `boot`，确认 `status` 为 `READY` 且在线 hart 数与 Config 一致。下面的 A → B → A 示例适用于当前双 Rocket 工程。

```bash
cd "$cfos"
"$cfos_python" cfos.py boot
"$cfos_python" cfos.py status
"$cfos_python" cfos.py run build/cpu-a.elf --output-bytes 64 --output build/a.bin &&
"$cfos_python" cfos.py run build/cpu-b.elf --output-bytes 64 --output build/b.bin &&
"$cfos_python" cfos.py run build/cpu-a.elf --output-bytes 64 --output build/a-again.bin &&
od -An -tx8 -w32 build/a.bin build/b.bin build/a-again.bin
```

每轮应有两个 hart 返回 0。结果签名依次是 `aaaaaaaa → bbbbbbbb → aaaaaaaa`，每轮两个 hart 的 BSS 计数都应是 1。 [CFOS 上板操作](software/cfos/README.md#run-on-the-current-vcu128)

### 自定义实验程序

实现 [`int cfos_entry(const struct cfos_args *args)`](software/cfos/include/cfos.h)，通过 `args` 访问输入、输出和 hart 信息。多 hart 程序用 `args->rank` 分工，设备配置及同步由实验负责。返回前排空 DMA，将设备恢复到可再次使用的状态。CNPU SharedSPM 实验每组完成后要确认 `ACK → IDLE`。

下面以一个接收输入并返回 64 字节的单 hart 实验为例。把源码和输入路径换成自己的文件，并按实验的输出格式设置 `--output-bytes`。先用同样的参数做 `--dry-run`，检查 ELF 和 HBM 布局，再提交到板上。

```bash
cd "$cfos"
make app APP_SRCS=/path/to/experiment.c APP_ELF=build/experiment.elf
"$cfos_python" cfos.py run build/experiment.elf --harts 1 \
  --input /path/to/input.bin --output-bytes 64 --dry-run &&
"$cfos_python" cfos.py --timeout 120 run build/experiment.elf --harts 1 \
  --input /path/to/input.bin --output-bytes 64 --output build/result.bin
```

省略 `--harts` 时，CFOS 使用所有在线 hart。程序所需栈较大时可设置 `--stack-bytes`。每轮重载 ELF 并清零 BSS、实验栈及输出缓冲，HBM 中其他地址可能保留上一轮的数据。 [实验 ABI 与编译选项](software/cfos/README.md#write-an-experiment)

## 复测 CNPU SharedSPM MLP

使用 SharedSPM Config 和已启动的 CFOS。模型文件来自 `~/proj/SimpleNNs/for_npu`。若放在别处，可用 `DATA_DIR=/path/to/for_npu` 指定。先构建两套小样本和两套全量实验。

```bash
mlp="$chipyard/tests/vcu128_cnpu_mlp"
make -C "$mlp" MODEL=mnist SAMPLES=128
make -C "$mlp" MODEL=cifar10 SAMPLES=4
make -C "$mlp" MODEL=mnist
make -C "$mlp" MODEL=cifar10
```

在同一个 CFOS 会话先跑小样本，再跑全量。重跑 MNIST 小样本可以顺便验证 CIFAR-10 之后仍能更换 ELF 和继续推理。

```bash
cd "$mlp"
"$cfos_python" host_mlp.py run build/mnist-128 &&
"$cfos_python" host_mlp.py run build/cifar10-4 &&
"$cfos_python" host_mlp.py run build/mnist-128 \
  --output build/mnist-128/result-again.bin
```

小样本都通过后，执行全量测试。

```bash
"$cfos_python" host_mlp.py run build/mnist-all --timeout 600
"$cfos_python" host_mlp.py run build/cifar10-all --timeout 3600
```

CIFAR-10 全量实测约 **11 分钟**，另有 Host 传输和校验时间。结果默认写入所选 bundle 下的 `result.bin`，可用下面的命令离线重查。 [MLP 构建、运行与校验](tests/vcu128_cnpu_mlp/README.md)

```bash
"$cfos_python" host_mlp.py check build/cifar10-all build/cifar10-all/result.bin
```

## 常见故障怎么处理

| 现象 | 处理 |
| --- | --- |
| 导入提示 `ChipTop` 端口不一致 | 对照板级 wrapper 和 Config，确认是选错了 Config 还是确实需要升级板级接口。 |
| 烧写后 XDMA 节点没有恢复 | 先用 `"$pcie" status` 查看设备和驱动。按 PCIe 手册区分链路、枚举和驱动问题。 |
| CFOS 提示 `run N still pending` | 用 `status` 查看会话和 run ID，然后用 `collect` 继续等待当前结果。 |
| CFOS 报告 `START` 已被占用或会话已隔离 | 核对当前 bitstream 和 CFOS 状态。若 START 已由其他程序消耗，或实验留下了不安全的硬件状态，按板级流程恢复后重启 CFOS。 |
| MLP 报 `CNPU group timeout` | 查看 `cnpu_wait_cycles` 和组故障码。当前 ELF 的组内上限为 MNIST 2,000 万、CIFAR-10 1 亿 Rocket 周期。用 `make GROUP_TIMEOUT_CYCLES=...` 调整后需要重新构建对应 ELF。Host 的 `--timeout` 以秒计，控制 Host 等待结果的时间。 |
| MLP 样本数已跑满，但报告 `FAIL` | 再看 `logit_failures` 和 `significant_top1_failures`。任务组完成、分类一致和逐 logit 达标是三项独立的验收结果。 |

继续等待某次实验的例子如下。用本次 `status` 输出的 run ID 和 session ID 替换示例值。在回收结果前保持当前会话，并等这次任务结束后再提交新 ELF。

```bash
"$cfos_python" "$cfos/cfos.py" status
"$cfos_python" "$cfos/cfos.py" --timeout 120 collect 9 \
  --session 0x52208c4a76b19776 --output recovered.bin
```

## 实板验收记录

2026-12-02 在原 256 MiB HBM 窗口的 VCU128 SharedSPM 版上验证了 BRAM 启动、双 hart 的 A → B → A 换码，以及同一 CFOS 会话中的两个全量 MLP 实验。MLP 由一个 Rocket hart 协调两个 CNPU 核，每个模型都完成 **10,000 个样本、1,250 个任务组**。

| 模型 | 分类准确率 | 与参考 top-1 一致 | 逐 logit 校验 |
| --- | --- | --- | --- |
| MNIST | 98.22% | 10,000 / 10,000 | 100,000 个全部通过 |
| CIFAR-10 | 55.85% | 10,000 / 10,000 | 3 / 100,000 超出原阈值，已接受该偏差，校验器仍报告 `FAIL` |

参考文件是 PyTorch 导出的 FP16 softmax 前 logits。已接受的 CIFAR-10 超差位于样本 5444 的类别 1、7 和样本 9960 的类别 6。 [SimpleNNs 导出说明](../SimpleNNs/README.md)
