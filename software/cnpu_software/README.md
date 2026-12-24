# CNPU 推理软件

本目录包含模型编译、算子实现、程序打包和运行时。开发 CNPU 硬件模块时，请从 [CNPU 生成器](../../generators/cnpu/README.md) 和 [ISA](../../generators/cnpu/ISA.md) 入手。模块级测试可以独立运行，无需准备模型数据、启动常驻服务或连接 FPGA。

## 适用范围

- **硬件接口**由 CNPU 的 ISA 和[上下文寄存器](../../generators/cnpu/software/context-mmio.md)定义。核数、上下文数量和存储容量取决于具体的硬件实例。
- **目标导出**由 [Scala 入口](../../generators/chipyard/src/main/scala/config/CNPUSoftwareTarget.scala)选择实例。目前支持默认的 `VCU128QuadCNPUSharedSPMConfig` 和等价的 `QuadShapedCNPUConfig`。两者都是四核、双上下文。在其中分配部分核心时，物理目标保持不变。
- **离线编译**按参数判断适用性。[Target.from_record](offline/backend/target.py) 校验硬件描述、程序格式和指纹。编译及加载模型包时，`require_backend()` 检查传输宽度和 VPU 寄存器等要求。当前后端要求 DMA、VPU 和 SharedSPM 每拍 32 字节。读取目标成功只说明描述通过校验。
- **在线服务和板级回放**使用[四核运行时检查](online/host/wire.py)，在准备资产或回放前确认四核、双上下文及配套的 SharedSPM 参数。固定掩码和双路资源分配见[在线推理服务设计](docs/serve-system-design.md)。

## 目录结构

| 目录 | 职责 |
| --- | --- |
| `offline/` | 模型导入、共用算子、编译打包、校验和性能分析。 |
| `online/` | `rocket/` 为 Rocket 上的运行时、调度和设备驱动；`host/` 为 Host 侧打包、提交、参考实现与结果回收。 |
| `tests/` | 离线测试、运行时用例、固定样本 ID 和负载定义。 |

CNPU 的 ISA 和 MMIO 头文件在 [`generators/cnpu`](../../generators/cnpu)，实验 ELF 通过 [`software/cfos`](../cfos) 的 SDK 构建和运行。板级流程见 [Chipyard 到 VCU128 FPGA](../../CHIPYARD_TO_FPGA.md)。

## 开发准备

在已初始化 Conda 的 shell 中，从 Chipyard 根目录加载项目环境并运行：

```sh
source env.sh && source scripts/chipyard-build-resources.sh
make -C software/cnpu_software prepare
make -C software/cnpu_software check
```

`prepare` 检查 PointNet、MobileNetV2、ResNet50 和 ViT-B/16 的 SimpleNNs 导出清单是否可读，并创建本地的 `models/` 和 `runs/` 产物目录。数据默认来自 `~/proj/SimpleNNs/for_npu`，可通过 `CNPU_DATA_ROOT=/path/to/for_npu` 覆盖。`BUILD_DIR` 可覆盖默认的 `build/cnpu_software/`。

`check` 运行当前编译器、算子、SharedSPM 租约和 Rocket 调度回归。完整模型验收使用 `compile` 新编生成物，再用 `check-model` 校验。

## 产物约定

生成的模型包放在 `build/cnpu_software/models/<model>/`，其 `bundle.json` 记录源导出、编译目标和执行变体。实验 ELF 和调度性能表放在 `build/cnpu_software/`。每次板测的 `run.json`、结果和按需采集的 trace 放在 `build/cnpu_software/runs/<run-id>/`。

`make compile` 按源码依赖刷新 `target.json`。模型包需要匹配该目标和 SRAM 限额。此前的双核板测入口可在 Chipyard 提交 `09d7ffde` 的父提交查到，旧包须从原模型导出重编。SimpleNNs 导出清单的格式号独立校验。

指令编码、镜像头常量和上下文寄存器位于 [`cnpu-contract.properties`](../../generators/cnpu/src/main/resources/cnpu-contract.properties)。RTL 与 Python 读取同一份定义，C 头文件和 Host/Rocket 消息布局在打包时生成。改变接口编码或语义时，同步更新共享定义；内部实现优化不需要改指纹。Host 在调用 CFOS 前校验 ELF 与打包计划，Rocket 在写入 CNPU `START` 前校验硬件指纹。

## PointNet 离线编译

在 Chipyard Conda 环境中运行以下命令。离线验证使用 NumPy。

```sh
make -C software/cnpu_software target
make -C software/cnpu_software compile MODEL=pointnet
make -C software/cnpu_software check-model MODEL=pointnet SAMPLES="0 1234 2467"
```

`target` 按 `CNPU_CONFIG` 从 Scala 导出 `target.json`。缺少该文件或依赖的源码更新时，`compile`、`check-model` 和 `serve-app` 都会自动重新导出。

`compile` 读取现有两 T-Net FP16 导出，将 22 个内部 stage 编成四个执行段，每段覆盖 1–4 核与 0–4 MiB SharedSPM。

`check-model` 从磁盘读取产物，按模型包匹配的硬件目标与 SRAM 预算验证程序并执行指定样本。它用独立的 FP16 阶段参考比较两次 T-Net 变换和三次全局池化，并与导出的参考 logits 比较。验收要求有限结果、逐张量 MAE 不超过 0.01、最大绝对误差不超过 0.05，且 logits 的 Top-1 一致。解释器用于功能验证。

## MobileNetV2 离线编译

```sh
make -C software/cnpu_software compile MODEL=mobilenet_v2
make -C software/cnpu_software check-model MODEL=mobilenet_v2 SAMPLES="0 16 8067"
```

输入是 SimpleNNs 的 TorchVision MobileNetV2 1.0×224 折叠 FP16 导出。默认将 52 个内部 stage 编成四个执行段。第一个 stride-2 倒残差块的 expand 和 depthwise 通过私有 Scratchpad 中的 halo 带交接。末端 1×1 卷积和 ReLU6 直接接入 FP32 全局平均池化。两个融合段都保留原有的 FP16 舍入点。从 HBM 回读融合输出即可继续执行后续段。

离线验证对照 stem、首个 depthwise、第一个融合 expand/depthwise 的输出、首个残差、全局平均池化和 logits。首个残差的最大绝对误差上限为 0.25，MAE 上限为 0.01。其余检查点和最终 logits 的阈值与 PointNet 相同。可用 `FUSION=off` 关闭相邻层融合。


## ResNet50 和 ViT-B/16 离线编译

```sh
make -C software/cnpu_software compile MODEL=resnet50
make -C software/cnpu_software check-model MODEL=resnet50 SAMPLES="0 16 8067"
make -C software/cnpu_software compile MODEL=vit_b_16
make -C software/cnpu_software check-model MODEL=vit_b_16 SAMPLES="0 16 8067"
```

ResNet50 使用折叠 BN 的 TorchVision v1.5 导出。Host 每四个 FP16 RGB 像素打包为一个 DMA 拍。首层按每像素四个通道槽计算，首层和残差块的空间卷积均在私有 Scratchpad 中补零。步长为 2 的 1×1 捷径先采样输入像素，再跨输出通道块复用。普通空间卷积按输出通道分块保留权重，容量不足时按卷积核行装载，并在一组输出行上复用。卷积核行之间保留 FP32 累加值，最后一行完成后舍入到 FP16。检查点覆盖首层 ReLU、MaxPool 和全局平均池化。

ViT-B/16 使用 TorchVision `IMAGENET1K_V1` 导出，Host 将图像打包为 196 行 patch，每行按通道、高度、宽度排列。编译使用 CNPU 的行归一化和函数表指令，按 head 和 query 块执行注意力。默认将 MLP 扩维、GELU 和降维编译为一个内核。扩维可以分段加载权重，以便使用更宽的权重面板，同时在私有 Scratchpad 保留 FP32 累加值。扩维舍入为 FP16 后，激活块在私有 Scratchpad 内完成 GELU 并送入降维。编译器按估计搬运开销选择将降维的 FP32 部分和留在私有 Scratchpad，或写到 Shared SPM 和 HBM 工作区。降维末块才舍入到 FP16。MLP 的归一化输入和外置部分和支持按连续 token 行使用 Shared SPM 租约，超出租约的行走 HBM。检查点包括 patch 投影、位置编码、首个注意力及残差块，以及分类头所用 CLS token 的最终 LayerNorm。

两个模型的最终输出都与 SimpleNNs 的参考 logits 比较，要求 Top-1 一致、MAE 不超过 0.01、最大绝对误差不超过 0.05。可加 `CORE_COUNTS=4 SHARED_SPM_MIB=1` 检查四核和 1 MiB 租约。

## 软件 SRAM 限额

默认每核私有 Scratchpad 可用 **128 KiB**，整个应用可用 **1 MiB SharedSPM**。
租约档位为 **0、0.25、0.5、0.75、1 MiB**。所有租约从物理 SharedSPM 起点的
前 1 MiB 分配，硬件描述仍为每核 512 KiB 和全局 4 MiB。

在独立的 `BUILD_DIR` 下放置 `resources.json`，或在编译、验证、打包时传
`SRAM_LIMITS=/path/resources.json`。下例为默认配置，字段采用整数 byte。

    {
      "private_spad_bytes_per_core": 131072,
      "shared_spm_pool_bytes": 1048576,
      "shared_spm_lease_sizes_bytes": [0, 262144, 524288, 786432, 1048576]
    }

    make -C software/cnpu_software compile MODEL=pointnet
    make -C software/cnpu_software compile MODEL=mobilenet_v2
    make -C software/cnpu_software check-model MODEL=mobilenet_v2 CORE_COUNTS="1 2 3 4" SHARED_SPM_MIB="0 0.25 0.5 0.75 1"
    make -C software/cnpu_software serve-app

改变私有容量需要重新编译所选的模型包，再构建 CFOS ELF。编译器按限额选择
MatMul panel、卷积融合高度带与池化行块；低于实现最小工作集时报出所需容量。
Host 拒绝以不同 SRAM 配置编译的模型包组合。模型包、运行计划和测试归档均包含
SRAM 配置及其摘要。软件限制适用于通过该编译/打包流程提交的程序。

## 多核与 SharedSPM 模型包

当前使用单一模型包和程序镜像格式。`bundle.json` 的执行段声明一份 HBM 输入输出契约，按可用核数和 `shared_spm_lease_bytes` 找到变体。每个逻辑核角色记录绑定实例 ID。长段记录内部 stage、段末活跃张量和各变体的 SRAM 常驻张量。`images` 索引 `programs.bin` 中按字节去重的模板，`bindings` 关联模板和分组重定位索引。权重存于 `weights.bin`。需要不同地址补丁的逻辑核可复用同一模板，各自使用一个已装载实例。

`relocations.bin` 每条记录 16 B，小端 `<IHHQ`，字段依次为镜像内字节偏移、符号 ID、保留字段（0）和原始无符号加数。索引按生命周期和符号记录各组的字节偏移与条数。

| 生命周期 | 符号 ID | 写入字段 |
| --- | --- | --- |
| 装载期 | 0 `WEIGHTS`、2 `WORK` | u64 HBM 地址 |
| 请求期 | 1 `INPUT`、3 `OUTPUT` | u64 HBM 地址 |
| 运行期 | 4 `SHARED_BUS`、5 `SHARED_LOCAL`、6 `EVENT` | u64 总线地址、u32 SRAM 偏移、u16 Event ID |
| Llama 批次 | 7 `KV_APPEND`、8 `ROPE` | u64 HBM 地址，仅常驻 Llama 绑定 |

每次写入为 `符号绑定值 + 记录加数`。动态绑定值依次为租约基址、租约相对整块 SharedSPM 的偏移、镜像的事件编号基值（上下文运行时为 0）。绑定器只扫描变化的符号组，在已装载镜像上原地写入。镜像提交后到对应上下文 ACK 之前保持只读。同时在途的不同绑定使用独立实例。EVENT 字段可能位于非自然对齐的字节偏移，板端应逐字节写入或修改对齐指令字的相应位。

`SEGMENT_LAYOUT=resident` 是默认四段方案，按张量生命周期将可放下的段内激活分配到 SharedSPM。核 DMA 直接写入和读取这些激活。各 stage 间用本地及全局事件确保上一 stage 的访问完成后再复用地址。段间活跃张量和数值检查点使用 HBM。即使在 0 MiB 下，长段也会为跨核依赖预留事件。

`SEGMENT_LAYOUT=hbm` 保留四段切分并使用 HBM 存放所有段内张量，适合隔离 SRAM 常驻的收益。`SEGMENT_LAYOUT=short` 生成短段对照包（PointNet 22 段、MobileNetV2 52 段），保留原有 SharedSPM 输入环和 `REDUCTION=spatial` 备选归约。使用不同 `BUILD_DIR` 可以并排保留这些模型包。

`CORE_COUNTS` 与 `SHARED_SPM_MIB` 的笛卡尔积用于固定资源矩阵。`CORE_MASKS` 指定按段循环使用的物理核掩码。`SHARED_SPM_BASE` 指定固定租约起点，省略时使用硬件基址。`RESOURCE_SEQUENCE` 按段循环使用 `MASK:MIB:BASE[:EVENT_BASE]` 四元组，可同时改变核掩码、容量、基址和事件块起点。短段可以只使用所分配核的一部分。

解释器先审计两类 DMA 的展开范围和 32 B 对齐，再按独立执行段推进。每核拥有独立 Scratchpad，事件随对应上下文的段提交重置。`SEED` 控制执行流的顺序与 SharedSPM DMA 的模拟延迟。事件依赖检查能发现缺少同步的活槽覆盖和读取，即使某次模拟的执行顺序碰巧产生正确结果。

```sh
make -C software/cnpu_software compile MODEL=pointnet
make -C software/cnpu_software check-model MODEL=pointnet CORE_COUNTS="1 2 3 4" SHARED_SPM_MIB="0 0.25 0.5 0.75 1"
make -C software/cnpu_software check-model MODEL=mobilenet_v2 \
  RESOURCE_SEQUENCE="0xb:0.5:0x30010020:3 0x4:0.25:0x30080020:12 0xf:0.75:0x30020020:20" SEED=42
make -C software/cnpu_software check
```

## 三点对照

```sh
cd software/cnpu_software
python3 -B -m offline.analyze ../../build/cnpu_software/models/pointnet \
  --target ../../build/cnpu_software/target.json --resources 1:0 4:0 4:0.25 4:0.5 4:0.75 4:1 --segments amax feature_transform_fc3
python3 -B -m offline.analyze ../../build/cnpu_software/models/mobilenet_v2 \
  --target ../../build/cnpu_software/target.json --resources 1:0 4:0 4:0.25 4:0.5 4:0.75 4:1 --segments features_2_conv_1_2 adaptive_avg_pool2d classifier_1
```

分析器从绑定后的指令镜像统计 HBM 和 SharedSPM 读写字节、DMA 描述符、程序字节和全局同步指令。关键路径按指令权重和实际等待依赖计算。DMA 的权重是固定开销加行数和传输 beat 数，MXU 的权重按 K 块数估计，VPU 的权重按向量字节数估计。该估算假定不同执行流可并行，只计段内依赖。整模型累加各段关键路径，实板上的 HBM 争用、bank 冲突、取指和提交开销需实测。

## 算子实现

静态 MatMul 的权重按 8 个输出通道成组，每组内部以 K 为主序。四个连续 K 元素和八个输出通道共用一个对齐的 64 B B 端读拍。编译仍保留真实 K、原 FP32 累加顺序和 FP16 舍入。动态 `bmm` 继续使用原布局。

MobileNetV2 的 3×3 卷积用滚动行槽装载有效像素，展开与 depthwise 融合段跨空间带缓存仍需消费的展开行。片内 VPU 只为有效区域之外的 padding 初始化零值。编译器依据重复输入字节和算子形状选择 staging，小投影、残差 Add 和单行 FC 可在正容量配额下直接走 HBM。同一份模型包维持原有 HBM 段间契约，保留全部 20 档和跨核归约变体。

`offline.analyze` 另外统计 `zero_dma_bytes` 和 `zero_dma_descriptors`。这两个字段识别从 `weights.bin` 读取内容全为零的描述符，统计值为 DMA 请求有效载荷。

## MXU 与 Quad RTL 回归

当前 MXU 接受 `MXU_CFG` 和 `MXU_RUN`，支持 MatMul、3×3 卷积与 depthwise。扩张卷积融合将激活后的片内 halo 直接交给 depthwise；连续像素的 ReLU6 合并为更宽的 VPU 操作，并保留原来的 FP16 舍入点。分析器的 `mxu_run_macs` 不计硬件屏蔽的尾部，包含软件显式补齐的元素。

```sh
MAKEFLAGS='VK_PCH_I_FAST= VK_PCH_I_SLOW=' make -C sims/verilator launch-sbt SBT_COMMAND='cnpu/test'
make -C tests/vcu128_cnpu_mxu_run check
```

Quad smoke 通过 AXI 同时提交两个上下文，检查事件依赖、输出、填充值与两次 ACK。

### 可形变四核的软件回放

默认的板级配置 `VCU128QuadCNPUSharedSPMConfig` 与 Verilator 的
`QuadShapedCNPUConfig` 使用相同的可形变硬件和目标签名。默认构建产物写入
`build/cnpu_software`，显式选择 Verilator 配置名时写入其同名子目录。
旧版 4×8×4 硬件的程序包需重新编译后再用于新版 bitstream。

```bash
make -C software/cnpu_software compile CNPU_CONFIG=QuadShapedCNPUConfig MODEL=pointnet
make -C tests/vcu128_cnpu_mxu_run shaped-attention CONFIG=QuadShapedCNPUConfig \
  ATTENTION_PREFIX=255 ATTENTION_SHAPES=0
```

`ATTENTION_SHAPES=0/1/2/3` 分别选择固定 8×16、逐算子切形、固定 32×4
和固定 4×32。`ATTENTION_PREFETCH=0` 串行搬入各面板，
`ATTENTION_FUSE_DECODE=0` 分别处理同核的两个 KV 分组。
回放会读回全部 FP16 输出与独立的注意力参考值比较，同时检查任务完成和 ACK。
`ATTENTION_ROCKET=1` 使 Verilator 内的 Rocket 执行注意力程序生成器和提交逻辑，
并通过 `rdcycle` 输出生成、绑定及提交耗时。其 `ATTENTION_WARM_CACHE=1`
预装历史 K 面板，测量新 token 的 K 追加。该测试的边界是注意力子图，输入 Q/K/V 已备好。

### 模型形状对照与算子评测

新版目标上的 `MXU_SHAPES=fixed` 固定所有编译器生成的 MXU 指令为
8×16×1，`MXU_SHAPES=adaptive` 为每条指令在三档间选择。该变量也为
`serve-app` 同步选择 Rocket 注意力生成器的默认策略。两种策略共享 RTL，
板级配置的自适应资产输出到 `build/cnpu_software/adaptive`。自适应编译还会为
适合的算子调整分块和数据复用。可用 `offline.compile --no-shaped-pipeline` 关闭
可形变阵列的流水优化。

```bash
make -C software/cnpu_software compile CNPU_CONFIG=QuadShapedCNPUConfig \
  MODEL=mobilenet_v2 MXU_SHAPES=adaptive SRAM_LIMITS=/path/to/resources.json
make -C tests/vcu128_cnpu_mxu_run operator CONFIG=QuadShapedCNPUConfig \
  OP_MODEL=pointnet OP_NAME=relu_16 OP_CORES=1 OP_PRIVATE_KIB=128 OP_SHAPES=adaptive
```

`operator` 使用导出的权重和可复现的输入激活回放单个算子。可用
`OP_ROWS` 截取输出行，用 `OP_PIPELINE=0` 生成优化前对照。它验证输出
和 ACK，并将从 START 到 DONE 的实测周期、描述符流量和 Scratchpad 峰值
写入 trace 同目录下的 JSON。对标记了可预取权重的算子，`OP_SHARED_KIB=512`
可测量经 Shared SPM 环形缓冲中转的路径；默认直接搬入私有 Scratchpad。
`offline.analyze --all-segments` 可比对完整模型包。
用 `--resources 1:0 2:0.5 3:0.5 4:1` 选择核数和 Shared SPM 配额，编译时通过
资源配置文件改变每核私有 Scratchpad 上限。分析器按实际描述符统计流量。
`critical_path` 和各引擎的重叠周期是依赖模型的估计值。分析器分开统计矩阵与
向量计算、HBM 与 Shared SPM 路径、读入与写回。实测周期来自 Verilator。

已有模型包可用 `segment` 逐段回放。`ALL_SEGMENTS=1` 在同一次仿真中执行
整包，每段单独计 START 到 DONE 周期并校验 ACK，最终在同一块仿真内存中
校验输出。`SEGMENT_CORES`、`SEGMENT_SHARED_KIB`、`SEGMENT_SAMPLE` 分别选择
核数、共享配额和样本，`SEGMENT_INDEX` 默认从第 0 段开始。
此入口回放离线模型包，预装数据和指令镜像须落在仿真 HBM 的前 2 GiB。
`segment_trace.py --all-segments --separate` 可生成分别回放的模型段。
这一模式先在解释器里执行前缀，再为每个模型段保存自己的初始内存和参考
输出，便于并行定位问题。连续整包模式保留 RTL 生成的段间结果。
两种回放入口都可以设 `HBM_RATE=8000`，把仿真内存端口的读写总速率限制为
每个内存时钟 8 字节。设 `HBM_RATE=0` 时旁路限速器并保留计数。每段记录内存
控制器快照，包含读写字节以及读写分别受限的周期。限速单位是千分之一字节
每内存时钟。Scratchpad 容量由编译器预算和运行时租约控制。

```bash
make -C tests/vcu128_cnpu_mxu_run segment CONFIG=QuadShapedCNPUConfig \
  SEGMENT_MODEL=pointnet BUNDLE=/path/to/pointnet ALL_SEGMENTS=1 \
  SEGMENT_CORES=4 SEGMENT_SHARED_KIB=1024 SEGMENT_MAX_CYCLES=20000000
```

### MXU 形状离线筛选

在本目录执行以下示例。`--bundle LABEL=PATH` 接受含完整权重文件的离线模型包，可重复指定。
`--attention PREFIX:ROWS` 用主机 C 编译器调用实际 Rocket 注意力程序生成器，回放它生成的四核指令镜像。
模型包和注意力窗口分别计分。`--cores` 和 `--lease-mib` 只控制模型包变体。报告中的模型包关键路径沿用 `offline.analyze` 的 DMA/VPU 估价和事件依赖。

```sh
b=../../build/cnpu_software
python3 -B -m offline.mxu_sweep --jobs 4 --target "$b/target.json" \
  --bundle pointnet="$b/models/pointnet" \
  --bundle mobilenet="$b/models/mobilenet_v2" \
  --bundle resnet="$b/models/resnet50" --bundle vit="$b/models/vit_b_16" \
  --bundle llama-prefill="$b/llama/optimized/prefill" \
  --bundle llama-decode="$b/llama/optimized/decode" \
  --attention 31:1 --attention 127:1 --attention 1023:1 --attention 96:32 \
  --output "$b/analysis/mxu-shape-sweep.json"
```

报告记录逐分段、按调用次数加权的 RUN 周期，以及每种步长和对齐组合的 A/B/初值/C 拍数、发射步数、
周期下界和主要瓶颈。布局字段依次记录 A 的 M/K 步长、B 的 N/K 步长、C 行距、B 打包组距、
初值模式、初值行距、复用模式以及 A/B/C/初值的读写拍对齐偏移。
`fixed` 使用原程序和固定阵列，`tuned-base` 在同一阵列上为每条 RUN 搜索最佳遍历顺序，
其余方案再为每条 RUN 选择形状。`retention-control` 保持 4×8，只放宽 A 的行数据保留条件，
用于辨别阵列形变和供数改进各自的贡献。`-timing` 默认以全核时钟周期增加 3% 做统一敏感性分析。
`equivalent_time` 以基线时钟周期为单位，`mean_reduction` 对命令列出的每个工作负载等权计算。

算子实现可以把不同面板、分片、打包和步长方案生成的合法 RUN 交给
`offline.mxu_cost.estimate(run, shape, reuse, tune=True)`，再用同一输入和内存预算重放程序。
`tune=True` 只搜索 RUN 的 A/B 驻留和遍历顺序。改变面板导致的 DMA、部分和或重排开销由调用程序提供，
并随指令依赖一起计入。

绝对周期是以当前 RTL 微基准标定的静态估算。模型以请求宽度和响应开销估算供数，并以校准项近似 bank 争用。
共享供数档需要跨 K 步预取，使两个端口读取不同 bank。其周期数使用可交错读的假设，布线筛选时同时看
独立 B 口的宽档结果。FPGA 风险分按新增端口调度、数据选择和广播范围排序，以实际 Quad 布局布线作为时序与资源验收。

### MobileNetV2 长段回放

```sh
run="$PWD/build/cnpu_software/current-contract"
make -C software/cnpu_software compile MODEL=mobilenet_v2 BUILD_DIR="$run"
make -C tests/vcu128_cnpu_mxu_run segment BUILD="$run" SEED=42 \
  BUNDLE="$run/models/mobilenet_v2" REPLAY_LOG="$run/segment-seed42.log"
```

回放使用样本 0、四核、每核 128 KiB 私有 Scratchpad 软件预算、512 KiB SharedSPM 租约和 Quad AXI SRAM。计时从 START 写地址握手到首次 DONE 读响应。段后逐字节验证 `features_2_conv_2` 的全部 75,264 个 FP16 输出，并确认 ACK 返回 IDLE。硬件指纹在 START 前通过 AXI 核对。

既有固定种子对照结果记录在 `build/cnpu_software/mxu_run_v2/segment-summary-seed42.json`。此前的矩阵 `MXU_RUN` 路径融合为 3,584,151 周期；首次合入空间 MXU 后为 2,112,494 周期；合并 ReLU6 后为 1,322,749 周期；同一 MXU 的未融合包为 1,911,161 周期。当前代码仍可用 `FUSION=off` 生成未融合包，需用另一个 `BUILD_DIR` 保存。

接口收敛后，同条件下完整回放为 1,336,378 周期，比此前的融合基线多 13,629 周期（约 1.03%）。输出逐字节相同，ACK 通过。六组 MatMul 微基准的周期未变。

## Llama 离线验证

`llama-compile` 编译并审核完整预填充模型，`llama-validator` 校验真实权重单层，
`llama-dialogue` 在解释器中复现固定对话并保存逐轮 KV 进度。Quad 板上对话和
验收统一走 [常驻服务](#cnpu-常驻服务)。

`llama-compile` 的审计默认覆盖从一核到目标总核数以及预算内的各个租约档位，可用
`CORE_COUNTS` 和 `SHARED_SPM_MIB` 分别指定子集。`llama-validator` 使用全部核心和软件共享池的完整配额。
普通 `check-model` 仍默认使用一核、零共享租约。

编译窗口用 `--kv-window PREFIX TOKENS` 指定绝对前缀长度和本次追加长度。
用 `--kv-only` 生成只追加 KV 的窗口，省去末端 RMSNorm 和词表投影。
上下文支持 2,048 个 token。完整配置预留 64 MiB HBM 存放 FP16 K/V，每层 K/V
各有独立的分区。超过私有 SPM 可容纳的历史长度时，注意力分块读取历史，
同组 Q heads 和最多四个相邻查询共用每个 K/V 分块。每个查询按其有效因果前缀
归一化，并用 FP32 累积上下文。

线性层在两个私有 SPM 权重缓冲之间交替预取。能放下的输入在私有 SPM 中跨输出块常驻，
其余输入按 K 分块并在一个输出带内复用。每个权重块覆盖整个 token 窗口，
跨 K 分块的部分和保留为 FP32，最终再写出 FP16。
Shared SPM 配额较小时，编译器可只放入归一化和 SwiGLU 输出的前若干行。
当 gate 已驻留时，SwiGLU 可在 gate 的空间中写回，由下投影直接读取。

在 `software/cnpu_software` 下运行 `python3 -m offline.analyze`，传入模型包、
`--target` 和 `--resources 4:0 4:0.25 4:0.5 4:0.75 4:1`，可比较配额对流量的影响。
`load_mxu_overlap / mxu_time` 是同核 DMA 读与 MXU 计算的重叠占比，
由无争用的指令耗时模型计算。实板周期还会受 HBM 和 SPM 端口争用影响。

Verilator 复用相同场景配置来决定每轮的 token 数，在四核 RTL 上依次回放
KV 追加和分组注意力，逐字节检查缓存和末位置注意力输出。Make 入口在 Host
用真实首层权重计算 Q/K/V，再交给 RTL。去掉追踪脚本的 `--data` 可以使用
确定性 Q/K/V 张量覆盖同一条 RTL 路径。模型从输入到 logits 的数值覆盖由
`llama-validator` 和 `llama-dialogue` 提供。

```bash
make -C tests/vcu128_cnpu_mxu_run llama-cache \
  TARGET_JSON="$PWD/build/cnpu_software/target.json" \
  LLAMA_RESPONSES="$PWD/build/cnpu_software/llama/dialogue/dialogue.json"
```

传入 Validator 的对话输出后，Verilator 在其对应位置追加生成 token，
并逐一检查预填充与单 token 解码需要的注意力结果。

## CNPU 常驻服务

在 Chipyard 环境中构建 `make -C software/cnpu_software serve-app`。该入口从导出数据生成
模型资产目录和通用服务 ELF，启动文件位于 `build/cnpu_software/serve/online/`。
`make serve-pack` 单独构建资产，`make serve-elf` 单独构建程序。
Host 运行服务需要 Python 3.11 或更新版本、NumPy 和 CFOS 的 `pyelftools`，板端需要支持 console 的 CFOS。
从 `software/cnpu_software` 启动服务，其他终端使用同一目录或传入同一个绝对
`--socket` 路径。CLI 用该路径连接用户入口，并自动派生管理路径，例如
`cnpu-serve.sock` 对应 `cnpu-serve.admin.sock`。

```sh
python3 -B -m online.host.serve start --build ../../build/cnpu_software/serve \
  --data "$HOME/proj/SimpleNNs/for_npu" --config configs/serve-mixed.json
python3 -B -m online.host.serve infer pointnet 0
python3 -B -m online.host.serve infer mobilenet_v2 0
python3 -B -m online.host.serve infer resnet50 0
python3 -B -m online.host.serve infer vit_b_16 0
python3 -B -m online.host.serve status
python3 -B -m online.host.serve test
python3 -B -m online.host.serve status --test 5
python3 -B -m online.host.serve wait 5
python3 -B -m online.host.serve stop
```

`status` 的 `models` 字段列出服务已注册的模型。用 `test` 返回的 ID 替换示例中的数字。用户入口允许 `infer` 和 `chat`，其余服务命令（含 `reset`）
走管理入口。两个 Socket 默认限服务进程账户访问。`start --user-gid GID` 可将用户入口开放给指定
Unix 用户组，其所在目录也需允许该组访问。`start --input-timeout SECONDS` 设置输入期限，默认 30 秒。
输入以样本 ID 指定，默认在线按 FIFO 串行执行。省略测试参数时，运行 PointNet 与 MobileNetV2 的
`2:2` 场景以及配额匹配的独跑基线。
Host 按受理顺序转发请求和输入，以请求 ID 路由回复。Rocket 维护请求队列并决定
执行顺序、上下文、程序变体及租约。两个上下文共享一个请求入口。测试前的请求
全部结束后，Rocket 通知 Host 停止 HBM 传输并等待确认。测试期间查询使用最近的
Rocket 状态快照，计时结束后通过 CFOS 控制路径恢复传输。
`stop` 等待已受理任务结束，再让同一 CFOS 会话回到就绪状态。

### 管理窗口的独占测试

下列命令可在同一次 `start` 后连续提交。每次 `test` 返回 ID，`status` 显示已提交测试的状态，
`status --test ID` 查询单项状态和临时配置，`wait ID` 取得报告。服务保留最近 32 项已终结测试的状态和结果。
`cancel ID` 请求取消等待中的推理或测试。运行中的测试在安全边界排空后恢复在线配置，再返回取消结果。
`status` 的 `last_hbm` 显示最近一次有效测量及其来源测试 ID。指定 `--output DIR` 会保存 JSON 和视觉测试的逐场景 `hbm_scenarios.csv`，完整视觉矩阵另外保存双路和独跑 CSV 及聚合 JSON。

```sh
python3 -B -m online.host.serve test --models resnet50 --iterations 10
python3 -B -m online.host.serve test --models resnet50 vit_b_16 --core-ratio 1:3 --quota-kib 256 768
python3 -B -m online.host.serve test --models pointnet mobilenet_v2 --matrix --warmup 1 --iterations 10
python3 -B -m online.host.serve test --kind hbm --case saturated-read --rates off 6400 2560 off
python3 -B -m online.host.serve test --kind llama --scenario benchmarks/llama/fpga_dialogue.json
python3 -B -m online.host.serve wait 3 --output ../../build/cnpu_software/reports/static
```

视觉测试在一个计划内指定模型、`--samples MODEL=ID`、热身和最少推理数。双路默认按模型
注册顺序分配资源，`--core-masks` 可提交两个互斥掩码。矩阵在默认档位覆盖三个核比例和
六种配额组合，每个比例执行三种重复顺序，共 144 个场景（含匹配独跑）。用 `--core-ratio`
可只跑一个核比例。各场景由 Rocket
独立补单并记录共同稳态窗口，报告以同一次重复内的独跑为 Weighted Speedup 基线。
普通双路计划默认包含两路匹配独跑和一个双流场景。用 `--case pair` 只跑双流，或用
`--case solo_MODEL` 只跑指定模型的匹配独跑。单独运行双流时没有匹配独跑数据，报告不计算 Weighted Speedup。
`--plan FILE` 可用 JSON 保存同名 CLI 字段，字段中的连字符写为下划线，配额和限速用整数。

Llama 测试在独立 KV 工作区执行 JSON 的 `turns`。每轮支持 `user`、`max_new_tokens`、
`reset` 及 `logits`。可用 `expected` 校验生成 token、`prefix_after` 和 `kv_after`。
`logits` 回传本轮最后一个评分窗口的 FP16 logits。指定 `reference_logits` 可对照同一窗口的
FP16 参考文件，检查 Top-1、MAE 和最大误差。测试还校验追加前的 KV 前缀未被覆盖。

合成 HBM 测试按 [场景表](benchmarks/mem_bw/cases.json) 选择 `--case`，省略 `--rates`
时运行该场景的默认扫描。每个档位的总线周期、字节数、限速周期和负载校验分别记录。
视觉和 Llama 测试可通过 `--hbm-rate` 指定本次上限，省略时沿用在线限速。视觉测试可通过
`--sram-profile` 选择已装载档位，默认使用 `default`。测试退出后恢复原在线配置。

### 在线 HBM 带宽

管理 CLI 可用 `config set --hbm-rate 2560` 设置在线上限，用 `config set --hbm-rate off`
关闭限速。单位为 B/kcycle，即每千个内存总线周期的字节数。既有请求全部完成、
Rocket 写入并读回确认后，命令才返回生效版本。等待期间 `status` 显示原配置及待生效的变更。

`test --hbm-rate off` 可以仅为本次独占测试关闭限速；省略该参数时测试沿用
开始时的在线上限。测试结束后先恢复在线上限，再放行后续请求。视觉测试为每个场景
单独重设限速和计数，排空后锁存。场景 `hbm` 统计覆盖热身、稳态和排空，是受控内存端口
的读写合计；顶层 `hbm` 是各场景之和。它和只覆盖稳态的 `window_cycles` 及完成数
口径不同。Llama 测试继续报告整份计划的 HBM 统计。
每个测试的实际限速值见报告的 `hbm.rate`，恢复值见 `hbm.restored_rate`。
CFOS 退出日志里的 `cap` 字段显示启动 ELF 时传给 CFOS 的配置。

### 在线 SRAM 档位

资产目录提供 `default`（每核 128 KiB，SharedSPM 池 1 MiB）、
`shared-512k`（每核 128 KiB，池 512 KiB）和 `private-256k`（每核 256 KiB，
池 1 MiB）。此外，`configs/serve-vision-storage.json` 注册 `private-384k`（每核 384 KiB，零 SharedSPM），
作为全私有对照。`status` 列出已装载档位。`shared-512k` 复用默认包中兼容的变体；
两种扩大私有容量的档位按各自预算编译。

```sh
python3 -B -m online.host.serve config set --sram-profile shared-512k --hbm-rate 2560
python3 -B -m online.host.serve test --sram-profile private-256k --hbm-rate off
```

组合设置在前序完整请求结束后一次生效。只指定一个字段时沿用另一个字段。
测试结果的 `sram` 记录测试档位、软件限额和恢复档位；各场景仍记录实际租约。
测试结束后恢复在线 SRAM 和带宽配置，再放行后续请求。

用 `start --config configs/serve-vision-storage.json` 启动存储对照服务。四核全部参与时，
`default` 的每核 128 KiB 加 1 MiB 共享池，与 `private-384k` 的
每核 384 KiB 都是 **1.5 MiB 软件可用 SRAM**。以下用同样的两个核掩码和 HBM 上限只跑双流；
分别用 `wait ID --output DIR` 获取报告：

```sh
python3 -B -m online.host.serve test --models resnet50 vit_b_16 --core-ratio 2:2 \
  --sram-profile default --quota-kib 512 512 --hbm-rate 2560 --warmup 1 --iterations 2 --case pair
python3 -B -m online.host.serve test --models resnet50 vit_b_16 --core-ratio 2:2 \
  --sram-profile private-384k --quota-kib 0 0 --hbm-rate 2560 --warmup 1 --iterations 2 --case pair
```

### 混合对话服务与调度

默认启动清单 `configs/serve-mixed.json` 注册四个视觉模型和 Llama 3.2 1B。Host 的 Python 环境需提供
`transformers`，启动时用 `--checkpoint` 指定与导出一致的 tokenizer。
服务预装 1–32 token 的程序模板，支持每会话 1024 token 的上下文。Rocket 按实际输入长度
选择模板，超过 32 token 才分批预填充，只有最后一批计算词表分数。生成阶段仍逐 token
执行。预填充和生成都从会话的有效 KV 长度绑定 RoPE 位置和 KV 写入地址。
Rocket 每批生成一次注意力程序，各层复用并绑定自己的张量地址。注意力按至多 128 行的块
读取有效 K/V，尾块使用实际行数，softmax 覆盖整个有效范围。同组较早的查询只屏蔽组尾的未来位置。
`chat` 的 `rocket_cycles` 分别记录整轮、镜像复制及重定位、批次准备、CNPU 提交及等待的 Rocket 周期。
CLI 将文本编码为 token，并通过 Host 提交整轮请求。Rocket 从驻留嵌入表取数，
执行分窗和生成循环，并在整轮成功时提交 KV 位置。CLI 将返回的 token 解码成文字。

```sh
python3 -B -m online.host.serve chat --session 0 --max-tokens 4 'The capital of France is'
python3 -B -m online.host.serve reset 0
python3 -B -m online.host.serve config set --policy sjf
```

两个会话槽编号为 0 和 1，分别保留自己的 KV 状态。1024 token 的上下文预算包含历史、输入和
本轮生成上限。Llama 在线执行使用 `default` SRAM 档位，独占视觉测试仍可临时使用其他
已装载档位。SJF 在同一批次中选择预计耗时最短的请求，测试、配置变更和同一会话顺序
仍是派发约束。结果包含 Rocket 派发序号，以及从 Host 受理到收到结果的耗时。
视觉结果同时记录板端的启动和结束周期。

只注册视觉模型时，用同一 ELF 加载 `--config configs/serve-vision.json`。清单中的
`models` 数组决定注册集合。每项的 `id` 对应资产目录的模型，`profiles` 列出实际提供
程序的全局 SRAM 档位，`cost` 用于调度估价。Host 在启动时校验并装载资产到 HBM，
Rocket 按清单注册、确认就绪后才开放 CLI。Llama 的权重和窗口资产只在清单注册它时装载。
更改清单后重启服务进程即可，沿用当前 CFOS 会话。
在线切档要求全部注册模型都有对应程序，管理回包会列出缺少程序的模型。
独占测试只校验本次参加的模型。


### 在线视觉上下文

默认串行执行。启用双路后，两个上下文分别接收和完成请求。一路结束后立即回传，
并可在另一路仍运行时接新请求。两个上下文可以运行同一种视觉模型。各上下文
独立持有本次请求的输入、输出、工作区、可写程序镜像和资源租约。

```sh
python3 -B -m online.host.serve config set --policy sjf --vision-execution dual \
  --core-ratio 1:3 --shared-split-kib 256
python3 -B -m online.host.serve status
```

`--core-ratio` 提供 `1:3`、`2:2` 和 `3:1` 三种预设，默认 `2:2`。
也可用 `--core-masks 0x1 0x4` 提供任意一对合法、互斥的非空四核掩码，未分配的核可留空。
`--shared-split-kib` 为上下文 0 的 SharedSPM 配额，上下文 1 使用当前软件池的其余
容量。用 `equal` 恢复等分。配置在完整请求边界生效。FIFO/SJF 排在首位的请求
如果需要等待资源则继续排队，配额下没有可用在线变体时走原四核路径。Llama 和固定
测试在两个在线上下文排空后运行。测试结束后先恢复在线配置再派发。

`status` 显示在途请求 ID、上下文编号和当前资源设置。在线结果中的
`device_started_cycle` 与 `device_done_cycle` 是 Rocket 周期计数，可比较两个
上下文的真实执行时序。切换到本版本时，Host 和 Rocket ELF 应使用同一版本。

VCU128 视觉版实测覆盖了三种核配比预设、`1:1` 和 `1:2` 显式掩码、
对称及非对称 SharedSPM 划分和三个 SRAM 档位。
两个上下文都能在对侧忙时接入新请求、回传结果后再接下一条。同模型并发的 logits
与独跑结果逐字节一致，独占测试前后按请求边界交接。
混合版在同一服务中通过 SJF 双路、两侧补单、独占测试和 Llama 跨测试 KV 续接。

### 子图抢占与在线资源重分配

常驻服务使用 PointNet 3 段、MobileNetV2 4 段、ResNet50 6 段、ViT-B/16 24 段；
Llama 每批使用 32 段，需要词表分数时加一个完整的最终 RMSNorm 和词表投影子图。
Llama 注意力子图内部连续提交 Q/K/V 与 RoPE、动态注意力、输出投影与残差；只在残差写回之后交接。

```sh
python3 -B -m online.host.serve config set --policy preempt --vision-execution dual --core-ratio 2:2
python3 -B -m online.host.serve config rebalance --core-ratio 1:3 --shared-split-kib 256
```

`preempt` 允许更短的已就绪视觉请求在子图边界插入。暂停请求保留自己的 HBM 工作区和执行进度。
`config rebalance` 在两路已提交的视觉子图完成并释放租约后应用新的核掩码和共享内存配额，
未完成请求用匹配的变体从下一子图继续。全局 `config set` 与独占 `test` 仍等待前序完整请求结束。
Llama 在四核子图边界让出板卡，恢复时继续使用四核和原批次的有效 KV 范围。
推理回包可查看 `subgraph_transitions` 和 `core_masks_used`。视觉的 `longest_subgraph`
记录板端提交后到完成轮询的周期；Llama 的同名字段包含整个调度子图内的镜像绑定、
提交和等待（注意力子图包含三次硬件提交）。这两个耗时口径不能直接横向比较。

### 在线调度对照与请求回放

所有档位使用相同的离线模型资产。`config set --policy sjf --granularity request`
只重排就绪请求；`coarse` 允许视觉在每四个子图后、Llama 在每个预填充批次或解码步后让出；
`subgraph` 允许在每个安全子图边界让出。`fifo` 用于整请求对照；原 `--policy preempt`
仍默认采用 SJF 排序加子图抢占。`config rebalance --boundary request|subgraph`
独立选择双路视觉分配的生效边界，省略时使用 `subgraph`。

从本目录启动常驻服务，在没有其他客户端提交工作的情况下运行：

```sh
python3 -B -m online.host.serve_replay --trace benchmarks/scheduling/vision.json \
  --policy sjf --granularity coarse --rebalance-boundary fixed --output /tmp/vision-coarse.json
python3 -B -m online.host.serve_replay --trace benchmarks/scheduling/mixed.json \
  --policy sjf --granularity subgraph --output /tmp/mixed-subgraph.json
```

`fixed` 跳过轨迹里的资源变更；改用 `request` 或 `subgraph` 可回放同一条重分配命令。
回放先准备输入并重置轨迹使用的 Llama 会话，然后按 `at_ms` 独立发送请求。
报告给出发送与输入发送时刻、逐请求延迟、按模型完成数和吞吐，以及 Rocket 观察到的
就绪、首次派发、终结和暂停周期。就绪周期以 Rocket 轮询到输入为准；同步执行 Llama
子图期间到达的输入，要等 Rocket 回到服务循环才会被观察到。视觉回包同时记录首末租约及实际变更次数；
`last_yield_after_subgraph` 是最近一次让出前已完成的子图数，Llama 的 0 表示窗口边界。
可用 `--baseline REPORT.json` 对齐同一轨迹上的推理事件，报告每条请求的延迟比。
延迟和吞吐以本次短轨迹的实际完成为准，不适合作为尾延迟统计。
