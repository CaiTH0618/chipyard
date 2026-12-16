# CNPU 软件

本目录用于开发面向 `VCU128QuadCNPUSharedSPMConfig` 的 CNPU 推理软件。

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

`target` 从 Scala Quad Config 导出 `target.json`。缺少该文件或依赖的源码更新时，`compile`、`check-model` 和 `online-pack` 都会自动重新导出。

`compile` 读取现有两 T-Net FP16 导出，将 22 个内部 stage 编成四个执行段，每段覆盖 1–4 核与 0–4 MiB SharedSPM。

`check-model` 从磁盘读取产物，按 Quad 几何验证程序并执行指定样本。它用独立的 FP16 阶段参考比较两次 T-Net 变换和三次全局池化，并与导出的参考 logits 比较。验收要求有限结果、逐张量 MAE 不超过 0.01、最大绝对误差不超过 0.05，且 logits 的 Top-1 一致。解释器用于功能验证。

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
    make -C software/cnpu_software online-app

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

## Quad 静态并行实验

用 `ONLINE_PAIR` 从 `pointnet`、`mobilenet_v2`、`resnet50`、`vit_b_16` 中选两个不同的模型。默认使用 PointNet 和 MobileNetV2。每核私有 Scratchpad 为 128 KiB，软件 SharedSPM 池为 1 MiB。核数比例 `1:3`、`2:2`、`3:1` 分别使用掩码 `0x1/0xe`、`0x5/0xa`、`0xb/0x4`，每个比例覆盖 `(0,0)`、`(0,1)`、`(0.25,0.75)`、`(0.5,0.5)`、`(0.75,0.25)`、`(1,0)` MiB 六档 SharedSPM 配额。完整矩阵有 18 个双模型场景和 30 个配额匹配的独跑场景，资源在各场景内固定。

先重编两个模型包，再生成三个核比例、三个执行次序共九个批次。`SRAM_LIMITS` 应指向显式的 128 KiB/1 MiB 资源配置。

```sh
make -C software/cnpu_software compile MODEL=pointnet SRAM_LIMITS=/path/resources.json
make -C software/cnpu_software compile MODEL=mobilenet_v2 SRAM_LIMITS=/path/resources.json
make -C software/cnpu_software static-apps SRAM_LIMITS=/path/resources.json \
  ONLINE_PAIR="pointnet mobilenet_v2" ONLINE_SAMPLES="pointnet=0 mobilenet_v2=0"
```

模型槽位按模型注册表排列，顺序为 PointNet、MobileNetV2、ResNet50、ViT-B/16。调换输入顺序得到同一模型对。`1:3` 中第一个数字对应槽位 A。建议用 `MODEL=ID` 指定样本。原来的两个位置参数仍按命令中的模型顺序对应，省略时两个模型都用样本 0。

批次写到 `build/cnpu_software/static_partition/pairs/<pair-id>/<ratio>/repeat_<0..2>/`。每批包含 `target.json`、显式资源配置以及 `online/plan.json`、`online/app.elf` 和输入。每批有 6 个并行和 10 个独跑场景，三个重复依次循环移位六个并行场景的执行顺序。模型对目录中的 `manifest.json` 记录模型顺序和每批计划与 ELF 的摘要。显式设置 `STATIC_BUILD_DIR` 可指定批次所在的目录。

`ONLINE_CORE_RATIO=1:3 ONLINE_REPEAT=0` 可用 `online-app` 单独构建一批。省略核比例时构建完整的 48 场景矩阵。`ONLINE_WARMUP_ITERS` 和 `ONLINE_MIN_ITERS` 默认分别为 1 和 10。

板上已有与 `target.json` 指纹匹配的 Quad bitstream 时，按 [Chipyard 到 VCU128 FPGA](../../CHIPYARD_TO_FPGA.md#用-cfos-跑实验) 检查 CFOS 状态。在 Chipyard 环境中进入 `software/cnpu_software`，对每个批次执行以下命令；`--build` 指向批次目录而不是其 `online/` 子目录。`run --timeout` 默认等待 3,600 秒。

```sh
pair_root=../../build/cnpu_software/static_partition/pairs/pointnet__mobilenet_v2
python3 -B -m online.host --build "$pair_root/1_3/repeat_0" run --dry-run
python3 -B -m online.host --build "$pair_root/1_3/repeat_0" run --mem-bw-bytes-per-kcycle 2560
```

正式性能运行应使用完整数值验收。`run --report-only-accuracy` 仅用于诊断，它保留 Top-1、MAE、最大误差和独跑输出一致性结果，不作为正式通过依据。

Host 核对模型包摘要并生成资源变体和镜像流量表。Rocket 独立提交每个上下文的 Core 与可选 DMA 镜像，在对应上下文完成后立即推进其段游标。共同稳态窗口在两流各自达到一轮热身后开始，在两流都完成至少 10 轮完整推理后停止统计，随后排空已提交段。Rocket 校验窗口内每次推理的 logits 哈希，Host 检查逐字节一致性、Top-1 和浮点误差。

每次运行保存在对应批次的 `runs/<run-id>/`。`plan.json` 记录场景和镜像流量，`result.bin` 保存定长报告和最近完整输出，`cfos.log` 保存提交日志，`run.json` 汇总测量和数值验收。周期使用 Rocket `rdcycle`。稳态单轮周期由首末完整推理的完成时间差除以间隔轮数得到；Weighted Speedup 使用同次运行中物理掩码、配额、偏移和事件基址均匹配的独跑基线。

九个批次各完成一次后，将每批一个通过验收的运行目录传给汇总命令。下例适用于每批目录只有一个运行记录的情况。

```sh
python3 -B -m online.host summarize \
  "$pair_root"/{1_3,2_2,3_1}/repeat_{0,1,2}/runs/* \
  --campaign "$pair_root/campaigns/20261211-bw-2560"
```

`--campaign` 在指定目录保存 `runs.txt` 和 `summary/`，也可用 `--output` 直接指定汇总目录。汇总要求三种核比例和重复 0、1、2 全部存在，且目标、模型顺序、样本、输入、SRAM 配置和带宽档位一致。不同带宽档位可以复用同一套批次，并各自保存在不同的实验目录。

汇总包括 18 行 `pair_results.csv`、30 行 `solo_results.csv`、`traffic.csv`、逐次 `raw_results.json` 和 `summary.json`。双模型报告用 `model_a`、`model_b` 标明模型 ID，并用同样前缀标明各自的配额和延迟。旧板测目录可直接汇总。依赖 PointNet 和 MobileNetV2 旧列名的脚本可以加 `--legacy-columns` 生成原格式。

先在每次运行内计算两模型相对同核比例 `(0,0)` 的吞吐倍率、等权平均收益、双流总吞吐和 Weighted Speedup，再报告中位数与范围。最优划分按等权平均收益的中位数选择。范围重叠或三次配对差值方向不一致时标为未观察到稳定优势。设备周期跨上下文相加，可大于窗口墙钟周期。

## MXU 与 Quad RTL 回归

当前 MXU 接受 `MXU_CFG` 和 `MXU_RUN`，支持 MatMul、3×3 卷积与 depthwise。扩张卷积融合将激活后的片内 halo 直接交给 depthwise；连续像素的 ReLU6 合并为更宽的 VPU 操作，并保留原来的 FP16 舍入点。分析器的 `mxu_run_macs` 不计硬件屏蔽的尾部，包含软件显式补齐的元素。

```sh
MAKEFLAGS='VK_PCH_I_FAST= VK_PCH_I_SLOW=' make -C sims/verilator launch-sbt SBT_COMMAND='cnpu/test'
make -C tests/vcu128_cnpu_mxu_run check
```

Quad smoke 通过 AXI 同时提交两个上下文，检查事件依赖、输出、填充值与两次 ACK。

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

## Llama 3.2 1B 单模型

Llama 使用经校验的 Base 交接包，默认从 `CNPU_DATA_ROOT/llama_3_2_1b` 读取。
每核使用 128 KiB 私有 SPM。默认预填充包覆盖 1–4 核与
0、0.25、0.5、0.75、1 MiB Shared SPM 的组合。脚本对话使用四核和 1 MiB。
在已加载项目环境的仓库根目录运行下列命令。

```bash
limits="$PWD/build/cnpu_software/resources.json"
make -C software/cnpu_software llama-compile llama-validator SRAM_LIMITS="$limits"
make -C software/cnpu_software llama-dialogue SRAM_LIMITS="$limits"
make -C software/cnpu_software llama-scripted-app SRAM_LIMITS="$limits"
```

- `llama-compile` 编译完整 16 层的 32-token 初始窗口，并静态审计各资源配置的指令和地址。
  模型包在 `build/cnpu_software/models/llama_3_2_1b/`。可用
  `online-app ONLINE_SOLO=llama_3_2_1b` 构建只跑预填充的 CFOS 应用。
- `llama-validator` 执行第 0 层、最终 RMSNorm 和完整的 128,256 词表投影。
  它与单层独立参考值比对，不拿 16 层 logits 验收单层。
- `llama-dialogue` 在同一个 Validator 会话中运行
  `benchmarks/llama/dialogue.json`，每次生成 logits 时与从头执行的单层参考比较。
  `LLAMA_SCENARIO` 可指定另一份配置。目录 `build/cnpu_software/llama/dialogue/`
  保存输出文本和每轮前后的缓存长度。
- `llama-scripted-app` 将同一配置编译成完整 16 层的分步窗口。以
  Transformers FP32 参考预先建立 token 路径。Rocket 在一次 CFOS 运行中保留
  KV cache。超过 32 token 的用户输入分窗追加，只有最后一个输入窗口计算 logits。
  生成 logits 的窗口比较实际和预设 Top-1，偏离时停止。每个窗口仍占一个 32 位
  输出槽，中间输入窗口填 `0xffffffff`。该应用用于可重现的脚本回放。

脚本应用的 ELF、输入和计划位于 `build/cnpu_software/llama/scripted/`。
通过 CFOS 的 `run --dry-run` 检查装载布局时，传入该目录的 `app.elf`
和 `input.bin`，使用 `--harts 1`，并将 `plan.json` 中的 `output_bytes`
传给 `--output-bytes`。

### 四核 FPGA 验收

按 [上板流程](../../CHIPYARD_TO_FPGA.md#用-cfos-跑实验) 确认 8 GiB HBM
和 CFOS `READY`。下面的场景覆盖跨 32-token 分窗、两轮各三步单 token 追加。
诊断 ELF 回传每个评分窗口的 FP16 logits、Rocket 周期和已提交的 KV 长度，
并在每个窗口前后对 16 层已提交的 K/V 行计算校验值。

```bash
root="$PWD"
build="$root/build/cnpu_software"
fpga="$build/llama/fpga/diagnostics"
cfos="$root/software/cfos"
scenario=benchmarks/llama/fpga_dialogue.json

make -C software/cnpu_software llama-scripted-app LLAMA_SCENARIO="$scenario" \
  LLAMA_DIAGNOSTICS=1 LLAMA_SCRIPT_BUILD="$fpga" SRAM_LIMITS="$build/resources.json"
output_bytes=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["output_bytes"])' "$fpga/plan.json")
run_args=(run "$fpga/app.elf" --harts 1 --input "$fpga/input.bin" --output-bytes "$output_bytes")
"$cfos/.venv/bin/python" "$cfos/cfos.py" "${run_args[@]}" --dry-run &&
  "$cfos/.venv/bin/python" "$cfos/cfos.py" --timeout 300 "${run_args[@]}" --output "$fpga/board.bin"

cd "$root/software/cnpu_software"
llama_python="$HOME/proj/SimpleNNs/.venv/bin/python"
report_args=(--scenario "$scenario" --build "$fpga"
  --data "${CNPU_DATA_ROOT:-$HOME/proj/SimpleNNs/for_npu}/llama_3_2_1b"
  --checkpoint "$HOME/proj/SimpleNNs/checkpoints/llama_3_2_1b")
HF_HUB_OFFLINE=1 "$llama_python" -B -m online.host.llama_report interpret "${report_args[@]}" \
  --target "$build/target.json" --limits "$build/resources.json"
HF_HUB_OFFLINE=1 "$llama_python" -B -m online.host.llama_report compare "${report_args[@]}"
```

`board_report.json` 保存从板端 token 解码的文字、KV 校验和两套数值比较。
`interpreter.json` 记录解释执行使用的常驻权重、逐窗口程序和常量大小、编译耗时，
以及重置有效 KV 长度后的首次应答复现。常驻权重窗口在解释器内验证，
FPGA 当前使用上面的脚本回放 ELF。

现有 CFOS 会话中的 XDMA 双向 HBM 通信可单独检查。探针在一次实验内发送
四个带序号的请求并检查 Rocket 回包。以下命令在仓库根目录运行。

```bash
probe="$PWD/build/cnpu_software/llama/fpga/probe"
mkdir -p "$probe"
make -C software/cfos app BUILD="$probe/sdk" APP_ELF="$probe/probe.elf" \
  APP_SRCS="$PWD/software/cnpu_software/benchmarks/llama/xdma_probe.c" &&
software/cfos/.venv/bin/python -B software/cnpu_software/benchmarks/llama/xdma_probe.py "$probe/probe.elf"
```

### 实时对话应用

`make llama-chat-app` 构建交互 ELF 及权重布局清单。默认目录为
`build/cnpu_software/llama/interactive/`，可用 `LLAMA_CHAT_BUILD` 指定。
该应用使用 CFOS console 协议，在一次运行中保留完整 16 层的权重与 HBM KV cache。
Host 负责分词、按需编译窗口和文字解码。窗口包上传去重后的指令模板和重定位，
Rocket 为四个核准备独立的绑定实例。终端和 JSON 输入都按原文编码，
保留空格和标点。终端按 Enter 提交文本，首轮或重置后只加一次 BOS token。
可用 `--trace-input` 查看送入模型的原文、token ID 和追加前的 KV 长度。

- 传入 `--scenario` 从 JSON 读取用户文字，后续 token 由应用返回值决定。
- 省略 `--scenario` 从终端逐轮接收输入，`/reset` 将有效 KV 长度归零，
  `/exit` 或终端 EOF 结束会话。
- 上面的 `llama-scripted-app` 仍提供按固定参考 token 路径进行的独立数值回放。

在与 tokenizer 相同的 Python 环境中提供 CFOS 的 `pyelftools` 依赖。
以下命令供板卡和新版 CFOS 已就绪时使用。离线可对交互 ELF 执行
`cfos.py console app.elf --buffer-bytes 1048576 --dry-run`。

```bash
root="$PWD"
build="$root/build/cnpu_software"
cd "$root/software/cnpu_software"
HF_HUB_OFFLINE=1 "$HOME/proj/SimpleNNs/.venv/bin/python" -B -m online.host.llama_chat chat \
  --data "${CNPU_DATA_ROOT:-$HOME/proj/SimpleNNs/for_npu}/llama_3_2_1b" \
  --checkpoint "$HOME/proj/SimpleNNs/checkpoints/llama_3_2_1b" \
  --target "$build/target.json" --limits "$build/resources.json" \
  --build "$build/llama/interactive"
```

交互完成后，`chat_report.json` 保存实际文本、每窗 KV 位置、程序准备耗时、
交换耗时和 Rocket 周期。QEMU 通道测试用真实 Rocket 应用和 Llama 窗口，
以模拟 CNPU 完成状态测试 JSON 和终端路径。模型数值由离线解释器独立验证。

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
四个视觉模型的服务模型包，产物位于 `build/cnpu_software/serve/online/`。
Host Python 需要 NumPy 和 CFOS 的 `pyelftools`，板端需要支持 console 的 CFOS。
从 `software/cnpu_software` 启动服务，其他终端使用同一目录或传入同一个绝对
`--socket` 路径。

```sh
python3 -B -m online.host.serve start --build ../../build/cnpu_software/serve \
  --data "$HOME/proj/SimpleNNs/for_npu"
python3 -B -m online.host.serve infer pointnet 0
python3 -B -m online.host.serve infer mobilenet_v2 0
python3 -B -m online.host.serve infer resnet50 0
python3 -B -m online.host.serve infer vit_b_16 0
python3 -B -m online.host.serve status
python3 -B -m online.host.serve test
python3 -B -m online.host.serve wait 3
python3 -B -m online.host.serve stop
```

`status` 的 `models` 字段列出服务已注册的模型。用 `test` 返回的 ID 替换 `wait` 示例中的数字。首版 CLI 由同一个受信任的 Unix
用户操作。输入以样本 ID 指定，默认在线按 FIFO 串行执行。固定测试包含一组
`2:2`、各 512 KiB SharedSPM 的双模型场景，以及两个配额匹配的独跑场景。
Host 按受理顺序转发请求和输入，以请求 ID 路由回复。Rocket 维护请求队列并决定
执行顺序、上下文、程序变体及租约。两个上下文共享一个请求入口。测试前的请求
全部结束后，Rocket 通知 Host 停止 HBM 传输并等待确认。测试期间查询使用最近的
Rocket 状态快照，计时结束后通过 CFOS 控制路径恢复传输。
`stop` 等待已受理任务结束，再让同一 CFOS 会话回到就绪状态。

### 在线 HBM 带宽

管理 CLI 可用 `config set --hbm-rate 2560` 设置在线上限，用 `config set --hbm-rate off`
关闭限速。单位为 B/kcycle，即每千个内存总线周期的字节数。既有请求全部完成、
Rocket 写入并读回确认后，命令才返回生效版本。等待期间 `status` 显示原配置及待生效的变更。

`test --hbm-rate off` 可以仅为本次独占测试关闭限速；省略该参数时测试沿用
开始时的在线上限。测试结束后先恢复在线上限，再放行后续请求。报告中的 `hbm`
统计覆盖整份实验计划，包含热身和排空；旧场景的稳态统计口径照常使用。
每个测试的实际限速值见报告的 `hbm.rate`，恢复值见 `hbm.restored_rate`。
CFOS 退出日志里的 `cap` 字段显示启动 ELF 时传给 CFOS 的配置。

### 在线 SRAM 档位

`serve-app` 在同一个 ELF 中预装 `default`（每核 128 KiB，SharedSPM 池 1 MiB）、
`shared-512k`（每核 128 KiB，池 512 KiB）和 `private-256k`（每核 256 KiB，
池 1 MiB）。`status` 列出已装载的档位。构建时从模型导出数据编译 256 KiB 变体，
并复用默认模型包中的 SharedSPM 变体。

```sh
python3 -B -m online.host.serve config set --sram-profile shared-512k --hbm-rate 2560
python3 -B -m online.host.serve test --sram-profile private-256k --hbm-rate off
```

组合设置在前序完整请求结束后一次生效。只指定一个字段时沿用另一个字段。
测试结果的 `sram` 记录测试档位、软件限额和恢复档位；各场景仍记录实际租约。
测试结束后恢复在线 SRAM 和带宽配置，再放行后续请求。

### 混合对话服务与调度

`serve-app` 同时装载四个视觉模型和 Llama 3.2 1B。Host 的 Python 环境需提供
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

仅部署视觉模型时，可以用 `make serve-app SERVE_LLAMA=0` 构建。该构建保留三个
在线 SRAM 档位，也可以切换 FIFO/SJF。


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
