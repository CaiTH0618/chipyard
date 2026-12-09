# CNPUSoftware 1.0

本目录用于开发面向 `VCU128QuadCNPUSharedSPMConfig` 的 CNPU 推理软件。

| 目录 | 职责 |
| --- | --- |
| `offline/` | 模型导入、共用算子、编译打包、校验和性能分析。 |
| `online/` | `rocket/` 为 Rocket 上的运行时、调度和设备驱动；`host/` 为 Host 侧打包、提交、参考实现与结果回收。 |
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

`check` 运行 Quad PointNet 和 MobileNetV2 用例以及现有共用算子、ResNet50 和 ViT-B/16 的 Python 离线回归。这些回归可以在没有板卡的机器上运行。完整程序包检查需要相应的旧版 v2 程序包，可以通过 `CNPU_TEST_BUNDLES` 指定包含各模型目录的根路径。缺少程序包时，测试会报告对应检查被跳过。

## 产物约定

生成的模型包放在 `build/cnpu_software/models/<model>/`，其 `bundle.json` 记录源导出、编译目标和执行变体。实验 ELF 和调度性能表放在 `build/cnpu_software/`。每次板测的 `run.json`、结果和按需采集的 trace 放在 `build/cnpu_software/runs/<run-id>/`。

旧版模型编译器和板端执行器继续通过各自的 `tests/vcu128_cnpu_*` 目录使用。

## PointNet 离线编译

在 Chipyard Conda 环境中运行以下命令。离线验证使用 NumPy。

```sh
make -C software/cnpu_software target
make -C software/cnpu_software compile MODEL=pointnet
make -C software/cnpu_software check-model MODEL=pointnet SAMPLES="0 1234 2467"
```

`target` 从 Scala Quad Config 导出 `target.json`。首次编译时若缺少该文件，`compile` 会自动导出。Quad Config 或目标描述字段更新后重新运行 `target`。

`compile` 读取现有两 T-Net FP16 导出，生成 22 个 HBM 直搬执行段，每段覆盖 1–4 核。

`check-model` 从磁盘读取产物，按 Quad 几何验证程序并执行指定样本。它用独立的 FP16 阶段参考比较两次 T-Net 变换和三次全局池化，并与导出的参考 logits 比较。验收要求有限结果、逐张量 MAE 不超过 0.01、最大绝对误差不超过 0.05，且 logits 的 Top-1 一致。解释器用于功能验证。

## MobileNetV2 离线编译

```sh
make -C software/cnpu_software compile MODEL=mobilenet_v2
make -C software/cnpu_software check-model MODEL=mobilenet_v2 SAMPLES="0 16 8067"
```

输入是 SimpleNNs 的 TorchVision MobileNetV2 1.0×224 折叠 FP16 导出。默认生成 52 个执行段。第一个 stride-2 倒残差块的 expand 和 depthwise 通过私有 Scratchpad 中的 halo 带交接。末端 1×1 卷积和 ReLU6 直接接入 FP32 全局平均池化。两个融合段都保留原有的 FP16 舍入点。从 HBM 回读融合输出即可继续执行后续段。

离线验证对照 stem、首个 depthwise、第一个融合 expand/depthwise 的输出、首个残差、全局平均池化和 logits。首个残差的最大绝对误差上限为 0.25，MAE 上限为 0.01。其余检查点和最终 logits 的阈值与 PointNet 相同。可用 `FUSION=off` 编译 54 段的对照包。


## 多核与 SharedSPM 模型包

模型包格式版本 3，程序镜像仍使用 CNPU ISA v2。`bundle.json` 的执行段声明一份 HBM 输入输出契约，按可用核数和 `shared_spm_mib` 找到变体。每个逻辑核角色记录输出矩形和绑定实例 ID。`images` 索引 `programs.bin` 中按字节去重的模板，`bindings` 关联模板和分组重定位索引。权重存于 `weights.bin`。需要不同地址补丁的逻辑核可复用同一模板，各自使用一个已装载实例。

`relocations.bin` 每条记录 16 B，小端 `<IHHQ`，字段依次为镜像内字节偏移、符号 ID、保留字段（0）和原始无符号加数。索引按生命周期和符号记录各组的字节偏移与条数。

| 生命周期 | 符号 ID | 写入字段 |
| --- | --- | --- |
| 装载期 | 0 `WEIGHTS`、2 `WORK` | u64 HBM 地址 |
| 请求期 | 1 `INPUT`、3 `OUTPUT` | u64 HBM 地址 |
| 运行期 | 4 `SHARED_BUS`、5 `SHARED_LOCAL`、6 `EVENT` | u64 总线地址、u32 SRAM 偏移、u16 Event ID |

每次写入为 `符号绑定值 + 记录加数`。动态绑定值依次为租约基址、租约相对整块 SharedSPM 的偏移、组内事件块起始 ID。绑定器只扫描变化的符号组，在已装载镜像上原地写入。镜像提交后到组排空之前保持只读。同时在途的不同绑定使用独立实例。EVENT 字段可能位于非自然对齐的字节偏移，板端应逐字节写入或修改对齐指令字的相应位。

`0 MiB` 变体直搬 HBM。1–4 MiB 按预算选择 SharedSPM 双槽的装载批次和常驻输入片，生成相同镜像和绑定的档位共用索引。变体记录峰值 `shared_spm_bytes`、`resident_bytes`、`input_ring_depth`、`shared_binding`、`event_count` 和 `dma_required=1`。复用的输入可从 HBM 装入常驻区一次，单独发布就绪事件。输入环等槽的上一轮读者全部释放后再覆盖。各核在私有 Scratchpad 中分别为输入和输出使用双槽，以 MXU 或 VPU 的消费完成释放输入，以 DMA ST 完成释放输出。默认模型方案直接回写 HBM，SharedSPM 输出环可通过 `stage_io` 组装，使用独立槽位和 `out_ready/out_free`。

`REDUCTION=spatial` 启用正容量、多核配置中的备选归约。PointNet 沿点拆分 Max，由指定核合并各核的 FP16 部分结果。MobileNetV2 沿空间拆分池化，部分和在 SharedSPM 中以 FP32 保存，由指定核按逻辑核顺序合并并统一除以总像素数。

`CORE_COUNTS` 与 `SHARED_SPM_MIB` 的笛卡尔积用于固定资源矩阵。`CORE_MASKS` 指定按段循环使用的物理核掩码。`SHARED_SPM_BASE` 指定固定租约起点，省略时使用硬件基址。`RESOURCE_SEQUENCE` 按段循环使用 `MASK:MIB:BASE[:EVENT_BASE]` 四元组，可同时改变核掩码、容量、基址和事件块起点。短段可以只使用所分配核的一部分。

解释器先审计两类 DMA 的展开范围和 32 B 对齐，再按组执行。每核拥有独立 Scratchpad，全局事件随组重置。`SEED` 控制执行流的顺序与 SharedSPM DMA 的模拟延迟。事件依赖检查能发现缺少同步的活槽覆盖和读取，即使某次模拟的执行顺序碰巧产生正确结果。

```sh
make -C software/cnpu_software compile MODEL=pointnet
make -C software/cnpu_software check-model MODEL=pointnet CORE_COUNTS="1 2 3 4" SHARED_SPM_MIB="0 1 2 3 4"
make -C software/cnpu_software check-model MODEL=mobilenet_v2 \
  RESOURCE_SEQUENCE="0xb:2:0x30010020:3 0x4:1:0x30180020:12 0xf:3:0x30020020:20" SEED=42
make -C software/cnpu_software check
```

## 三点对照

```sh
cd software/cnpu_software
python3 -B -m offline.analyze ../../build/cnpu_software/models/pointnet \
  --resources 1:0 4:0 4:1 4:2 4:3 4:4 --segments amax feature_transform_fc3
python3 -B -m offline.analyze ../../build/cnpu_software/models/mobilenet_v2 \
  --resources 1:0 4:0 4:1 4:2 4:3 4:4 --segments features_2_conv_1_2 adaptive_avg_pool2d classifier_1
```

分析器从绑定后的指令镜像统计 HBM 和 SharedSPM 读写字节、DMA 描述符、程序字节和全局同步指令。关键路径按指令权重和实际等待依赖计算。DMA 的权重是固定开销加行数和传输 beat 数，MXU 的权重按 K 块数估计，VPU 的权重按向量字节数估计。该估算假定不同执行流可并行，只计段内依赖。整模型累加各段关键路径，实板上的 HBM 争用、bank 冲突、取指和提交开销需实测。

## Phase 2 算子优化

静态 MatMul 的权重按 8 个输出通道成组，每组内部以 K 为主序。四个连续 K 元素和八个输出通道共用一个对齐的 64 B B 端读拍。编译仍保留真实 K、原 FP32 累加顺序和 FP16 舍入。动态 `bmm` 继续使用原布局。

MobileNetV2 的 3×3 卷积用滚动行槽装载有效像素，展开与 depthwise 融合段跨空间带缓存仍需消费的展开行。片内 VPU 只为有效区域之外的 padding 初始化零值。编译器依据重复输入字节和算子形状选择 staging，小投影、残差 Add 和单行 FC 可在正容量配额下直接走 HBM。同一份模型包维持原有 HBM 段间契约，保留全部 20 档和跨核归约变体。

`offline.analyze` 另外统计 `zero_dma_bytes` 和 `zero_dma_descriptors`。这两个字段识别从 `weights.bin` 读取内容全为零的描述符，统计值为 DMA 请求有效载荷。

## Quad 实板运行

在 Chipyard 环境中，从仓库根目录构建 CFOS 实验 ELF。两个模型包默认从 `build/cnpu_software/models/` 读取。

```sh
make -C software/cnpu_software online-app ONLINE_SAMPLES="0 0"
```

`ONLINE_SAMPLES` 依次为 PointNet 和 MobileNetV2 的样本 ID。`ONLINE_CASES="pair_2_2"` 可选取场景，Host 会同时加入配额匹配的独跑场景。`ONLINE_WARMUP_ITERS` 和 `ONLINE_MIN_ITERS` 默认分别为 1 和 10，对应 `pack --warmup-iters` 和 `pack --min-iters`。含资源切换的测量至少需要 2 轮。默认实验覆盖两模型的 `(1,0)/(4,0)/(4,2)/(2,2)` 独跑、双模型的 `0+0/2+0/2+2/1+3/3+1` MiB 分区、一次中途资源切换，以及各配额对应的独跑基线。

板上已有 Quad bitstream 时，先按 [Chipyard 到 VCU128 FPGA](../../CHIPYARD_TO_FPGA.md#用-cfos-跑实验) 检查 CFOS 状态。若状态为 `READY`，直接复用当前会话。若尚未启动，先 boot CFOS。在 Chipyard 环境中进入 `software/cnpu_software` 提交实验。`run --timeout` 默认等待 3,600 秒。

```sh
python3 -B -m online.host run --dry-run
python3 -B -m online.host run
```

Host 核对 Bundle 摘要，按模型及核数、SharedSPM 容量配置生成段表。PointNet 每种配置 22 段，MobileNetV2 每种配置 52 段。场景描述符引用配置，并指定物理核掩码、租约、事件段、迭代阈值和可选的切换配置。Rocket 在装载期绑定权重和工作区，提交前按需原地重定位。两条 SharedSPM DMA 流同组时，Rocket 合并它们的程序镜像。

每个活跃流拥有独立段游标，跑完末段就在下一组从第零段继续。所有活跃流达到热身轮次后开始计时，直到所有流完成至少指定轮次。跨入窗口的半轮和结束时的半轮均不计作完整推理，实际提交的组和段仍计入窗口成本。资源切换在所有流达到切换轮次阈值后的第一个组边界发生，保持各流游标，单独记录切换首组开销，并保证切换后的完整轮次。Rocket 在每次回绕时将本轮 logits 的 64 位哈希与该场景首轮比对，同时保存最近完整一轮的 logits。Host 检查浮点误差、Top-1 和与独跑 logits 的逐字节一致性。

结果保存在 `build/cnpu_software/runs/<run-id>/`。 `plan.json` 记录场景配置，`result.bin` 保存每场景定长报告和各模型最近完整输出，`cfos.log` 保存提交日志，`run.json` 汇总测量和数值验收。周期使用 Rocket `rdcycle`。稳态单轮周期由首末完整推理的完成时间差除以间隔轮数得到。双模型 Weighted Speedup 是两模型各自的独跑单轮周期与同组单轮周期之比的和。切换场景按阶段使用各自配额匹配的独跑基线。
