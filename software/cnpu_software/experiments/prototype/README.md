# 四核 CNPU 原型验证计划与交接

从 Chipyard 根目录加载 ~/miniforge3/etc/profile.d/conda.sh、env.sh 和 scripts/chipyard-build-resources.sh。
板级操作见 CHIPYARD_TO_FPGA.md。已烧录的板卡不要重复烧录。先查 CFOS 状态，已 READY 时直接复用。
验收依据见根目录 CNPU_PROTOTYPE_VALIDATION_GOALS.md。每轮结束在本文追加结果目录、结论和下一步。

## 实验选择

- 形变。四核串行独占，每核 256 KiB，池 1 MiB，HBM 不限速，固定 8×16×1 对比三档，保持搬运和流水优化一致。先 PointNet、ResNet50，再按需要补完整 ViT 和 MobileNetV2。主指标为完整请求延迟。用固定基线累计耗时选热点，优先核查 PointNet 特征变换和 ResNet50 主要卷积，仅保留热点占比、形状、耗时与汇总开销。区分纯选形与软件协同优化。
- 存储。主指标为固定双流工作量吞吐。旧板 ResNet50 + ViT 均分只减流量约 8%，没有加速。先比较 ViT 和 PointNet 两核零共享与 512 KiB 的流量和时间，按边际收益选择倾斜方向。先 2:2、HBM rate 2560，每核 384 KiB 全私有对照每核 128 KiB 加 1 MiB 池。比较均分与预测最优分配，必要时加一个邻点或降低带宽。再验证 1:3 或 3:1 下存储比例独立于核数的价值。按基线时长配平请求数，配置间固定工作量、掩码和带宽，记录实际租约。
- 编排。先复用双 ViT 占满上下文再插入 PointNet 的短轨迹，按新板时长调整。相同离线优化资产，双路 FIFO 整请求对比 SJF 整请求、粗粒度让出、子图让出，单独测资源调整边界。主指标从计划到达至完成的平均延迟，另记发送偏差、分模型延迟、deadline 满足率、吞吐及切换开销。以无排队基线的短中长请求时长乘 2、2.5、3 作为候选期限，正式回放前冻结。
- 联合。首选 PointNet、ResNet50、ViT 中高负载混合轨迹，固定输入、到达、期限、总资源与服务路径。比较全关、三个单项、三个两项组合、全开。主指标平均请求延迟。各独立方向目标改善至少 10%，联合相对最佳单项再改善至少 10%。同时报告相对全关改善。

## 数据约定

只做有假设的少量试点，避免网格扫描。探索结果与正式结果分开，按用途和时间戳建目录。正式配置先冻结，再预热、重复三次取中位数。只存配置、必要轨迹、模型、热点算子、请求和汇总表。保留失败情况，正确性未确认的数据不作验收。长任务按预计耗时阻塞等待。
大型构建放 build/cnpu_software/validation。源数据 ~/proj/SimpleNNs/for_npu。主仓 4e2eed87，CNPU 504da2d，保留未提交配置及软件兼容改动。

## 进度

- 2026-12-20 新版 VCU128QuadCNPUSharedSPMConfig 已烧录，XDMA 已绑定，CFOS boot 后 READY，hart 0、1 在线。目标文件签名 0x9f9c6cbeb1f59b24，程序标签 0x1c42cee5。启动 fixed、adaptive 服务构建。
- 2026-12-21 更正：上述 boot 实际在北京时间 12 月 21 日凌晨。旧 build/cfos.elf 可 READY 但 console 版本读回 0，服务要求 1，首次启动失败，没有推理数据。已在 Chipyard 环境下 make -B -C software/cfos build/cfos.elf。需按手册重新烧录同一 bitstream 并恢复 PCIe，再 boot 并查 console 版本。不要对旧会话重复 boot。
- 构建：在 software/cnpu_software 中对 fixed 和 adaptive 分别运行 make serve-app BUILD_DIR="$PWD/../../build/cnpu_software/validation/$p" TARGET_JSON="$PWD/../../build/cnpu_software/target.json" MXU_SHAPES="$p"。使用含 numpy、pyelftools 的 Python。运行 python3 -B -m experiments.prototype.shape，repeat 0 预热，1 至 3 正式采样，含 Host 输入准备。先验分类和实际租约，再做完整数值核对。
- 长任务阻塞等待，批次间检查会话五小时额度，剩余低于 10% 保存进度并睡眠至重置。

## 新板首轮试测（2026-12-21 北京时间）

重新烧录后已 boot 新固件，console 1，双 hart READY。Host 必须用 Python 3.11+，第一次用 3.10 在准备输入时取消，未产生推理数据。现有两套包可复用，不要重复 make。完成后服务已停止，CFOS READY。

加载 Chipyard 环境后，从 software/cnpu_software 运行以下命令。shape 和 joint 各自启停服务。单独复现 scheduling 和 storage 时在另一终端按下面最后一行启动固定服务，运行 python3 -B -m experiments.prototype.concurrency scheduling 或 storage，结束后用相同 socket 执行 stop。

```bash
export PATH="$HOME/proj/SimpleNNs/.venv/bin:$PATH"
export PYTHONPATH="$PWD/../cfos/.venv/lib/python3.13/site-packages:${PYTHONPATH:-}"
python3 -B -m experiments.prototype.shape
python3 -B -m experiments.prototype.joint
python3 -B experiments/prototype/summarize.py experiments/prototype/results/pilot/joint/20261221-011755
python3 -B -m online.host.serve --socket prototype.sock start --build ../../build/cnpu_software/validation/fixed/serve --data ~/proj/SimpleNNs/for_npu --config configs/serve-vision-storage.json
```

以下目录均在 results/pilot。只用于筛选，未冻结 deadline。调度与联合用预准备输入，从计划到达至主机收到响应。形变含输入准备，不能跨组直接比数值。

- shape/20261221-010810。四核掩码 15，租约 1 MiB。PointNet、ResNet50 请求中位数下降 31.56%、14.34%。分类匹配，不代表纯选形贡献。
- scheduling/20261221-011149。固定、两路均分、不限速。两个 ViT 和两个 PointNet 从 FIFO 到 SJF 子图让出，平均延迟 14.92 → 8.51 秒。
- storage/20261221-011221。先复用 ResNet50 + ViT，2:2，2560。全私有完成 6+2，共享均分与全给 ViT 均完成 5+2，哈希无错。窗口内完成数不同，不能按总耗时比较固定工作量。
- joint/20261221-011755。固定同一四请求轨迹，2:2，2560，八组均分类匹配。全开均分 12.731 秒，最佳单项调度 11.546 秒，最佳组合形变加调度 9.890 秒。共享均分拖慢 ViT，未通过联合目标。当前轨迹前两条均为 ViT，缺少异构并发存储分配机会。
- 下一轮优先用实际双模型同时到达、固定数量的请求，先查现有资产在不同租约下的 HBM 访问差异，选一个容量敏感且与另一模型互补的组合，避免盲扫。保留全私有、均分与一个预测倾斜档。然后再决定正式联合轨迹。热点、纯形变归因、deadline 和正式重复仍待做。

## 持续并发存储复测（2026-12-21）

见 [实验报告](results/pilot/continuous-storage/README.md) 和 [数据汇总](results/pilot/continuous-storage/summary.csv)。固定形状服务已停止，CFOS READY。后续存储和编排验证保持持续补单或多波持续重叠，按模型分别记录稳态表现，检查共同完成时间跨度。联合实验仍待重选负载。不要将本轮选出的 256 B/kcycle 直接外推为联合实验的最佳限速。

复现时按上文启动 fixed 的 serve-vision-storage 服务，等待 prototype.sock 就绪。在相同环境的 software/cnpu_software 目录运行以下命令。前两条为选点数据，后三条为最终带宽下的重复。汇总按带宽和分配方案对目录中所有记录取中位数。

```bash
python3 -B -m experiments.prototype.storage --rate 1280
python3 -B -m experiments.prototype.storage --rate 512 --splits 0 512
python3 -B -m experiments.prototype.storage --rate 256 --splits 512
python3 -B -m experiments.prototype.storage --rate 256 --splits 256 512 --reverse
python3 -B -m experiments.prototype.storage --rate 256 --splits 512
python3 -B -m experiments.prototype.storage_summary
python3 -B -m online.host.serve --socket prototype.sock stop
```

## 联合回放（2026-12-21 下午）

[联合报告](results/pilot/service-mix/README.md) 与 [汇总](results/pilot/service-mix/summary.csv)。PointNet 和 MobileNetV2 共 24 个请求，八个串行配置各三轮，另做双路筛选。全开平均请求延迟相对最佳单项下降 29.99%。此处的并发是请求重叠，硬件串行抢占。双路独立比例分配由上午实验验证。已正常停止服务，CFOS READY。后续如需验证自动切换或跨负载泛化，另建轨迹目录，不混入本组。

## 五模型补测计划

旧结果原样保留，补测写入 results/coverage 的时间戳目录。优先复用两种策略的 mixed 服务。四核不限速，视觉沿用 private-256k，Llama 用 default 和空 KV，固定输入，预热后各三次，分别比较完整请求中位数。热点优先按固定版耗时选取，注明实测平台与粒度。
混合编排用 Llama、ViT、ResNet50 和短视觉请求，多波到达，比较 FIFO 整请求与 SJF 子图让出，主指标平均响应延迟。Llama 限定 default，不用于变更存储预算的对照。视觉存储复用旧数据选择一组非对称核划分。联合采用相同的视觉到达轨迹和等容量配置，保留全部开关组合。新轨迹用于扩展覆盖面，保留负收益。
混合服务在线切换要求所有注册模型支持该档位，因此五个模型统一重测 default，上一轮 private-256k 仍单独保留。

五模型调度用固定阵列、HBM 不限速、默认档位，Llama 输入使用样本 0 的 32 token（含自动 BOS），两个独立会话各一次，每波插入 ViT、ResNet50、MobileNetV2 和 PointNet，共两波 20 请求。按期阈值分别为 40、18、9、5、3 秒，作为合成场景评价。四视觉模型联合轨迹沿用这四项期限，每 17 秒一波共三波，HBM 2560 B/千周期，考虑大模型权重读取，降低限速强度。增补实验做一轮配置对照。
持续存储选择 PointNet 与 ResNet50，旧板 1:3 划分下从 256/768 改成均分，两路周期都下降，属于有依据的候选。新板只测全私有、按核比例和共享均分，带宽 1280 B/千周期，每路至少 8 次，预热 2 次。按各流稳定吞吐及共同窗口总吞吐评价。

## 五模型补测完成

见[选数说明](results/coverage/README.md)。板上服务停止，CFOS READY，两个 hart 在线。保留上一轮所有结果。复现时从 software/cnpu_software 使用上文环境和已构建的 validation 包，先确保没有在运行的服务。每个阶段可以分别执行。原始记录分时戳保存，汇总读取最近完整的模型组，覆盖更新四个汇总 CSV。

```bash
bash experiments/prototype/build_operators.sh
python3 -B -m experiments.prototype.operators prepare
bash experiments/prototype/run_coverage.sh fixed operators adaptive vision-adaptive vision-fixed
python3 -B -m experiments.prototype.coverage_summary
```

本次固定 Llama 遇到回放前服务收尾，增加短等待后单独重测。固定视觉服务在存储期间外层脚本退出，原服务与存储子进程正常完成，随后在同一服务补齐固定联合回放。算子 relu_16 单独补测以覆盖 4×32×1。全程未重新烧录或改动常驻固件。

## 联合存储补救与语言模型（2026-12-21）

保留旧数据，以原四视觉轨迹三档加调度的 13.113 秒为目标，先试总量同为 1.5 MiB 的每核 256 KiB 加共享 512 KiB，原带宽及期限不变。Llama 四核整批运行，在独立服务清单中重新编译 384 KiB 零共享模板。与默认 128 KiB 加 1 MiB 比较同一 32 token 样本首 token 延迟，并在同一五模型回放中核查抢占。固定形状、不限速，优先级试点将语言模型成本乘数改为 1，使 32 token 的成本为 33，介于 MobileNetV2 和 ResNet50；对照原成本 250，不改变其他模型或期限。保留所有负结果。

2560 B/千周期首次新配比测得全开 13.099 秒，与原形变加调度 13.113 秒基本持平。三档 ViT 离线估计读写，384+0 约 876 MB，256+512 约 671 MB，128+1024 约 1456 MB。保持原始轨迹和截止时间不动，仅补原双模型试过的 1280 B/千周期，先同服务核对全开和形变加调度两组。

1280 B/千周期三档首轮新配比平均延迟 20.043 秒，全私有 20.594 秒。固定此点，补齐同带宽八组，并额外反序、正序各一次复核差距最小的两项。所有原轨迹、预算和截止时间不动。已完成 Llama 384 KiB 零共享模板打包和两档板测。

补测完成，见[联合存储与 Llama](results/coverage/budget.md)。服务已停，CFOS READY。运行期间有外层命令退出，原板上服务和子进程继续执行并保存数据，最后在相同服务补齐 FIFO 并正常停止。按上文环境在 software/cnpu_software 复现。已有 budget 包可直接执行脚本，无需重建。

```bash
for p in fixed adaptive; do
    python3 -B -m experiments.prototype.budget_assets "$p" private-256k-pool-512k
    python3 -B -m experiments.prototype.budget_assets "$p" combine
done
for profile in default private-384k; do
    python3 -B -m experiments.prototype.budget_assets fixed "$profile"
    bash experiments/prototype/run_budget.sh fixed "$profile"
done
pool=private-256k-pool-512k
bash experiments/prototype/run_budget.sh adaptive "$pool" sjf fifo
bash experiments/prototype/run_budget.sh adaptive "$pool" private-384k/sjf@1280 sjf@1280
bash experiments/prototype/run_budget.sh fixed "$pool" private-384k/fifo@1280 private-384k/sjf@1280 sjf@1280 fifo@1280
bash experiments/prototype/run_budget.sh adaptive "$pool" sjf@1280 private-384k/sjf@1280 repeat private-384k/sjf@1280 sjf@1280 repeat fifo@1280 private-384k/fifo@1280
python3 -B -m experiments.prototype.budget_summary
```

## 持续到达下的期限补测

原四视觉三档两级每波约 37.2 秒，17 秒一波会持续积压。保持模型、样本、请求顺序和数量、1280 B/千周期和 1.5 MiB 配置，改为每 38 秒一波，三波共 21 条。波内 ViT、PointNet、ResNet50、MobileNetV2、PointNet、MobileNetV2、PointNet 在 0、1.4、10、14、18、22、25 秒到达，长短重叠。相对期限按模型固定为 PointNet 4 秒、MobileNetV2 9 秒、ResNet50 30 秒、ViT 25 秒。短请求留子图等待余量，ResNet50 可等待两次移动网络，ViT 可容纳一次移动网络插入。合成期限仅作事后评价，所有八组在启动前冻结，保留旧过载轨迹，预备输入至主机响应按计划到达计。主指标平均延迟，另报按期率和重叠情况。全开及形变加调度各测三次，其他单次。

[期限补测已完成](results/coverage/deadlines.md)。CFOS READY，服务已停。使用原 budget 两档合并资产，从 software/cnpu_software 复现。

```bash
pool=private-256k-pool-512k
bash experiments/prototype/run_budget.sh adaptive "$pool" deadlines pool/sjf private/sjf pool/fifo private/fifo
bash experiments/prototype/run_budget.sh fixed "$pool" deadlines private/fifo private/sjf pool/sjf pool/fifo
bash experiments/prototype/run_budget.sh adaptive "$pool" deadlines private/sjf pool/sjf repeat pool/sjf private/sjf
python3 -B -m experiments.prototype.deadline_summary
```

### 五模型端到端正确性

在测量前固定输入。四个分类模型分别在全体样本索引上等距取八点（含首尾），Llama 取全部八条独立提示。仅用固定配置，四核单请求串行、默认 SRAM、HBM 不限速。逐条判定分类输出长度、有限性及最高分类与 CPU 参考一致，记录全分数误差。Llama 检查空会话首词元与参考最高分词元一致。保留所有不一致。加载与 run_coverage.sh 相同的环境后在软件目录运行 bash experiments/prototype/run_correctness.sh。

本次板测记录见 [逐样本输出](results/correctness/20261222-101142/fixed.csv)。40 次预测均与参考一致，分类模型中 22/32 命中真实标签。

在软件目录执行 bash experiments/prototype/run_output_error.sh experiments/prototype/results/correctness/20261222-101142 可重算分类相对误差并补测 Llama。仅供单词元测试的独立 ELF 在更新缓存之前复制首词元分数。原测试接口返回下一位置分数，首次错位比较保留在 excluded-position-mismatch.csv，不用于统计。正式结果见 output_error.csv，按模型平均 relative_l1_pct。

### 等容量双流补测

固定选形、1:3 核、1280 B/千周期，两路独立持续补单，预热 2 次后各至少 8 次。比较每核 384 KiB 与每核 256 KiB 加 512 KiB 池。PointNet + ViT 用 512/0，ViT 在 256 KiB 租约下没有新增驻留张量，优先把池给单核 PointNet。PointNet + ResNet50 用 256/256，两路均有驻留。主看两路稳态吞吐相对全私有的变化，另记共同窗口总吞吐和重叠。执行 bash experiments/prototype/run_storage_pairs.sh。
1280 档 PointNet + ViT 完成同量请求，片外流量下降约 10.9%，追加 512 档反序复测，命令为 bash experiments/prototype/run_storage_pairs.sh 512。
补测汇总用 python3 experiments/prototype/storage_pairs_summary.py，结果见 [双流数据](results/coverage/storage-pairs/summary.csv)。PointNet + ViT 在 512 档总吞吐提高 10.35%，PointNet + ResNet50 在 1280 档下降 4.84%。

### 多场景联合扩展

固定四核串行，比较固定与自适应、等容量私有与两级、FIFO 整请求与 SJF 子图的全部八个组合。主指标为计划到达到主机收齐的平均秒数，辅助报告期限、重叠到达、逐模型延迟和匹配。每组先做一遍全因子，以下为运行前选择，保留每轮数据。

* vision-poisson 使用种子 20261222，指数间隔均值 5 秒，随机打乱十个 PointNet、四个 MobileNetV2 和两个 ViT。2560 B/千周期和 1.5 MiB，考察低平均负载下的短时拥塞。
* compact-periodic 用 ResNet50、MobileNetV2 和高频 PointNet，1 MiB、1280 B/千周期，考察更小容量下的排队。
* mixed-chat 保留视觉周期流，叠加两个独立空会话，种子 2026，指数间隔均值 45 秒，不限带宽，1.5 MiB。四核 Llama 只在子图边界让出。各组期限在脚本中预设，不参与排序。
* mixed-capped 为五模型后续对照。不限带宽组全开与形变加调度相差 0.013 秒。两次语言请求都发生了暂停。全开与全关各自整个服务期间平均约 3855 和 3883 B/千周期，因此选用略高于均值的 4096 档限制突发，不改变任何请求、期限和调度成本。

[联合补测结果和轨迹索引](results/coverage/integration.md)。使用 Python 3.13，加载 Chipyard 环境及 numpy、pyelftools，工作目录为 software/cnpu_software。复用 validation 下两种 shape 的 serve 和前期 budget 下两种 shape 的 private-256k-pool-512k 合并视觉档，以及 fixed/private-384k 语言档。缺少前期档位时先用 budget_assets 模块分别生成 private-256k-pool-512k 并执行 combine，固定阵列另生成 private-384k。以下打包步骤只在缺少对应资产时运行。

```bash
for shape in adaptive fixed; do
    python3 -B -m experiments.prototype.integration_assets "$shape" private-only-256k
    python3 -B -m experiments.prototype.integration_assets "$shape" private-256k-pool-512k
done
python3 -B -m experiments.prototype.integration_assets adaptive private-384k
bash experiments/prototype/run_integration.sh vision-poisson compact-periodic mixed-chat mixed-capped
python3 -B -m experiments.prototype.integration_summary
```

每次回放按时间新建目录。integration_runs.csv 保留所有轮次，integration_summary.csv 每个组合用最近一次测量。

### 目标三独立调度近饱和回放

原先每波耗时约 55.7 秒，改为间隔 56 秒，保留两波的模型顺序与数量。按单请求时间分散视觉请求，长语言任务填充间隙。运行前统一设定 PointNet、MobileNetV2、ResNet50、ViT、Llama 相对期限 4、9、9、18、60 秒，另按旧期限复算。仅运行 bash experiments/prototype/run_scheduling.sh，不修改共享工作负载或调度参数。原过载结果保留在 results/coverage/mixed-scheduling。
