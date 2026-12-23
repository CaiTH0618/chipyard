# 原型验证报告数据入口

**多场景联合验证**  报告图6（2）使用[四组新增板测、八种组合和逐模型结果](../software/cnpu_software/experiments/prototype/results/coverage/integration.md)。与旧双模型、四视觉两组合计六个场景。推荐并列比较五模型同一轨迹不限带宽与 4096 档。四个新增场景各配置单轮，保留小容量下的延迟和按期数取舍。

**四视觉近饱和期限实验**  请优先使用[近饱和轨迹八组数据与报告正文建议](../software/cnpu_software/experiments/prototype/results/coverage/deadlines.md)。全开三轮共 63/63 按期。每 38 秒一波，采用新合成期限。若更新报告，请同步替换联合验证正文、图6（1）、总结中的平均延迟与降幅。原 17 秒过载结果单独保留，切勿混用两组指标。

**后续更新**  四模型联合实验请优先看[修正后的等容量配比和 Llama 补测](../software/cnpu_software/experiments/prototype/results/coverage/budget.md)。1280 B/千周期组全开最快。下文四视觉 vision 行是原 2560 档、128 KiB 私有的旧对照，保留用于解释配比选择。
建议先读[五模型实测说明和原始数据索引](../software/cnpu_software/experiments/prototype/results/coverage/README.md)。本轮实验均在 VCU128 实测。

- 形变主表可直接用[五模型请求延迟](../software/cnpu_software/experiments/prototype/results/coverage/shape.csv)。统一每核 128 KiB，与旧版报告每核 256 KiB 的两条数据分开。Llama 为 32 token 提示到首个 token。
- 机制分析可用[九个完整尺寸算子](../software/cnpu_software/experiments/prototype/results/coverage/operators.csv)。注意分离编排与选形的解释，逐通道卷积未使用 MXU。
- 存储保留[固定工作量三轮结果](../software/cnpu_software/experiments/prototype/results/pilot/continuous-storage/README.md)，补充[PointNet 与 ResNet50 持续并行](../software/cnpu_software/experiments/prototype/results/coverage/storage.csv)中按核分配与均分的比较。
- 图5采用[独立调度近饱和回放](../software/cnpu_software/experiments/prototype/results/coverage/scheduling-steady/20261223-133337/fixed/)，同轨迹 FIFO 2/20、SJF 20/20。original_met 列按旧期限复算。原 mixed 行仅用于过载对照。
- 联合保留[双模型三轮结果](../software/cnpu_software/experiments/prototype/results/pilot/service-mix/README.md)，再用[四视觉模型的 vision 行](../software/cnpu_software/experiments/prototype/results/coverage/requests.csv)说明负载差异。后者全开优于最佳单项，最快为形变加调度。
