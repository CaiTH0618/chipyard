# PointNet 与 MobileNetV2 持续到达下的联合验证

在 VCU128 四核原型上比较八种机制组合。主指标为每轮全部请求从计划到达到主机收到完整返回的平均延迟，三轮取中位数。输入预先准备，排队和暂停计入。每次回放有 8 个周期，每周期 6.5 秒。MobileNetV2 在周期开始到达，PointNet 在 0.9 和 3.4 秒到达。样本均为 0。实验相对截止时间分别为 14 秒和 2 秒，在回放前设定，只用于评价。SJF 按模型成本调度，没有使用截止时间排序。每轮 16 个 PointNet 均在已有 MobileNetV2 未完成时到达。

沿用上午的互补模型和 1.5 MiB 软件总预算。全私有每核 384 KiB，两级存储每核 128 KiB 加共享池 1 MiB。选用上午测过的 1280 B/kcycle 档，保留一定访存压力，同时避免最强限速掩盖计算差异。未扫描其他联合带宽。所有串行请求的实际核掩码均为 15，共享租约按档位分别为 0 或 1 MiB。阵列关闭时锁定 8×16×1，开启时按程序选三档。调度关闭为 FIFO 整请求，开启为 SJF 子图让出。

## 执行方式选择

先用 8 条交错突发请求比较自适应两级存储 FIFO。双路 3:1、共享均分，全批时间 22.38 秒，四核串行 22.75 秒，平均延迟却为 14.77 对 13.91 秒。再在正式 24 请求轨迹做同策略比较。双路 SJF 平均延迟 4.159 秒，总时间 51.874 秒，8/24 按期完成。串行 SJF 首轮分别为 3.216 秒、51.591 秒、16/24。因此统一采用串行。双路按空闲上下文分配，未强制模型绑核。双路为单轮选型数据，包含在 summary.csv 的 dual 行中。没有实现自动串并行切换。

## 八组结果

| 启用项 | 平均延迟（秒） | PointNet（秒） | MobileNetV2（秒） | 按期数 |
|---|---:|---:|---:|---:|
| 全关 | 13.368 | 12.932 | 14.241 | 4/24 |
| 形变 | 4.593 | 4.082 | 5.616 | 8/24 |
| 两级存储 | 11.316 | 10.849 | 12.249 | 5/24 |
| 在线编排 | 7.002 | 2.524 | 15.960 | 8/24 |
| 形变和两级存储 | 4.277 | 3.748 | 5.334 | 8/24 |
| 形变和在线编排 | 3.452 | 2.164 | 6.026 | 16/24 |
| 两级存储和在线编排 | 5.894 | 2.002 | 13.677 | 12/24 |
| 全开 | 3.216 | 1.967 | 5.711 | 16/24 |

全开相对全关降低 75.95%，相对最佳单项形变降低 29.99%。相对分别缺少形变、存储、在线编排的两项组合，降低 45.44%、6.84%、24.82%。全开每轮 8 个长请求均暂停过，每轮累计暂停约 3.02 秒，其中包含短请求执行时间。长请求全部按期，短请求仅 8/16 按期。全开相对形变加存储增加长请求延迟约 7.1%。全关基线在本到达强度下积压，全开在下一周期前基本排空。结果包含排队放大效应，不是单算子加速比。八组三轮共 576 条 Top-1 均匹配，未做逐元素完全一致断言。

本组验证串行抢占下两级存储的贡献，未同时验证双模型动态分池。限于同一周期轨迹、样本和带宽。上午的持续并行实验单独支撑独立分池效果。

## 复现

按上级实验说明加载 Python 和 Chipyard 环境，在 software/cnpu_software 按以下方式启动相应资产，等待 prototype.sock 就绪。更换资产前用同一 socket 执行 stop，等待退出。两个策略均使用 serve-vision-storage.json。

```bash
p=adaptive
python3 -B -m online.host.serve --socket prototype.sock start --build "../../build/cnpu_software/validation/$p/serve" --data ~/proj/SimpleNNs/for_npu --config configs/serve-vision-storage.json
```

在另一终端依次运行下列命令。按注释在服务端切换资产。按时间戳存放轨迹、配置和逐请求数据。汇总脚本合并本目录有 deadlines.json 且限速为 1280 的相同设计回放，新增不同轨迹请另存。

```bash
python3 -B -m experiments.prototype.service_mix adaptive
python3 -B -m experiments.prototype.service_mix adaptive --joint --check-dual
# 切换到 fixed
for i in 1 2 3; do python3 -B -m experiments.prototype.service_mix fixed --joint; done
# 切换回 adaptive
for i in 1 2; do python3 -B -m experiments.prototype.service_mix adaptive --joint; done
python3 -B -m experiments.prototype.service_summary
python3 -B -m online.host.serve --socket prototype.sock stop
```
