# VCU128 CNPU ViT-B/16

使用 SimpleNNs 的 TorchVision `IMAGENET1K_V1` FP16 权重、ImageNetV2 输入、标签和参考 logits。测试复用 ResNet50 的 CFOS 双 CNPU 核运行时，每个核处理一张图。模型从 patch projection 到分类 logits 均在 CNPU 上运行。主机将 NCHW 图像重排成不重叠的 patch 行，输入字节数保持不变。

每个 attention head 的 K、V 留在本地 SPM，按最多 32 个 query 一组计算。第一段 MXU 将分数按 key 存放，VPU 逐 key 更新每个 query 的最大值和 FP32 指数和，再将概率交给 MXU。197 个有效 key 参与归约和 `PV`。GELU 和 exp 使用各自的 FuncLUT 表。Softmax 的 MXU 分数、LUT 输出及交给 MXU 的概率使用 FP16，指数求和及归一化使用 FP32。LayerNorm 走 `VNORM`。

## 构建和离线检查

从本目录运行，使用带 RISC-V 交叉编译器的 Chipyard 环境。

```bash
make build
make check
python3 -B host_vit_b_16.py run build --ids 0 --checkpoints --dry-run
```

`DATA_DIR` 可覆盖默认的 `~/proj/SimpleNNs/for_npu/vit_b_16`。测试 ELF 约 231 MiB，包含真实权重和生成的程序。板上使用支持 CNPU 程序格式 v2 的 SharedSPM 配置。

## 首轮板级测试

CFOS 就绪后，从单张图带检查点开始。接着用三张图覆盖一对并行推理和一个单核尾批。

```bash
python3 -B host_vit_b_16.py run build --ids 0 --checkpoints --output build/board-debug
python3 -B host_vit_b_16.py run build --ids 0 16 8067 --batch 3 --output build/board-3
python3 -B host_vit_b_16.py check build build/board-3/*
```

主机脚本报告 Top-1/Top-5、与导出的 FP16 logits 的分类一致率和数值误差，以及 CFOS 计时与阶段等待周期。用首轮实测时间决定后续评测规模。重复执行已有成功批次时可用 `--resume`。

单样本检查点包括 patch projection、位置编码、首个 encoder block、最终 CLS LayerNorm 和分类 logits。用 SimpleNNs 的 PyTorch 环境对照 CPU 检查点。分类准确率统计始终使用导出包中的参考 logits。

```bash
nn="$HOME/proj/SimpleNNs"
"$nn/.venv/bin/python" -B reference_vit_b_16.py \
  "$nn/for_npu/vit_b_16" "$nn/checkpoints/vit_b_16/vit_b_16-c867db91.pth" 0 \
  --compare build/board-debug/00000
```
