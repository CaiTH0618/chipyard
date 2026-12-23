from common import box, export, label, line, start
from performance import GRID, MODELS, MUTED, OPTIMIZED, read_rows

operators = {row['operator']: row for row in read_rows('coverage/operators.csv')}
operator_labels = (
    ('amax_2', 'PointNet', '卷积-激活-池化'),
    ('bmm_1', 'PointNet', '批量矩阵乘'),
    ('relu_16', 'PointNet', '全连接'),
    ('features_2_conv_0_2', 'MobileNetV2', '1×1 卷积'),
    ('features_2_conv_1_2', 'MobileNetV2', '深度可分离卷积'),
    ('layer1_0_conv2', 'ResNet50', '3×3 卷积'),
    ('encoder_layers_encoder_layer_0_self_attention_attn', 'ViT-B/16', '自注意力'),
    ('encoder_layers_encoder_layer_0_mlp_linear_1', 'ViT-B/16', '全连接'),
    ('layer_0_gate', 'Llama 3.2 1B', '线性投影'),
)
models = {row['model']: row for row in read_rows('coverage/shape.csv')}
model_keys = ('pointnet', 'mobilenet_v2', 'resnet50', 'vit_b_16', 'llama_3_2_1b')

start(1600, 1040)

left, right = 105, 1540
plot_height = 320
top = 87
bottom = top + plot_height
scale = (bottom - top) / 3
label(left, top - 34, '算子执行加速比', 28, anchor='start')
for tick in (0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    y = bottom - tick * scale
    if tick == 1.0:
        line(left, y, right, y, 1.8, MUTED, '7 5')
    else:
        line(left, y, right, y, 1.2, GRID)
    label(left - 14, y, f'{tick:.1f}', 25, color=MUTED, anchor='end')
line(left, top, left, bottom, 1.5)
line(left, bottom, right, bottom, 1.5)

ranked_operators = []
for key, model, operation in operator_labels:
    row = operators[key]
    speedup = int(row['fixed_cycles']) / int(row['adaptive_cycles'])
    ranked_operators.append((speedup, model, operation))
ranked_operators.sort(key=lambda entry: entry[0], reverse=True)

step = (right - left) / len(ranked_operators)
for index, (speedup, model, operation) in enumerate(ranked_operators):
    x = left + (index + 0.5) * step
    height = speedup * scale
    y = bottom - height
    box(x - 42, y, 84, height, OPTIMIZED, 1.2)
    box(x - 50, y - 34, 100, 30, 'white', 0)
    label(x, y - 19, f'{speedup:.3f}×', 26)
    label(x, bottom + 34, model, 22)
    label(x, bottom + 62, operation, 22)

label(800, bottom + 104, '（1）可形变计算阵列相对固定阵列的算子执行加速比', 35, True)
line(52, 550, 1548, 550, 1.2, GRID)

top = 608
bottom = top + plot_height
scale = (bottom - top) / 1.65
label(left, top - 34, '模型请求加速比', 28, anchor='start')
for tick in (0, 0.5, 1.0, 1.5):
    y = bottom - tick * scale
    if tick == 1.0:
        line(left, y, right, y, 1.8, MUTED, '7 5')
    else:
        line(left, y, right, y, 1.2, GRID)
    label(left - 14, y, f'{tick:.1f}', 25, color=MUTED, anchor='end')
line(left, top, left, bottom, 1.5)
line(left, bottom, right, bottom, 1.5)

for index, (name, key) in enumerate(zip(MODELS, model_keys)):
    row = models[key]
    speedup = float(row['fixed_ms']) / float(row['adaptive_ms'])
    x = left + (right - left) * (index + 0.5) / len(MODELS)
    height = speedup * scale
    box(x - 64, bottom - height, 128, height, OPTIMIZED, 1.2)
    box(x - 55, bottom - height - 38, 110, 32, 'white', 0)
    label(x, bottom - height - 22, f'{speedup:.3f}×', 29)
    label(x, bottom + 34, name, 28)
label(800, bottom + 76, '（2）可形变计算阵列相对固定阵列的模型请求加速比', 35, True)
export('fig04_deformable')
