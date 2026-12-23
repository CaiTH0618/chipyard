from common import box, export, label, line, start
from performance import BASELINE, GREEN, GRID, MUTED, OPTIMIZED, read_rows

deadline_rows = {
    (row['shape'], row['profile'], row['policy']): row
    for row in read_rows('coverage/deadline_summary.csv')
}
specs = (
    ('无', 'fixed', 'private-384k', 'fifo'),
    ('可形变计算', 'adaptive', 'private-384k', 'fifo'),
    ('松耦合存储', 'fixed', 'private-256k-pool-512k', 'fifo'),
    ('细粒度编排', 'fixed', 'private-384k', 'sjf'),
    ('计算＋存储', 'adaptive', 'private-256k-pool-512k', 'fifo'),
    ('计算＋编排', 'adaptive', 'private-384k', 'sjf'),
    ('存储＋编排', 'fixed', 'private-256k-pool-512k', 'sjf'),
    ('全集成', 'adaptive', 'private-256k-pool-512k', 'sjf'),
)
scenarios = (
    ('vision-poisson', '场景一'),
    ('compact-periodic', '场景二'),
    ('mixed-chat', '场景三'),
    ('mixed-capped', '场景四'),
)
summaries = {row['scenario']: row for row in read_rows('coverage/integration_summary.csv')}
gray = '#778592'
highlight = '#edf4f0'
requests = 21


def vertical_axis(left, right, top, bottom, maximum, ticks):
    scale = (bottom - top) / maximum
    for tick in ticks:
        y = bottom - tick * scale
        line(left, y, right, y, 1.2, GRID)
        label(left - 12, y, str(tick), 23, color=MUTED, anchor='end')
    line(left, top, left, bottom, 1.5)
    line(left, bottom, right, bottom, 1.5)
    return scale


def column(x, bottom, height, width, color, value_label, bold=False, size=24):
    y = bottom - height
    box(x - width / 2, y, width, height, color, 1.2)
    label_width = len(value_label) * size * 0.53 + 6
    box(x - label_width / 2, y - size - 8, label_width, size + 4, highlight if bold else 'white', 0)
    label(x, y - size / 2 - 6, value_label, size, bold)


start(1600, 1385)
left, right = 105, 1530
latency_top, latency_bottom = 77, 336
rate_top, rate_bottom = 416, 675
step = (right - left) / len(specs)
full_x = right - step / 2
label(left, 43, '平均请求延迟（秒）', 28, anchor='start')
label(left, 382, '服务截止时间满足率（%）', 28, anchor='start')
box(full_x - 74, latency_top, 148, latency_bottom - latency_top, highlight, 0)
box(full_x - 74, rate_top, 148, rate_bottom - rate_top + 50, highlight, 0)
latency_scale = vertical_axis(left, right, latency_top, latency_bottom, 32, (0, 10, 20, 30))
rate_scale = vertical_axis(left, right, rate_top, rate_bottom, 115, (0, 25, 50, 75, 100))

colors = (gray, BASELINE, BASELINE, BASELINE, OPTIMIZED, OPTIMIZED, OPTIMIZED, GREEN)
for index, ((name, shape, profile, policy), color) in enumerate(zip(specs, colors)):
    row = deadline_rows[shape, profile, policy]
    latency = float(row['mean_s'])
    rate = int(row['met']) / requests * 100
    x = left + (index + 0.5) * step
    full = name == '全集成'
    column(x, latency_bottom, latency * latency_scale, 100, color, f'{latency:.3f}', full)
    column(x, rate_bottom, rate * rate_scale, 100, color, f'{rate:.2f}%', full)
    label(x, 707, name, 26, full)
label(800, 754, '（1）本项目三种核心技术集成的消融实验结果', 35, True)

line(32, 795, 1568, 795, 1.2, GRID)
for x, color, name in (
    (208, gray, '无'), (409, BASELINE, '最佳单项'), (610, GREEN, '全集成'),
):
    box(x, 826, 28, 21, color, 1)
    label(x + 39, 837, name, 24, anchor='start')

latency_left, latency_right = 90, 958
reduction_left, reduction_right = 1043, 1558
top, bottom = 911, 1264
label(latency_left, 880, '平均请求延迟（秒）', 27, anchor='start')
label(reduction_left, 880, '集成相对于最佳单项的平均延迟降低（%）', 27, anchor='start')
latency_scale = vertical_axis(latency_left, latency_right, top, bottom, 36, (0, 10, 20, 30))
reduction_scale = vertical_axis(reduction_left, reduction_right, top, bottom, 32, (0, 10, 20, 30))

for index, (scenario, name) in enumerate(scenarios):
    row = summaries[scenario]
    fraction = (index + 0.5) / len(scenarios)
    latency_x = latency_left + fraction * (latency_right - latency_left)
    reduction_x = reduction_left + fraction * (reduction_right - reduction_left)

    for offset, field, color in (
        (-61, 'off_s', gray), (0, 'single_s', BASELINE), (61, 'full_s', GREEN),
    ):
        latency = float(row[field])
        column(latency_x + offset, bottom, latency * latency_scale, 49, color, f'{latency:.3f}', size=22)
    reduction = float(row['vs_single_pct'])
    column(reduction_x, bottom, reduction * reduction_scale, 66, GREEN, f'{reduction:.2f}%', size=23)

    label(latency_x, bottom + 32, name, 24)
    label(reduction_x, bottom + 32, name, 24)

label(800, 1345, '（2）在多种实验场景下的性能对比实验结果', 35, True)
export('fig06_joint')
