from collections import Counter, defaultdict
from statistics import mean
from math import log10

from common import box, export, label, line, start
from performance import BASELINE, GRID, MODELS, MUTED, OPTIMIZED, read_rows

policies = ('fifo', 'sjf')
source = 'coverage/scheduling-steady/20261223-133337/fixed'
delays = defaultdict(list)
counts, met = Counter(), Counter()
for policy in policies:
    for request in read_rows(f'{source}/{policy}.csv'):
        model = request['model']
        for group in (model, 'all'):
            delays[policy, group].append(float(request['latency_s']))
            counts[policy, group] += 1
            met[policy, group] += int(request['met'])

groups = ('pointnet', 'mobilenet_v2', 'resnet50', 'vit_b_16', 'llama_3_2_1b', 'all')

start(1320, 908)
left, right = 110, 1270
for x, color, name in (
    (554, BASELINE, '基准调度策略'),
    (847, OPTIMIZED, '本项目调度策略'),
):
    box(x, 40, 29, 22, color, 1)
    label(x + 41, 51, name, 24, anchor='start')

latency_top, latency_bottom = 87, 379
rate_top, rate_bottom = 550, 797
group_width = (right - left) / len(groups)


def latency_y(value):
    return latency_bottom - (latency_bottom - latency_top) * log10(value) / log10(120)


def rate_y(value):
    return rate_bottom - (rate_bottom - rate_top) * value / 1.12


for title, top, bottom, position, ticks in (
    ('平均响应延迟（秒）', latency_top, latency_bottom, latency_y, (1, 2, 5, 10, 20, 50, 100)),
    ('服务截止时间满足率（%）', rate_top, rate_bottom, rate_y, (0, 0.25, 0.5, 0.75, 1)),
):
    label(left, top - 36, title, 25, anchor='start')
    for tick in ticks:
        y = position(tick)
        line(left, y, right, y, 1.2, GRID)
        tick_text = f'{tick:g}' if position is latency_y else f'{tick * 100:g}'
        label(left - 12, y, tick_text, 23, color=MUTED, anchor='end')
    line(right - group_width, top, right - group_width, bottom, 1.2, GRID, '5 5')
    line(left, top, left, bottom, 1.6)
    line(left, bottom, right, bottom, 1.6)

for index, (name, key) in enumerate(zip((*MODELS, '全部请求'), groups)):
    center = left + group_width * (index + 0.5)
    for offset, policy, color in zip((-39, 39), policies, (BASELINE, OPTIMIZED)):
        x = center + offset
        latency = mean(delays[policy, key])
        rate = met[policy, key] / counts[policy, key]
        for y, bottom, value_label in (
            (latency_y(latency), latency_bottom, f'{latency:.2f}'),
            (rate_y(rate), rate_bottom, f'{rate:.0%}'),
        ):
            if y < bottom:
                box(x - 31, y, 62, bottom - y, color, 1.2)
            box(x - 34, y - 29, 68, 24, 'white', 0)
            label(x, y - 17, value_label, 23, key == 'all')
    label(center, latency_bottom + 34, name, 25, key == 'all')
    label(center, rate_bottom + 34, name, 25, key == 'all')
label(660, latency_bottom + 82, '（1）五模型混合请求的平均响应延迟', 30, True)
line(52, 491, 1268, 491, 1.2, GRID)
label(660, rate_bottom + 82, '（2）五模型混合请求的服务截止时间满足率', 30, True)
export('fig05_scheduling')
