import csv
from math import log10

from common import ROOT, box, label, line

RESULTS = ROOT.parent / 'software/cnpu_software/experiments/prototype/results'
MODELS = ('PointNet', 'MobileNetV2', 'ResNet50', 'ViT-B/16', 'Llama 3.2 1B')
BASELINE = '#426fa9'
OPTIMIZED = '#c66a29'
GREEN = '#23624e'
MUTED = '#4e5b66'
GRID = '#d4dce2'


def read_rows(path):
    with (RESULTS / path).open(newline='') as source:
        return list(csv.DictReader(source))


def grouped_bars(title, x_title, y_title, ticks, groups, log=False):
    left, right, top, bottom = 109, 1150, 116, 443
    colors = (BASELINE, OPTIMIZED)

    label(600, 34, title, 31, True)
    label(left, 84, y_title, 24, anchor='start')
    label((left + right) / 2, 512, x_title, 24)

    scale = log10 if log else float
    minimum = scale(ticks[0])
    span = scale(ticks[-1]) - minimum

    def position(value):
        return bottom - (bottom - top) * (scale(value) - minimum) / span

    for tick in ticks:
        y = position(tick)
        line(left, y, right, y, 1.2, GRID)
        label(left - 12, y, f'{tick:g}', 22, color=MUTED, anchor='end')
    line(left, top, left, bottom, 1.7)
    line(left, bottom, right, bottom, 1.7)

    for index, (name, values) in enumerate(groups):
        center = left + (right - left) * (index + 0.5) / len(groups)
        width, offset = (68, 43) if len(groups) > 2 else (116, 79)
        for x, value, color in zip((center - offset, center + offset), values, colors):
            y = position(value)
            box(x - width / 2, y, width, bottom - y, color, 1.2)
        label(center, 476, name, 25)
