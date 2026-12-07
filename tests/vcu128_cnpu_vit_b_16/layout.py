"""Pack each NCHW image into the MXU's patch projection input rows."""

IMAGE = 224
PATCH = 16
CHANNELS = 3
GRID = IMAGE // PATCH
PATCH_WIDTH = CHANNELS * PATCH * PATCH
PATCHES = GRID * GRID
IMAGE_BYTES = CHANNELS * IMAGE * IMAGE * 2


def pack_patches(raw):
    if len(raw) != IMAGE_BYTES:
        raise ValueError("truncated ViT input")
    src = memoryview(raw)
    rows = []
    for y in range(0, IMAGE, PATCH):
        for x in range(0, IMAGE, PATCH):
            for c in range(CHANNELS):
                for dy in range(PATCH):
                    start = ((c * IMAGE + y + dy) * IMAGE + x) * 2
                    rows.append(src[start:start + PATCH * 2])
    return b"".join(rows)
