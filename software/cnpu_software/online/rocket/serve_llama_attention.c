#include "assets.h"

#include "serve_llama_attention.h"
#include "cnpu_contract.h"

#ifndef CNPU_ATTENTION_SHAPES
#define CNPU_ATTENTION_SHAPES 0
#endif
#ifndef CNPU_ATTENTION_FUSE_DECODE
#define CNPU_ATTENTION_FUSE_DECODE 1
#endif
#ifndef CNPU_ATTENTION_PREFETCH
#define CNPU_ATTENTION_PREFETCH 1
#endif

_Static_assert(CNPU_ATTENTION_SHAPES >= 0 && CNPU_ATTENTION_SHAPES <= 3, "attention shape policy");

enum { LD, MXU, VPU, ST, STREAMS };
enum { Q, K, V, OUT, LUT };
/* GQA assigns two KV heads to each core. Even at the maximum context,
 * the score matrix fits in private Scratchpad alongside two K/V panels. */
enum {
    PANEL = 128, BATCH = 4, HEADS = 4, WIDTH = 128, BEAT = 32,
    QUERY_PITCH = 4096, CACHE_PITCH = 1024, MAX_KEYS = 1024, MAX_ROWS = 32,
    LANES = BATCH * HEADS, SCORE_PITCH = CNPU_SHAPED_MXU ? 64 : LANES * 2,
    Q_BYTES = WIDTH / 2 * LANES * 2, SCORES = CNPU_SHAPED_MXU ? 2 * (WIDTH / 2) * SCORE_PITCH : LANES * WIDTH,
    RESULT = SCORES + MAX_KEYS * SCORE_PITCH, PARTIAL = RESULT + LANES * WIDTH,
    TABLE = PARTIAL + 2 * LANES * WIDTH, TABLE_BYTES = 1056, CACHE = (TABLE + TABLE_BYTES + 63) & ~63,
    PREFIX_BYTES = CNPU_PROGRAM_HEADER_BYTES + STREAMS * CNPU_PROGRAM_ENTRY_BYTES,
    GROUPS_PER_CORE = 2, MAX_QUERIES = GROUPS_PER_CORE * (MAX_ROWS / BATCH),
    MAX_PANELS = (MAX_KEYS + PANEL - 1) / PANEL,
    /* Allow 15 MXU words per panel and 14 VPU words per key plus the query prologue. */
    SMALL_WORDS = MAX_QUERIES * (2 * MAX_PANELS * 16 + 8),
    VECTOR_WORDS = MAX_QUERIES * (MAX_KEYS * 14 + 16),
    MAX_DMAS = MAX_QUERIES * (2 + 2 * MAX_PANELS) + 1,
    MAX_IMAGE = PREFIX_BYTES + 8 * (VECTOR_WORDS + 3 * SMALL_WORDS) + 24 * MAX_DMAS,
};
_Static_assert(CACHE + 2 * PANEL * WIDTH <= 128 * 1024, "attention Scratchpad footprint");

struct dma_record {
    uint64_t bus;
    uint32_t local, bytes;
    uint16_t rows, local_pitch;
    uint32_t bus_pitch;
};
_Static_assert(sizeof(struct dma_record) == 24, "DMA descriptor layout");

struct dma_binding { uint32_t offset, region, addend; };
static uint64_t small[3][SMALL_WORDS], vector_words[VECTOR_WORDS];
static uint64_t *const streams[] = {small[0], small[1], vector_words, small[2]};
static unsigned words[STREAMS], dma_count, descriptor_bytes;
static struct dma_binding bindings[MAX_DMAS];
static _Alignas(64) uint8_t descriptors[MAX_DMAS * 24], images[4][(MAX_IMAGE + 63) & ~63];
static unsigned descriptor_base;
#if CNPU_SHAPED_MXU
static unsigned packed_rows, packed_prefix;
static _Alignas(64) uint64_t packed_q[8][MAX_ROWS / BATCH][WIDTH / 2][BATCH];
static _Alignas(64) uint16_t packed_k[8][MAX_PANELS][WIDTH / 2][PANEL];
_Static_assert(sizeof(packed_k) == LLAMA_PACKED_K_BYTES, "packed K cache size");
#endif

static unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }

static void emit(unsigned stream, unsigned op, uint64_t payload)
{
    streams[stream][words[stream]++] = (payload << 8) | op;
}

static void wait_for(unsigned stream, unsigned producer, unsigned count)
{
    if (count)
        emit(stream, CNPU_WAIT, producer | (uint64_t)count << 24);
}

static void dma_pitched(unsigned stream, unsigned region, unsigned addend, unsigned local, unsigned bytes,
                        unsigned rows, unsigned local_pitch, unsigned bus_pitch)
{
    struct dma_record record = {0, local, bytes, rows, local_pitch / BEAT, bus_pitch / BEAT};
    unsigned size = rows == 1 ? 16 : 24;
    __builtin_memcpy(descriptors + descriptor_bytes, &record, size);
    bindings[dma_count++] = (struct dma_binding){descriptor_bytes, region, addend};
    emit(stream, CNPU_DMA_COPY_FIRST + (rows > 1), descriptor_bytes);
    descriptor_bytes += size;
}

static void dma(unsigned stream, unsigned region, unsigned addend, unsigned local, unsigned bytes,
                unsigned rows, unsigned bus_pitch)
{
    dma_pitched(stream, region, addend, local, bytes, rows, bytes, bus_pitch);
}

static void mxu(unsigned a, unsigned b, unsigned c, const uint32_t config[11], unsigned shape)
{
    for (unsigned i = 0; i < (CNPU_SHAPED_MXU ? 10u : 11u); ++i)
        emit(MXU, CNPU_MXU_CFG, (i + 1) | (uint64_t)config[i] << 8);
    unsigned op = CNPU_SHAPED_MXU ? CNPU_MXU_RUN_SHAPED : CNPU_MXU_RUN;
    emit(MXU, op, (a >> 1) | (uint64_t)(b >> 1) << 18 | (uint64_t)(c >> 1) << 36 |
          (uint64_t)shape << 54);
}

static unsigned shape_for(unsigned phase, unsigned lanes)
{
    if (!CNPU_SHAPED_MXU || !CNPU_ATTENTION_SHAPES)
        return 0;
    if (CNPU_ATTENTION_SHAPES >= 2)
        return CNPU_ATTENTION_SHAPES - 1;
    if (phase == K)
        return lanes <= 4 ? CNPU_MXU_SHAPE_32X4 : CNPU_MXU_SHAPE_8X16;
    return lanes <= 4 ? CNPU_MXU_SHAPE_4X32 : CNPU_MXU_SHAPE_8X16;
}

static void vec(unsigned op, unsigned dst, unsigned lanes, unsigned operand, unsigned wide)
{
    emit(VPU, op, dst | lanes << 6 | wide << 22 | (uint64_t)operand << 24);
}

static void softmax(unsigned keys, unsigned lanes)
{
    vec(CNPU_VLD, 1, lanes, SCORES, 0);
    for (unsigned i = 1; i < keys; ++i) {
        vec(CNPU_VLD, 0, lanes, SCORES + i * SCORE_PITCH, 0);
        vec(CNPU_VMAX, 1, lanes, 1, 0);
    }
    vec(CNPU_VCVT, 4, lanes, 1, 1);
    vec(CNPU_VFILL, 2, lanes, 0, 1);
    vec(CNPU_VFILL, 3, 1, 0x3e000000, 1);
    for (unsigned i = 0; i < keys; ++i) {
        unsigned address = SCORES + i * SCORE_PITCH;
        vec(CNPU_VLD, 0, lanes, address, 0);
        vec(CNPU_VSUB, 6, lanes, (4 << 6) | (1 << 12), 1);
        vec(CNPU_VMUL, 6, lanes, 6 | (3 << 6) | (1 << 14), 1);
        vec(CNPU_VCVT, 0, lanes, 6 | (1 << 6), 0);
        vec(CNPU_VFLUT, 0, lanes, 0, 0);
        vec(CNPU_VADD, 2, lanes, 2 | (1 << 13), 1);
        vec(CNPU_VST, 0, lanes, address, 0);
    }
    vec(CNPU_VRSQRT, 5, lanes, 2, 1);
    vec(CNPU_VMUL, 5, lanes, 5 | (5 << 6), 1);
    for (unsigned i = 0; i < keys; ++i) {
        unsigned address = SCORES + i * SCORE_PITCH;
        vec(CNPU_VLD, 0, lanes, address, 0);
        vec(CNPU_VCVT, 6, lanes, 0, 1);
        vec(CNPU_VMUL, 6, lanes, 6 | (5 << 6), 1);
        vec(CNPU_VCVT, 0, lanes, 6 | (1 << 6), 0);
        vec(CNPU_VST, 0, lanes, address, 0);
    }
}

#if CNPU_SHAPED_MXU
static void build_decode(unsigned keys)
{
    unsigned loads = 0, products = 0;
    dma(LD, LUT, 0, TABLE, TABLE_BYTES, 1, 0);
    /* Share the softmax instruction stream across two independent head groups.
     * PV reads both sets of probabilities and writes only the rows for its V group. */
    for (unsigned phase = K; phase <= V; ++phase) {
        for (unsigned group = 0; group < GROUPS_PER_CORE; ++group) {
            unsigned query = group * WIDTH / 2 * SCORE_PITCH;
            if (phase == K)
                dma_pitched(LD, Q, group * (MAX_ROWS / BATCH) * Q_BYTES, query,
                            LANES * 2, WIDTH / 2, SCORE_PITCH, LANES * 2);
            for (unsigned first = 0; first < keys; first += PANEL) {
                unsigned count = smaller(keys - first, PANEL);
                unsigned local = CACHE + (loads % 2) * PANEL * WIDTH;
                unsigned score = SCORES + first * SCORE_PITCH;
                unsigned pitch = (count * 2 + 63) & ~63u;
                if (!CNPU_ATTENTION_PREFETCH)
                    wait_for(LD, MXU, products);
                else if (loads >= 2)
                    wait_for(LD, MXU, loads - 1);
                if (phase == K) {
                    unsigned offset = (group * MAX_PANELS + first / PANEL) * PANEL * WIDTH;
                    dma(LD, K, offset, local, pitch == PANEL * 2 ? PANEL * WIDTH : pitch,
                        pitch == PANEL * 2 ? 1 : WIDTH / 2, PANEL * 2);
                } else {
                    dma(LD, V, first * CACHE_PITCH + group * WIDTH, local, WIDTH, count, CACHE_PITCH);
                }
                emit(LD, CNPU_POST, 0);
                wait_for(MXU, LD, ++loads);
                if (phase == K) {
                    const uint32_t config[] = {2, pitch, 2, SCORE_PITCH, count | HEADS << 16,
                                               WIDTH / 2, SCORE_PITCH, 0, 0, 0, 0};
                    mxu(local, query, score + group * HEADS * 2, config, shape_for(K, HEADS));
                } else {
                    if (!first) {
                        if (!group)
                            wait_for(MXU, VPU, 1);
                        else
                            wait_for(MXU, ST, group);
                    }
                    unsigned last = first + count == keys;
                    const uint32_t config[] = {2, SCORE_PITCH, 2, WIDTH,
                                               (GROUPS_PER_CORE * HEADS) | (WIDTH / 2) << 16,
                                               count, last ? WIDTH : 2 * WIDTH,
                                               (first ? 4u : 0u) | (last ? 0u : 8u),
                                               first ? PARTIAL : 0, 2 * WIDTH, 0};
                    mxu(score, local, last ? RESULT : PARTIAL, config, shape_for(V, HEADS));
                }
                emit(MXU, CNPU_POST, 0);
                ++products;
            }
            if (phase == V) {
                wait_for(ST, MXU, products);
                dma(ST, OUT, group * HEADS * WIDTH, RESULT + group * HEADS * WIDTH,
                    HEADS * WIDTH, 1, 0);
                emit(ST, CNPU_POST, 0);
            }
        }
        if (phase == K) {
            wait_for(VPU, MXU, products);
            vec(CNPU_VFLUT_LOAD, 0, 0, TABLE, 0);
            softmax(keys, GROUPS_PER_CORE * HEADS);
            emit(VPU, CNPU_POST, 0);
        }
    }
}
#endif

static void build(unsigned prefix, unsigned rows)
{
    unsigned queries = 0, products = 0, loads = 0;
    for (unsigned group = 0; group < GROUPS_PER_CORE; ++group) {
        for (unsigned row = 0; row < rows; row += BATCH) {
            unsigned batch = smaller(rows - row, BATCH), lanes = batch * HEADS;
            /* Fetch only the union of the queries' causal ranges. */
            unsigned keys = prefix + row + batch;
            wait_for(LD, ST, queries);
            if (!queries)
                dma(LD, LUT, 0, TABLE, TABLE_BYTES, 1, 0);
            if (CNPU_SHAPED_MXU)
                dma_pitched(LD, Q, (group * (MAX_ROWS / BATCH) + row / BATCH) * Q_BYTES,
                            0, LANES * 2, WIDTH / 2, SCORE_PITCH, LANES * 2);
            else
                dma(LD, Q, row * QUERY_PITCH + group * HEADS * WIDTH, 0, HEADS * WIDTH, batch, QUERY_PITCH);
            for (unsigned phase = K; phase <= V; ++phase) {
                for (unsigned first = 0; first < keys; first += PANEL) {
                    unsigned count = smaller(keys - first, PANEL);
                    unsigned local = CACHE + (loads % 2) * PANEL * WIDTH;
                    if (!CNPU_ATTENTION_PREFETCH)
                        wait_for(LD, MXU, products);
                    else if (loads >= 2)
                        wait_for(LD, MXU, loads - 1);
                    if (CNPU_SHAPED_MXU && phase == K) {
                        unsigned offset = (group * MAX_PANELS + first / PANEL) * PANEL * WIDTH;
                        unsigned pitch = (count * 2 + 63) & ~63u;
                        if (pitch == PANEL * 2)
                            dma(LD, K, offset, local, PANEL * WIDTH, 1, 0);
                        else
                            dma(LD, K, offset, local, pitch, WIDTH / 2, PANEL * 2);
                    } else
                        dma(LD, phase, first * CACHE_PITCH + group * WIDTH, local, WIDTH, count, CACHE_PITCH);
                    emit(LD, CNPU_POST, 0);
                    wait_for(MXU, LD, ++loads);
                    unsigned scores = SCORES + first * SCORE_PITCH;
                    if (phase == K) {
                        const uint32_t config[] = {
                            CNPU_SHAPED_MXU ? 2 : WIDTH, CNPU_SHAPED_MXU ? (count * 2 + 63) & ~63u : 2,
                            CNPU_SHAPED_MXU ? 2 : WIDTH, CNPU_SHAPED_MXU ? SCORE_PITCH : 2,
                            count | lanes << 16, WIDTH / 2, SCORE_PITCH, 0, 0, 0, 0};
                        mxu(local, 0, scores, config, shape_for(K, lanes));
                    } else {
                        if (!first)
                            wait_for(MXU, VPU, queries + 1);
                        unsigned last = first + count == keys;
                        /* Preserve FP32 partial results until the final V panel. */
                        const uint32_t config[] = {2, SCORE_PITCH, 2, WIDTH, lanes | (WIDTH / 2) << 16,
                                                   count, last ? WIDTH : 2 * WIDTH,
                                                   (first ? 4u : 0u) | (last ? 0u : 8u),
                                                   first ? PARTIAL : 0, 2 * WIDTH, 0};
                        mxu(scores, local, last ? RESULT : PARTIAL, config, shape_for(V, lanes));
                    }
                    emit(MXU, CNPU_POST, 0);
                    ++products;
                }
                if (phase == K) {
                    wait_for(VPU, MXU, products);
                    if (!queries)
                        vec(CNPU_VFLUT_LOAD, 0, 0, TABLE, 0);
                    for (unsigned i = 1; i < batch; ++i) {
                        vec(CNPU_VFILL, 0, i * HEADS, 0xfc00, 0);
                        vec(CNPU_VST, 0, i * HEADS, SCORES + (prefix + row + i) * SCORE_PITCH, 0);
                    }
                    softmax(keys, lanes);
                    emit(VPU, CNPU_POST, 0);
                }
            }
            wait_for(ST, MXU, products);
            dma(ST, OUT, row * QUERY_PITCH + group * HEADS * WIDTH,
                RESULT, HEADS * WIDTH, batch, QUERY_PITCH);
            emit(ST, CNPU_POST, 0);
            ++queries;
        }
    }
}

int llama_attention_prepare(unsigned prefix, unsigned rows, uintptr_t lut, struct image core[4])
{
    if (!rows || rows > MAX_ROWS || prefix > MAX_KEYS - rows)
        return 10;
    for (unsigned i = 0; i < STREAMS; ++i)
        words[i] = 0;
    dma_count = descriptor_bytes = 0;
#if CNPU_SHAPED_MXU
    packed_rows = rows;
    packed_prefix = prefix;
    if (CNPU_ATTENTION_FUSE_DECODE && rows == 1)
        build_decode(prefix + 1);
    else
#endif
        build(prefix, rows);
    descriptor_base = PREFIX_BYTES;
    for (unsigned stream = 0; stream < STREAMS; ++stream)
        descriptor_base += words[stream] * 8;
    const uint32_t header[] = {CNPU_PROGRAM_MAGIC, STREAMS << 16, CNPU_PROGRAM_HEADER_BYTES, CNPU_PROGRAM_TAG};
    __builtin_memcpy(images[0], header, sizeof(header));
    unsigned offset = PREFIX_BYTES;
    for (unsigned stream = 0; stream < STREAMS; ++stream) {
        const uint32_t entry[] = {stream + 1, offset, words[stream] * 8, 0};
        __builtin_memcpy(images[0] + CNPU_PROGRAM_HEADER_BYTES + stream * CNPU_PROGRAM_ENTRY_BYTES, entry, sizeof(entry));
        for (unsigned i = 0; i < words[stream]; ++i) {
            uint64_t word = streams[stream][i];
            unsigned op = word & 255;
            if (op == CNPU_DMA_COPY_FIRST || op == CNPU_DMA_COPY_FIRST + 1)
                word += (uint64_t)descriptor_base << 8;
            __builtin_memcpy(images[0] + offset + i * 8, &word, sizeof(word));
        }
        offset += words[stream] * 8;
    }
    for (unsigned i = 0; i < descriptor_bytes; i += 8) {
        uint64_t word;
        __builtin_memcpy(&word, descriptors + i, 8);
        __builtin_memcpy(images[0] + offset + i, &word, 8);
    }
    unsigned size = descriptor_base + descriptor_bytes;
    for (unsigned role = 0; role < 4; ++role) {
        if (role)
            for (unsigned i = 0; i < size; i += 8) {
                uint64_t word;
                __builtin_memcpy(&word, images[0] + i, 8);
                __builtin_memcpy(images[role] + i, &word, 8);
            }
        __builtin_memcpy(images[role] + descriptor_base, &lut, 8);
        core[role] = (struct image){images[role], size};
    }
    return 0;
}

static void bind_attention(uintptr_t work, const uint32_t offsets[4], uintptr_t k_panels,
                           unsigned first_key)
{
#if CNPU_SHAPED_MXU
    const uint16_t *q = (const uint16_t *)(work + offsets[Q]);
    const uint16_t *k = (const uint16_t *)(work + offsets[K]);
    uint16_t (*panels)[MAX_PANELS][WIDTH / 2][PANEL] = (void *)k_panels;
    for (unsigned group = 0; group < 8; ++group) {
        for (unsigned row = 0; row < packed_rows; ++row) {
            const uint16_t *source = q + row * (QUERY_PITCH / 2) + group * HEADS * (WIDTH / 2);
            uint64_t (*destination)[BATCH] = packed_q[group][row / BATCH];
            unsigned query = row % BATCH;
            /* Each query contributes four adjacent head values to the K slice. */
            for (unsigned dim = 0; dim < WIDTH / 2; ++dim)
                destination[dim][query] = (uint64_t)source[dim] |
                                          (uint64_t)source[dim + WIDTH / 2] << 16 |
                                          (uint64_t)source[dim + WIDTH] << 32 |
                                          (uint64_t)source[dim + 3 * WIDTH / 2] << 48;
        }
        for (unsigned key = first_key; key < packed_prefix + packed_rows; ++key)
            for (unsigned dim = 0; dim < WIDTH / 2; ++dim)
                panels[group][key / PANEL][dim][key % PANEL] =
                    k[key * (CACHE_PITCH / 2) + group * (WIDTH / 2) + dim];
    }
#else
    (void)k_panels;
    (void)first_key;
#endif
    for (unsigned role = 0; role < 4; ++role) {
        unsigned kv_offset = role * GROUPS_PER_CORE * WIDTH;
        const unsigned head_offsets[] = {kv_offset * HEADS, kv_offset, kv_offset, kv_offset * HEADS};
        /* The LUT is invariant and is the first descriptor. */
        for (unsigned i = 1; i < dma_count; ++i) {
            const struct dma_binding *binding = &bindings[i];
            unsigned region = binding->region;
            uint64_t address = work + offsets[region] + head_offsets[region] + binding->addend;
#if CNPU_SHAPED_MXU
            if (region == Q)
                address = (uintptr_t)packed_q[role * GROUPS_PER_CORE] + binding->addend;
            else if (region == K)
                address = (uintptr_t)panels[role * GROUPS_PER_CORE] + binding->addend;
#endif
            __builtin_memcpy(images[role] + descriptor_base + binding->offset, &address, 8);
        }
    }
}

void llama_attention_bind(uintptr_t work, const uint32_t offsets[4])
{
#if CNPU_SHAPED_MXU
    bind_attention(work, offsets, (uintptr_t)packed_k, 0);
#else
    bind_attention(work, offsets, 0, 0);
#endif
}

#if CNPU_SHAPED_MXU
void llama_attention_bind_cached(uintptr_t work, const uint32_t offsets[4],
                                 void *k_panels, unsigned *packed_through)
{
    bind_attention(work, offsets, (uintptr_t)k_panels, smaller(packed_prefix, *packed_through));
    *packed_through = packed_prefix + packed_rows;
}
#endif

#if CNPU_SHAPED_MXU && defined(CNPU_ATTENTION_TRACE)
void llama_attention_packed(const void **q, unsigned *q_bytes, const void **k, unsigned *k_bytes)
{
    *q = packed_q;
    *q_bytes = sizeof(packed_q);
    *k = packed_k;
    *k_bytes = sizeof(packed_k);
}
#endif
