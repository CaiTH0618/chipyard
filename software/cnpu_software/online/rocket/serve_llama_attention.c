#include "assets.h"

#if SERVE_HAS_LLAMA
#include "serve_llama_attention.h"
#include "cnpu_contract.h"

enum { LD, MXU, VPU, ST, STREAMS };
enum { Q, K, V, OUT, LUT };
/* GQA assigns two KV heads to each core. Even at the maximum context,
 * the score matrix fits in private Scratchpad alongside two K/V panels. */
enum {
    PANEL = 128, BATCH = 4, HEADS = 4, WIDTH = 128, BEAT = 32,
    QUERY_PITCH = 4096, CACHE_PITCH = 1024, MAX_KEYS = 1024, MAX_ROWS = 32,
    LANES = BATCH * HEADS, SCORE_PITCH = LANES * 2, SCORES = LANES * WIDTH,
    RESULT = SCORES + MAX_KEYS * SCORE_PITCH, PARTIAL = RESULT + LANES * WIDTH,
    TABLE = PARTIAL + 2 * LANES * WIDTH, TABLE_BYTES = 1056, CACHE = TABLE + TABLE_BYTES,
    PREFIX_BYTES = CNPU_PROGRAM_HEADER_BYTES + STREAMS * CNPU_PROGRAM_ENTRY_BYTES,
    GROUPS_PER_CORE = 2, MAX_QUERIES = GROUPS_PER_CORE * (MAX_ROWS / BATCH),
    MAX_PANELS = (MAX_KEYS + PANEL - 1) / PANEL,
    /* Allow 15 MXU words per panel and 14 VPU words per key plus the query prologue. */
    SMALL_WORDS = MAX_QUERIES * (2 * MAX_PANELS * 15 + 4),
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

static void dma(unsigned stream, unsigned region, unsigned addend, unsigned local, unsigned bytes,
                unsigned rows, unsigned bus_pitch)
{
    struct dma_record record = {0, local, bytes, rows, bytes / BEAT, bus_pitch / BEAT};
    unsigned size = rows == 1 ? 16 : 24;
    __builtin_memcpy(descriptors + descriptor_bytes, &record, size);
    bindings[dma_count++] = (struct dma_binding){descriptor_bytes, region, addend};
    emit(stream, CNPU_DMA_COPY_FIRST + (rows > 1), descriptor_bytes);
    descriptor_bytes += size;
}

static void mxu(unsigned a, unsigned b, unsigned c, const uint32_t config[11])
{
    for (unsigned i = 0; i < 11; ++i)
        emit(MXU, CNPU_MXU_CFG, (i + 1) | (uint64_t)config[i] << 8);
    emit(MXU, CNPU_MXU_RUN, (a >> 1) | (uint64_t)(b >> 1) << 18 | (uint64_t)(c >> 1) << 36);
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
            dma(LD, Q, row * QUERY_PITCH + group * HEADS * WIDTH, 0, HEADS * WIDTH, batch, QUERY_PITCH);
            for (unsigned phase = K; phase <= V; ++phase) {
                for (unsigned first = 0; first < keys; first += PANEL) {
                    unsigned count = smaller(keys - first, PANEL);
                    unsigned local = CACHE + (loads % 2) * PANEL * WIDTH;
                    if (loads >= 2)
                        wait_for(LD, MXU, loads - 1);
                    dma(LD, phase, first * CACHE_PITCH + group * WIDTH, local, WIDTH, count, CACHE_PITCH);
                    emit(LD, CNPU_POST, 0);
                    wait_for(MXU, LD, ++loads);
                    unsigned scores = SCORES + first * SCORE_PITCH;
                    if (phase == K) {
                        const uint32_t config[] = {WIDTH, 2, WIDTH, 2, count | lanes << 16,
                                                   WIDTH / 2, SCORE_PITCH, 0, 0, 0, 0};
                        mxu(local, 0, scores, config);
                    } else {
                        if (!first)
                            wait_for(MXU, VPU, queries + 1);
                        unsigned last = first + count == keys;
                        /* Preserve FP32 partial results until the final V panel. */
                        const uint32_t config[] = {2, SCORE_PITCH, 2, WIDTH, lanes | (WIDTH / 2) << 16,
                                                   count, last ? WIDTH : 2 * WIDTH,
                                                   (first ? 4u : 0u) | (last ? 0u : 8u),
                                                   first ? PARTIAL : 0, 2 * WIDTH, 0};
                        mxu(scores, local, last ? RESULT : PARTIAL, config);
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

void llama_attention_bind(uintptr_t work, const uint32_t offsets[4])
{
    for (unsigned role = 0; role < 4; ++role) {
        unsigned kv_offset = role * GROUPS_PER_CORE * WIDTH;
        const unsigned head_offsets[] = {kv_offset * HEADS, kv_offset, kv_offset, kv_offset * HEADS};
        /* The LUT is invariant and is the first descriptor. */
        for (unsigned i = 1; i < dma_count; ++i) {
            const struct dma_binding *binding = &bindings[i];
            unsigned region = binding->region;
            uint64_t address = work + offsets[region] + head_offsets[region] + binding->addend;
            __builtin_memcpy(images[role] + descriptor_base + binding->offset, &address, 8);
        }
    }
}
#endif
