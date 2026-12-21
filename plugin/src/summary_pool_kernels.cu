#include "summary_pool_kernels.h"

#include "kernel_common.h"

namespace mae
{
namespace
{
constexpr int kPoolChunk = 64; // pixels per partial sum

// Floats per (chunk, query) of the partial sums: the channels, then the weights' sum, padded so
// that every row starts on a 32-byte boundary.
__host__ __device__ __forceinline__ size_t partRow(int c) { return static_cast<size_t>(c) + 8; }

inline int chunksOf(SummaryPoolParams const& p) { return (p.h * p.w + kPoolChunk - 1) / kPoolChunk; }

// 1. The weights of every pixel, [pixels, q]: a thread takes eight queries of a pixel.
__global__ void kPoolWeights(__half const* logits, __half const* mask, float* weights, int pixels, int q)
{
    unsigned const i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const groups = static_cast<unsigned>(q) / 8, pixel = i / groups;
    if (pixel >= static_cast<unsigned>(pixels)) return;
    int const first = static_cast<int>(i % groups) * 8;
    float l[8], w[8];
    unpack8(ld16(logits + static_cast<size_t>(pixel) * q + first), l);
    float const m = __half2float(mask[pixel]);
#pragma unroll
    for (int k = 0; k < 8; ++k) w[k] = (first + k < q / 2 ? m : 1.0f - m) / (1.0f + expf(-l[k]));
    float* const at = weights + static_cast<size_t>(pixel) * q + first;
    Quad<float>::store(at, 0, make_float4(w[0], w[1], w[2], w[3]));
    Quad<float>::store(at, 4, make_float4(w[4], w[5], w[6], w[7]));
}

// 2. Partial sums over chunks of pixels: a thread takes eight channels of a query in a chunk
// (and with the first eight the sum of the weights).
__global__ void kPoolPartial(__half const* feature, float const* weights, float* part, int pixels, int q, int c)
{
    unsigned const i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const groups = static_cast<unsigned>(c) / 8, perChunk = static_cast<unsigned>(q) * groups;
    unsigned const chunk = i / perChunk, rest = i % perChunk;
    int const begin = static_cast<int>(chunk) * kPoolChunk;
    if (begin >= pixels) return;
    int const end = min(begin + kPoolChunk, pixels);
    int const query = static_cast<int>(rest / groups), first = static_cast<int>(rest % groups) * 8;
    float sum[8], area = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum[k] = 0.0f;
    for (int pixel = begin; pixel < end; ++pixel)
    {
        float const w = weights[static_cast<size_t>(pixel) * q + query];
        float f[8];
        unpack8(ld16(feature + static_cast<size_t>(pixel) * c + first), f);
#pragma unroll
        for (int k = 0; k < 8; ++k) sum[k] = fmaf(w, f[k], sum[k]);
        area += w;
    }
    float* const row = part + (static_cast<size_t>(chunk) * q + query) * partRow(c);
    Quad<float>::store(row, first, make_float4(sum[0], sum[1], sum[2], sum[3]));
    Quad<float>::store(row, first + 4, make_float4(sum[4], sum[5], sum[6], sum[7]));
    if (first == 0) row[c] = area;
}

// 3. A thread per number of the result adds up its partial sums, chunk after chunk, and those of
// its query's weights, which every thread of the query adds up the same way.
__global__ void kPoolCombine(float const* part, float const* sums, float* total, float* values, int chunks, int q, int c)
{
    unsigned const i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const query = i / static_cast<unsigned>(c + 1);
    if (query >= static_cast<unsigned>(q)) return;
    int const channel = static_cast<int>(i % static_cast<unsigned>(c + 1));
    float sum = 0.0f, area = 0.0f;
    for (int k = 0; k < chunks; ++k)
    {
        float const* const row = part + (static_cast<size_t>(k) * q + query) * partRow(c);
        sum += row[channel];
        area += row[c];
    }
    size_t const at = static_cast<size_t>(query) * (c + 1);
    float const value = sums[at + channel] + sum;
    total[at + channel] = value;
    if (channel < c) values[static_cast<size_t>(query) * c + channel] = value / (sums[at + c] + area + 1e-4f);
}

unsigned blocksFor(size_t threads) { return static_cast<unsigned>((threads + 255) / 256); }
} // namespace

char const* summaryPoolUnsupported(SummaryPoolParams const& p)
{
    if (p.h < 1 || p.w < 1 || p.q < 8 || p.c < 8) return "MaeSummaryPool: empty input";
    if (p.q % 8 != 0 || p.c % 8 != 0) return "MaeSummaryPool: queries and channels must be multiples of 8";
    if (p.q > 1024 || p.c > 4096) return "MaeSummaryPool: at most 1024 queries and 4096 channels";
    return nullptr;
}

size_t summaryPoolWorkspace(SummaryPoolParams const& p)
{
    size_t const weights = static_cast<size_t>(p.h) * p.w * p.q;
    size_t const part = static_cast<size_t>(chunksOf(p)) * p.q * partRow(p.c);
    return (weights + part) * sizeof(float);
}

int summaryPoolEnqueue(SummaryPoolParams const& p, SummaryPoolTensors const& t, void* workspace, cudaStream_t stream)
{
    int const pixels = p.h * p.w, chunks = chunksOf(p);
    float* const weights = static_cast<float*>(workspace);
    float* const part = weights + static_cast<size_t>(pixels) * p.q;
    kPoolWeights<<<blocksFor(static_cast<size_t>(pixels) * (p.q / 8)), 256, 0, stream>>>(
        static_cast<__half const*>(t.logits), static_cast<__half const*>(t.mask), weights, pixels, p.q);
    kPoolPartial<<<blocksFor(static_cast<size_t>(chunks) * p.q * (p.c / 8)), 256, 0, stream>>>(
        static_cast<__half const*>(t.feature), weights, part, pixels, p.q, p.c);
    kPoolCombine<<<blocksFor(static_cast<size_t>(p.q) * (p.c + 1)), 256, 0, stream>>>(part, t.sums, t.total, t.values,
        chunks, p.q, p.c);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
