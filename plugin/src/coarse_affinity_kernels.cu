// The low-resolution matching pass on tensor cores. See coarse_affinity_kernels.h.
//
// How the work is laid out. The products are computed 16 queries x 16 memory locations at a time
// (a "group" of queries against a "tile" of locations). A block keeps the memory side of a few
// tiles in its shared memory and lets every group pass by them: per group a warp loads the
// query's side once and multiplies it with each of the block's tiles. The blocks are as many as
// the device runs at once and each gets the same number of (tile, group) pairs, a stretch of the
// list of all pairs ordered by tile; where a stretch ends inside a tile, the block before takes
// the lower groups of that tile and the block after the higher ones. A block whose stretch has
// more tiles than it can hold goes through the groups once per helping of tiles ("round").
// Within a block the warps take groups from a common counter, so that a warp is never idle.
//
// In shared memory a tile's features lie location after location, at a stride that is 8 FP16
// numbers more than a multiple of 16: the threads of a warp then read a fragment of the product's
// memory side from 32 different banks. (Channel after channel, or at a stride of a multiple of
// 64 numbers, they all want the same few banks and the loads take several times as long.)
#include "coarse_affinity_kernels.h"

#include "kernel_common.h"

#include <mma.h>

#include <atomic>
#include <cstdint>

namespace mae
{
namespace
{
using namespace nvcuda;

constexpr unsigned kAll = 0xffffffffu;
constexpr int kCk = 64;             // key channels: four fragments of 16
constexpr int kHi = 2 * kCk;        // per query: 16 a, 16 b for each 16 channels
constexpr int kRowFast = kHi + 16;  // ... then -bsq, -penalty / 64 and 14 zeros
constexpr int kRowExact = kRowFast + kHi; // ... then the remainders of a and b, in the order of the first part
constexpr float kDamp = 0.0625f;    // weights = exp(S - reference) * kDamp
constexpr float kClamp = 12.5f;     // S - reference up to here is stored as it is: exp(12.5) / 16 < FP16's largest
constexpr float kLn2 = 0.693147181f;
constexpr int kTileF = 24;          // stride of a warp's 16 x 16 scratch tile, in elements
constexpr int kMaxBlocks = 384;
constexpr int kWarps = 8;           // of a block of the third kernel: two blocks to an SM
constexpr int kWarpsFirst = 16;     // of a block of the second: one to an SM

typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> FragB;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FragC;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, __half> FragH;

struct Plan
{
    int h, w, s, h0, w0;
    int numQ, groups;                    // coarse cells, and groups of 16 of them
    int m, frames;                       // locations of the memory table, frames of the bank
    int tiles, blocks, rounds, perRound; // third kernel: tiles of 16 locations, grid, rounds of a block, tiles of a round
    int step, wq, tilesA, slicesT, slicesG, roundsA, perRoundA; // second kernel; wq = sampled cells of a coarse row
    int ldA;                             // FP16 numbers per query in the table of the query's terms
    int selLogits;                       // the selection arrives before its sigmoid
    float invSqrt, penalty;
};

// The stretch of (tile, group) pairs of a block: tiles t0..t1, of t0 the groups from g0 on and of
// t1 those below g1.
struct Share
{
    int t0, g0, t1, g1;
    bool any;
};

__host__ __device__ __forceinline__ Share shareOf(int block, int blocks, int tiles, int groups)
{
    long long const units = static_cast<long long>(tiles) * groups;
    long long const u0 = units * block / blocks, u1 = units * (block + 1) / blocks;
    Share s;
    s.any = u1 > u0;
    s.t0 = static_cast<int>(u0 / groups);
    s.g0 = static_cast<int>(u0 % groups);
    s.t1 = s.any ? static_cast<int>((u1 - 1) / groups) : s.t0;
    s.g1 = s.any ? static_cast<int>((u1 - 1) % groups) + 1 : s.g0;
    return s;
}

__device__ __forceinline__ float ldh(__half const* p, size_t i) { return __half2float(p[i]); }

// A float as an unsigned number of the same order, for atomicMax; 0 is below every float.
__device__ __forceinline__ unsigned ordered(float f)
{
    unsigned const bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float fromOrdered(unsigned u)
{
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}

// ---- 1. the query's side ----------------------------------------------------------------------
// One warp per coarse cell, two channels per thread. With sel and key the averages over the cell
// (of the selection itself: its sigmoid is taken first where it arrives without):
// a = -16 sel, b = 2 key sel (and their FP16 remainders), bsq = sum over the channels of sel key^2.
template <typename TQ>
__global__ void kTerms(TQ const* key, TQ const* sel, __half* aTab, float* bsq, unsigned* top, Plan p)
{
    int const q = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (q >= p.groups * 16) return;
    __half* const row = aTab + static_cast<size_t>(q) * p.ldA;
    bool const exact = p.ldA == kRowExact;
    int const y0 = (q / p.w0) * p.s, x0 = (q % p.w0) * p.s;
    int const y1 = min(y0 + p.s, p.h), x1 = min(x0 + p.s, p.w);
    float const inv = q < p.numQ ? 1.0f / static_cast<float>((y1 - y0) * (x1 - x0)) : 0.0f;
    size_t const plane = static_cast<size_t>(p.h) * p.w;
    float sq = 0.0f;
#pragma unroll
    for (int e = 0; e < 2; ++e)
    {
        int const c = lane + 32 * e;
        float ks = 0.0f, ss = 0.0f;
        if (q < p.numQ)
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                {
                    size_t const at = c * plane + static_cast<size_t>(y) * p.w + x;
                    ks += ldT(key, at);
                    ss += selectionOf(ldT(sel, at), p.selLogits);
                }
        ks *= inv;
        ss *= inv;
        float const a = -16.0f * ss, b = 2.0f * ks * ss;
        sq += ss * ks * ks;
        int const at = (c >> 4) * 32 + (c & 15);
        __half const ah = __float2half(a), bh = __float2half(b);
        row[at] = ah;
        row[at + 16] = bh;
        if (exact)
        {
            row[kRowFast + at] = __float2half(a - __half2float(ah));
            row[kRowFast + at + 16] = __float2half(b - __half2float(bh));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(kAll, sq, o);
    if (lane == 0)
    {
        bsq[q] = sq;
        top[q] = 0; // the second kernel raises it
    }
    if (lane < 16) row[kHi + lane] = __float2half(lane == 0 ? -sq : lane == 1 ? p.penalty * (-1.0f / 64.0f) : 0.0f);
}

// ---- 2. a reference for every row --------------------------------------------------------------
// The largest similarity of every query over the sampled locations, to a few tenths: the features
// carry the location's scale, so that the product is the similarity itself and FP16 accumulators
// can hold it.
//   per sampled location: scale mem^2 / 16 [64], scale mem [64], scale, 64 flag, zeros [22]
// Here the groups are cut into `slicesG` ranges as well and a block has a stretch of tiles for
// one range of groups: with few tiles in all, a block that let every group pass by would spend
// its time fetching the queries' side, not multiplying.
template <int NA>
__global__ void kPeak(__half const* aTab, __half const* table, unsigned* top, Plan p)
{
    constexpr int kLd = 2 * kCk + 24;
    extern __shared__ __align__(32) unsigned char sRaw[];
    __half* const sB = reinterpret_cast<__half*>(sRaw);
    int* const sNext = reinterpret_cast<int*>(sRaw + static_cast<size_t>(kLd) * 16 * NA * sizeof(__half));
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = lane >> 1, half = lane & 1;
    __half* const tile = reinterpret_cast<__half*>(sNext + 8) + warp * (16 * 24);
    int const column = blockIdx.x / p.slicesT;
    int const gLo = static_cast<int>(static_cast<long long>(p.groups) * column / p.slicesG);
    int const groups = static_cast<int>(static_cast<long long>(p.groups) * (column + 1) / p.slicesG) - gLo;
    Share const sh = shareOf(blockIdx.x % p.slicesT, p.slicesT, p.tilesA, groups);
    if (!sh.any) return;
    int const perFrame = p.h0 * p.wq;
    for (int r = 0; r < p.roundsA; ++r)
    {
        int const tb = sh.t0 + r * p.perRoundA, n = min(p.perRoundA, sh.t1 + 1 - tb);
        if (n <= 0) break;
        for (int i = threadIdx.x; i < (kCk + 1) * 16 * n; i += blockDim.x)
        {
            int const c = i / (16 * n), l = i % (16 * n);
            int const v = tb * 16 + l, f = v / perFrame, rem = v % perFrame, y = rem / p.wq;
            int const x = (rem % p.wq) * p.step + (y & 1) * (p.step >> 1);
            bool const in = f < p.frames && x < p.w0;
            size_t const loc = static_cast<size_t>(f) * p.numQ + static_cast<size_t>(y) * p.w0 + x;
            float const scale = in ? ldh(table, static_cast<size_t>(kCk) * p.m + loc) * p.invSqrt : 0.0f;
            __half* const at = sB + static_cast<size_t>(l) * kLd;
            if (c < kCk)
            {
                float const k = in ? ldh(table, static_cast<size_t>(c) * p.m + loc) : 0.0f;
                at[c] = __float2half(scale * k * k * 0.0625f);
                at[kCk + c] = __float2half(scale * k);
            }
            else
            {
                at[2 * kCk] = __float2half(scale);
                at[2 * kCk + 1] = __float2half(in ? ldh(table, static_cast<size_t>(kCk + 1) * p.m + loc) * 64.0f : 64.0f);
#pragma unroll
                for (int e = 2; e < 24; ++e) at[2 * kCk + e] = __float2half(0.0f);
            }
        }
        if (threadIdx.x == 0) *sNext = 0;
        __syncthreads();
        for (;;)
        {
            int g = 0;
            if (lane == 0) g = atomicAdd(sNext, 1);
            g = __shfl_sync(kAll, g, 0);
            if (g >= groups) break;
            int const jb = (tb == sh.t0 && g < sh.g0) ? 1 : 0;
            int const je = n - ((tb + n - 1 == sh.t1 && g >= sh.g1) ? 1 : 0);
            if (jb >= je) continue;
            FragH acc[NA];
#pragma unroll
            for (int j = 0; j < NA; ++j) wmma::fill_fragment(acc[j], __float2half(0.0f));
            __half const* const q = aTab + static_cast<size_t>(gLo + g) * 16 * p.ldA;
            // One fragment of the query's side at a time: the nine of a group are the terms in
            // mem^2 and in mem of each 16 channels, and the one in the scale and the flag.
#pragma unroll
            for (int part = 0; part < 9; ++part)
            {
                int const kb = part >> 1, second = part & 1;
                FragA x;
                wmma::load_matrix_sync(x, q + (kb < 4 ? kb * 32 + second * 16 : kHi), p.ldA);
#pragma unroll
                for (int j = 0; j < NA; ++j)
                    if (j >= jb && j < je)
                    {
                        FragB f;
                        wmma::load_matrix_sync(f,
                            sB + static_cast<size_t>(j * 16) * kLd + (kb < 4 ? kb * 16 + second * kCk : 2 * kCk), kLd);
                        wmma::mma_sync(acc[j], x, f, acc[j]);
                    }
            }
            FragH mx;
#pragma unroll
            for (int i = 0; i < mx.num_elements; ++i)
            {
                float t = -65000.0f;
#pragma unroll
                for (int j = 0; j < NA; ++j)
                    if (j >= jb && j < je) t = fmaxf(t, __half2float(acc[j].x[i]));
                mx.x[i] = __float2half(t);
            }
            wmma::store_matrix_sync(tile, mx, 24, wmma::mem_row_major);
            __syncwarp();
            float v[8];
            unpack8(ld16(tile + row * 24 + half * 8), v);
            float best = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
            best = fmaxf(best, __shfl_xor_sync(kAll, best, 1));
            __syncwarp();
            if (half == 0 && best > -60000.0f && best < 60000.0f) atomicMax(top + (gLo + g) * 16 + row, ordered(best));
        }
        __syncthreads();
    }
}

// ---- 3. the weights ---------------------------------------------------------------------------
//   per location: mem^2 / 16 [64], mem [64], (the remainder of mem^2 / 16 [64],) padding [8]
// `side` gets, per round of a block and row, the sum of the weights written and the power of two
// they were scaled down by.
template <int NB, bool LOW>
__global__ void kWeights(__half const* aTab, float const* bsq, __half const* table, unsigned const* ref, __half* out,
    float2* side, Plan p)
{
    constexpr int kLd = (LOW ? 3 : 2) * kCk + 8;
    constexpr int kWarpBytes = 16 * kTileF * 4 + (LOW ? 16 * 24 * 2 : 0);
    extern __shared__ __align__(32) unsigned char sRaw[];
    __half* const sB = reinterpret_cast<__half*>(sRaw);
    float* const sScale = reinterpret_cast<float*>(sRaw + static_cast<size_t>(kLd) * 16 * NB * sizeof(__half));
    float* const sFlag = sScale + 16 * NB;
    int* const sNext = reinterpret_cast<int*>(sFlag + 16 * NB);
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = lane >> 1, half = lane & 1;
    float* const tileF = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(sNext + 8) + warp * kWarpBytes);
    __half* const tileH = reinterpret_cast<__half*>(tileF + 16 * kTileF);
    Share const sh = shareOf(blockIdx.x, p.blocks, p.tiles, p.groups);
    size_t const rows = static_cast<size_t>(p.groups) * 16;
    for (int r = 0; r < p.rounds; ++r)
    {
        float2* const slab = side + (static_cast<size_t>(blockIdx.x) * p.rounds + r) * rows;
        int const tb = sh.t0 + r * p.perRound, n = sh.any ? min(p.perRound, sh.t1 + 1 - tb) : 0;
        if (n <= 0)
        {
            for (int i = threadIdx.x; i < p.groups * 16; i += blockDim.x) slab[i] = make_float2(0.0f, 0.0f);
            continue;
        }
        for (int i = threadIdx.x; i < kCk * 16 * n; i += blockDim.x)
        {
            int const c = i / (16 * n), l = i % (16 * n), loc = tb * 16 + l;
            float const k = loc < p.m ? ldh(table, static_cast<size_t>(c) * p.m + loc) : 0.0f;
            float const k2 = k * k * 0.0625f;
            __half const hi = __float2half(k2);
            __half* const at = sB + static_cast<size_t>(l) * kLd;
            at[c] = hi;
            at[kCk + c] = __float2half(k);
            if (LOW) at[2 * kCk + c] = __float2half(k2 - __half2float(hi));
        }
        for (int l = threadIdx.x; l < 16 * n; l += blockDim.x)
        {
            int const loc = tb * 16 + l;
            bool const in = loc < p.m;
            sScale[l] = in ? ldh(table, static_cast<size_t>(kCk) * p.m + loc) * p.invSqrt : 0.0f;
            sFlag[l] = in ? ldh(table, static_cast<size_t>(kCk + 1) * p.m + loc) * p.penalty : p.penalty;
        }
        if (threadIdx.x == 0) *sNext = 0;
        __syncthreads();
        for (;;)
        {
            int g = 0;
            if (lane == 0) g = atomicAdd(sNext, 1);
            g = __shfl_sync(kAll, g, 0);
            if (g >= p.groups) break;
            int const jb = (tb == sh.t0 && g < sh.g0) ? 1 : 0;
            int const je = n - ((tb + n - 1 == sh.t1 && g >= sh.g1) ? 1 : 0);
            int const q = g * 16 + row;
            if (jb >= je)
            {
                if (half == 0) slab[q] = make_float2(0.0f, 0.0f);
                continue;
            }
            FragC acc[NB];
            FragH low[NB];
#pragma unroll
            for (int j = 0; j < NB; ++j)
            {
                wmma::fill_fragment(acc[j], 0.0f);
                if (LOW) wmma::fill_fragment(low[j], __float2half(0.0f));
            }
            __half const* const qa = aTab + static_cast<size_t>(g) * 16 * p.ldA;
            // The terms in mem^2 of 16 channels, then those in mem: the query's fragments of one
            // are in registers at a time, which leaves room for more tiles.
#pragma unroll
            for (int part = 0; part < 8; ++part)
            {
                int const kb = part >> 1, second = part & 1;
                FragA hi, lo;
                wmma::load_matrix_sync(hi, qa + kb * 32 + second * 16, p.ldA);
                if (LOW) wmma::load_matrix_sync(lo, qa + kRowFast + kb * 32 + second * 16, p.ldA);
#pragma unroll
                for (int j = 0; j < NB; ++j)
                    if (j >= jb && j < je)
                    {
                        __half const* const b = sB + static_cast<size_t>(j * 16) * kLd + kb * 16;
                        FragB f;
                        wmma::load_matrix_sync(f, b + second * kCk, kLd);
                        wmma::mma_sync(acc[j], hi, f, acc[j]);
                        if (LOW)
                        {
                            wmma::mma_sync(low[j], lo, f, low[j]);
                            if (!second)
                            {
                                wmma::load_matrix_sync(f, b + 2 * kCk, kLd);
                                wmma::mma_sync(low[j], hi, f, low[j]);
                            }
                        }
                    }
            }
            // Where nothing sampled holds data (or nothing was sampled) any reference will do.
            float const base = bsq[q], found = fromOrdered(ref[q]);
            float const top = (found > -0.5f * p.penalty && found < 3.0e38f) ? found : 0.0f;
            float shift = 0.0f, expo = 0.0f, total = 0.0f;
            for (int attempt = 0; attempt < 2; ++attempt)
            {
                float most = -3.0e38f;
                total = 0.0f;
#pragma unroll
                for (int j = 0; j < NB; ++j)
                    if (j >= jb && j < je)
                    {
                        wmma::store_matrix_sync(tileF, acc[j], kTileF, wmma::mem_row_major);
                        if (LOW) wmma::store_matrix_sync(tileH, low[j], 24, wmma::mem_row_major);
                        __syncwarp();
                        float4 const* const mine = reinterpret_cast<float4 const*>(tileF + row * kTileF + half * 8);
                        float4 const v0 = mine[0], v1 = mine[1];
                        float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                        if (LOW)
                        {
                            float lo[8];
                            unpack8(ld16(tileH + row * 24 + half * 8), lo);
#pragma unroll
                            for (int i = 0; i < 8; ++i) v[i] += lo[i];
                        }
                        float4 const* const sc = reinterpret_cast<float4 const*>(sScale + j * 16 + half * 8);
                        float4 const* const fl = reinterpret_cast<float4 const*>(sFlag + j * 16 + half * 8);
                        float4 const c0 = sc[0], c1 = sc[1], f0 = fl[0], f1 = fl[1];
                        float const scale[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                        float const flag[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
                        __syncwarp();
                        float w[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                        {
                            float const d = scale[i] * (v[i] - base) - flag[i] - top;
                            most = fmaxf(most, d);
                            w[i] = __half2float(__float2half(__expf(fminf(d - shift, kClamp)) * kDamp));
                            total += w[i];
                        }
                        int const loc = (tb + j) * 16 + half * 8;
                        if (q < p.numQ && loc < p.m) st16(out + static_cast<size_t>(q) * p.m + loc, pack8(w));
                    }
                total += __shfl_xor_sync(kAll, total, 1);
                most = fmaxf(most, __shfl_xor_sync(kAll, most, 1));
                // A row whose weights do not fit: once more, scaled down by a power of two.
                float const need = most > kClamp ? fminf(ceilf((most - kClamp) * (1.0f / kLn2)), 1.0e6f) : 0.0f;
                if (attempt == 1 || !__any_sync(kAll, need > 0.0f)) break;
                expo = need;
                shift = need * kLn2;
            }
            if (half == 0) slab[q] = make_float2(total, expo);
        }
        __syncthreads();
    }
}

// ---- 4. the factors ---------------------------------------------------------------------------
// One warp per row: the sum of what the blocks wrote of it, and one over it. A row of which a
// block scaled its part down, or whose sum is above kCoarseMaxSum, is brought to one scale first:
// every part is multiplied by the power of two it is short of.
__device__ __forceinline__ float scaled(float v, float by) { return ldexpf(v, static_cast<int>(by)); }

__global__ void kFinish(float2 const* side, __half* out, float* factor, Plan p)
{
    int const q = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (q >= p.numQ) return;
    int const slabs = p.blocks * p.rounds;
    size_t const rows = static_cast<size_t>(p.groups) * 16;
    float sum = 0.0f, expo = 0.0f;
    for (int s = lane; s < slabs; s += 32)
    {
        float2 const v = side[s * rows + q];
        if (v.y > expo)
        {
            sum = scaled(sum, expo - v.y);
            expo = v.y;
        }
        sum += v.y < expo ? scaled(v.x, v.y - expo) : v.x;
    }
    float top = expo;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(kAll, top, o));
    if (expo < top) sum = scaled(sum, expo - top);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(kAll, sum, o);
    float extra = 0.0f;
    if (sum > kCoarseMaxSum) extra = fminf(ceilf(log2f(sum * (1.0f / kCoarseMaxSum))), 1.0e6f);
    if (top > 0.0f || extra > 0.0f)
    {
        float const target = top + extra;
        sum = scaled(sum, -extra);
        long long const units = static_cast<long long>(p.tiles) * p.groups;
        int const g = q >> 4;
        for (int t = lane; t < p.tiles; t += 32)
        {
            long long const u = static_cast<long long>(t) * p.groups + g;
            int const b = static_cast<int>(((u + 1) * p.blocks - 1) / units);
            int const t0 = static_cast<int>((units * b / p.blocks) / p.groups);
            float const by = side[(static_cast<size_t>(b) * p.rounds + (t - t0) / p.perRound) * rows + q].y - target;
            if (by >= 0.0f) continue;
#pragma unroll
            for (int part = 0; part < 2; ++part)
            {
                int const loc = t * 16 + part * 8;
                if (loc >= p.m) continue;
                __half* const at = out + static_cast<size_t>(q) * p.m + loc;
                float v[8];
                unpack8(ld16(at), v);
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = scaled(v[i], by);
                st16(at, pack8(v));
            }
        }
    }
    if (lane == 0) factor[q] = (sum > 0.0f && sum < 3.0e38f) ? 1.0f / sum : 0.0f;
}

// ---- launching --------------------------------------------------------------------------------
std::atomic<int> gSms{0}, gTiles{0}, gTilesFirst{0}, gStep{0}, gStages{0};

struct Device
{
    int sms;
    int sharedPerSm;    // bytes of shared memory of an SM
    int sharedPerBlock; // and of a block
};

Device device()
{
    static Device const found = [] {
        Device d{64, 64 * 1024, 48 * 1024};
        int id = 0, value = 0;
        if (cudaGetDevice(&id) != cudaSuccess) return d;
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, id) == cudaSuccess && value > 0) d.sms = value;
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerMultiprocessor, id) == cudaSuccess && value > 0)
            d.sharedPerSm = value;
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlockOptin, id) == cudaSuccess && value > 0)
            d.sharedPerBlock = value;
        return d;
    }();
    Device d = found;
    if (int const n = gSms.load()) d.sms = n;
    return d;
}

size_t sharedFirst(int na)
{
    return static_cast<size_t>(2 * kCk + 24) * 16 * na * 2 + 32 + static_cast<size_t>(kWarpsFirst) * 16 * 24 * 2;
}

size_t sharedWeights(int nb, bool low)
{
    return static_cast<size_t>((low ? 3 : 2) * kCk + 8) * 16 * nb * 2 + static_cast<size_t>(2) * 16 * nb * 4 + 32
        + static_cast<size_t>(kWarps) * (16 * kTileF * 4 + (low ? 16 * 24 * 2 : 0));
}

// Registers of a thread of a kernel, or a number too large to launch if the device does not say.
template <typename K>
int registersOf(K kernel)
{
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess ? attributes.numRegs : 1 << 20;
}

template <int NB, bool LOW>
int weightsRegisters()
{
    static int const n = registersOf(kWeights<NB, LOW>);
    return n;
}

template <int NA>
int peakRegisters()
{
    static int const n = registersOf(kPeak<NA>);
    return n;
}

int peakRegisters(int na) { return na == 4 ? peakRegisters<4>() : na == 8 ? peakRegisters<8>() : peakRegisters<12>(); }

int weightsRegisters(int nb, bool low)
{
    switch (nb)
    {
    case 4: return low ? weightsRegisters<4, true>() : weightsRegisters<4, false>();
    case 5: return low ? weightsRegisters<5, true>() : weightsRegisters<5, false>();
    case 6: return low ? weightsRegisters<6, true>() : weightsRegisters<6, false>();
    default: return low ? weightsRegisters<8, true>() : weightsRegisters<8, false>();
    }
}

constexpr int kTileChoices[] = {4, 5, 6, 8};
constexpr int kTileChoicesFirst[] = {4, 8, 12};
constexpr int kRegistersPerSm = 65536;

// The most tiles any block's stretch touches.
int widestShare(int blocks, int tiles, int groups)
{
    int most = 1;
    for (int b = 0; b < blocks; ++b)
    {
        Share const s = shareOf(b, blocks, tiles, groups);
        if (s.any && s.t1 - s.t0 + 1 > most) most = s.t1 - s.t0 + 1;
    }
    return most;
}

// How a block goes through a stretch of `widest` tiles: in as few rounds as the largest kernel
// that fits the device allows, the tiles spread evenly over them (a round with few tiles would
// still fetch every query), with the smallest kernel that holds a round's tiles.
struct Rounds
{
    int kernel, rounds, perRound;
};

template <typename Fits>
Rounds roundsFor(int const* choices, int count, int widest, int forced, Fits fits)
{
    int most = 0;
    for (int i = 0; i < count; ++i)
        if (fits(choices[i])) most = choices[i];
    if (most == 0) most = choices[0];
    for (int i = 0; i < count; ++i)
        if (forced && choices[i] == forced) most = forced;
    Rounds r;
    r.rounds = (widest + most - 1) / most;
    r.perRound = (widest + r.rounds - 1) / r.rounds;
    r.kernel = most;
    for (int i = count - 1; i >= 0; --i)
        if (choices[i] >= r.perRound && (fits(choices[i]) || choices[i] == most)) r.kernel = choices[i];
    if (forced) r.kernel = most;
    return r;
}

struct Launch
{
    Plan plan;
    int nb, na;
};

Launch launchOf(CoarseParams const& c)
{
    Device const dev = device();
    Launch l{};
    Plan& p = l.plan;
    p.h = c.h;
    p.w = c.w;
    p.s = c.s;
    p.h0 = (c.h + c.s - 1) / c.s;
    p.w0 = (c.w + c.s - 1) / c.s;
    p.numQ = p.h0 * p.w0;
    p.groups = (p.numQ + 15) / 16;
    p.m = c.locations;
    p.frames = c.frames;
    p.ldA = c.exact ? kRowExact : kRowFast;
    p.invSqrt = 0.125f; // 1 / sqrt(kCk)
    p.penalty = c.penalty;
    p.selLogits = c.selLogits;

    bool const low = c.exact != 0;
    p.tiles = (p.m + 15) / 16;
    long long const units = static_cast<long long>(p.tiles) * p.groups;
    p.blocks = static_cast<int>(units < 2 * dev.sms ? units : 2 * dev.sms);
    if (p.blocks > kMaxBlocks) p.blocks = kMaxBlocks;
    int const widest = widestShare(p.blocks, p.tiles, p.groups);
    // Two blocks to an SM, with some room: at the very limit of an SM's registers or shared
    // memory the second block did not always fit (measured: half the speed).
    Rounds const main = roundsFor(kTileChoices, 4, widest, gTiles.load(), [&](int nb) {
        size_t const shared = sharedWeights(nb, low);
        return 2 * shared * 100 <= static_cast<size_t>(dev.sharedPerSm) * 94 && shared <= static_cast<size_t>(dev.sharedPerBlock)
            && 2 * kWarps * 32 * weightsRegisters(nb, low) * 100 <= kRegistersPerSm * 94;
    });
    l.nb = main.kernel;
    p.perRound = main.perRound;
    p.rounds = main.rounds;

    int const step = gStep.load();
    p.step = step == 1 || step == 2 ? step : 4;
    p.wq = (p.w0 + p.step - 1) / p.step;
    p.tilesA = (p.frames * p.h0 * p.wq + 15) / 16;
    auto const fitsFirst = [&](int na) {
        return sharedFirst(na) <= static_cast<size_t>(dev.sharedPerBlock) && kWarpsFirst * 32 * peakRegisters(na) <= kRegistersPerSm;
    };
    int most = kTileChoicesFirst[0];
    for (int na : kTileChoicesFirst)
        if (fitsFirst(na)) most = na;
    if (int const forced = gTilesFirst.load()) most = forced;
    // One block to an SM. As many ranges of groups as leave a block's stretch of tiles short
    // enough to hold at once, without leaving SMs idle or a block with fewer groups than warps.
    int const budget = dev.sms < kMaxBlocks ? dev.sms : kMaxBlocks;
    p.slicesG = 1;
    for (int c = 2; c <= budget && p.groups / c >= kWarpsFirst; ++c)
    {
        int const across = budget / c;
        if (c * across * 100 >= budget * 94 && p.tilesA <= (most - 1) * across) p.slicesG = c;
    }
    long long const unitsA = static_cast<long long>(p.tilesA) * (p.groups / p.slicesG);
    p.slicesT = budget / p.slicesG;
    if (p.slicesT > unitsA) p.slicesT = static_cast<int>(unitsA);
    if (p.slicesT < 1) p.slicesT = 1;
    int widestA = 1;
    for (int groups = p.groups / p.slicesG; groups <= (p.groups + p.slicesG - 1) / p.slicesG; ++groups)
    {
        int const w = widestShare(p.slicesT, p.tilesA, groups);
        if (w > widestA) widestA = w;
    }
    Rounds const first = roundsFor(kTileChoicesFirst, 3, widestA, gTilesFirst.load(), fitsFirst);
    l.na = first.kernel;
    p.perRoundA = first.perRound;
    p.roundsA = first.rounds;
    return l;
}

// The most rounds of blocks there can be, on any device: blocks * rounds <= tiles / 4 + 1.5 blocks.
size_t mostSlabs(int tiles) { return static_cast<size_t>(tiles) / 4 + static_cast<size_t>(kMaxBlocks) * 3 / 2 + 2; }

struct Scratch
{
    __half* aTab;
    float* bsq;
    unsigned* top;
    float2* side;
    size_t bytes;
};

Scratch scratchOf(CoarseParams const& c, void* workspace)
{
    size_t const groups = (static_cast<size_t>((c.h + c.s - 1) / c.s) * ((c.w + c.s - 1) / c.s) + 15) / 16, rows = groups * 16;
    auto const up = [](size_t v) { return (v + 255) / 256 * 256; };
    size_t const table = up(rows * kRowExact * sizeof(__half)), sums = up(rows * sizeof(float));
    size_t const peaks = up(rows * sizeof(unsigned));
    size_t const sides = up(rows * mostSlabs((c.locations + 15) / 16) * sizeof(float2));
    auto* const base = static_cast<unsigned char*>(workspace);
    Scratch s;
    s.aTab = reinterpret_cast<__half*>(base);
    s.bsq = reinterpret_cast<float*>(base + table);
    s.top = reinterpret_cast<unsigned*>(base + table + sums);
    s.side = reinterpret_cast<float2*>(base + table + sums + peaks);
    s.bytes = table + sums + peaks + sides;
    return s;
}

template <typename K>
bool allowShared(K kernel, size_t bytes)
{
    return bytes <= 48 * 1024
        || cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) == cudaSuccess;
}

template <int NA>
bool launchPeak(Scratch const& s, CoarseTensors const& t, Plan const& p, cudaStream_t stream)
{
    size_t const shared = sharedFirst(NA);
    static bool const allowed = allowShared(kPeak<NA>, shared);
    if (!allowed) return false;
    kPeak<NA><<<p.slicesT * p.slicesG, kWarpsFirst * 32, shared, stream>>>(s.aTab, static_cast<__half const*>(t.table), s.top, p);
    return true;
}

template <int NB, bool LOW>
bool launchWeights(Scratch const& s, CoarseTensors const& t, Plan const& p, cudaStream_t stream)
{
    size_t const shared = sharedWeights(NB, LOW);
    static bool const allowed = allowShared(kWeights<NB, LOW>, shared);
    if (!allowed) return false;
    kWeights<NB, LOW><<<p.blocks, kWarps * 32, shared, stream>>>(s.aTab, s.bsq, static_cast<__half const*>(t.table), s.top,
        static_cast<__half*>(t.weights), s.side, p);
    return true;
}
} // namespace

char const* coarseUnsupported(CoarseParams const& p)
{
    int const locations = p.locations;
    if (p.ck != kCk) return "MaeCoarseAffinity is written for 64 key channels";
    if (p.h < 1 || p.w < 1 || p.s < 1 || p.frames < 1) return "MaeCoarseAffinity: sizes must be positive";
    long long const cells = static_cast<long long>((p.h + p.s - 1) / p.s) * ((p.w + p.s - 1) / p.s);
    if (cells > (1 << 24)) return "MaeCoarseAffinity: too many coarse cells";
    if (locations % 8 != 0) return "MaeCoarseAffinity: the memory table must have a multiple of 8 locations";
    if (locations < p.frames * cells || locations > (1 << 26)) return "MaeCoarseAffinity: the memory table does not match the grid";
    if (!(p.penalty > 0.0f) || p.penalty > 4.0e6f) return "MaeCoarseAffinity: penalty out of range";
    return nullptr;
}

size_t coarseWorkspaceSize(CoarseParams const& p) { return scratchOf(p, nullptr).bytes; }

void coarseTuning(int sms, int tiles, int tilesFirst, int step, int stages)
{
    gSms.store(sms);
    gTiles.store(tiles);
    gTilesFirst.store(tilesFirst);
    gStep.store(step);
    gStages.store(stages);
}

int coarseEnqueue(CoarseParams const& c, CoarseTensors const& t, void* workspace, cudaStream_t stream)
{
    Launch const l = launchOf(c);
    Plan const& p = l.plan;
    Scratch const s = scratchOf(c, workspace);
    if (static_cast<size_t>(p.blocks) * p.rounds > mostSlabs(p.tiles)) return static_cast<int>(cudaErrorInvalidValue);
    int const stages = gStages.load() ? gStages.load() : 15;
    bool ok = true;
    if (stages & 1)
    {
        int const blocks = (p.groups * 16 + 7) / 8;
        if (c.qHalf)
            kTerms<__half><<<blocks, 256, 0, stream>>>(static_cast<__half const*>(t.key),
                static_cast<__half const*>(t.selection), s.aTab, s.bsq, s.top, p);
        else
            kTerms<float><<<blocks, 256, 0, stream>>>(static_cast<float const*>(t.key),
                static_cast<float const*>(t.selection), s.aTab, s.bsq, s.top, p);
    }
    if (stages & 2)
        ok = l.na == 4 ? launchPeak<4>(s, t, p, stream) : l.na == 8 ? launchPeak<8>(s, t, p, stream) : launchPeak<12>(s, t, p, stream);
    if (ok && (stages & 4))
    {
        bool const low = c.exact != 0;
#define MAE_WEIGHTS(nb) (low ? launchWeights<nb, true>(s, t, p, stream) : launchWeights<nb, false>(s, t, p, stream))
        ok = l.nb == 4 ? MAE_WEIGHTS(4) : l.nb == 5 ? MAE_WEIGHTS(5) : l.nb == 6 ? MAE_WEIGHTS(6) : MAE_WEIGHTS(8);
#undef MAE_WEIGHTS
    }
    if (ok && (stages & 8))
        kFinish<<<(p.numQ + 7) / 8, 256, 0, stream>>>(s.side, static_cast<__half*>(t.weights), t.factors, p);
    if (!ok) return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
