#include "uncertainty_kernels.h"

#include "kernel_common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mma.h>

using namespace nvcuda;

namespace mae
{
namespace
{
constexpr int kU = 64; // channels of the first layer: four fragments of 16
constexpr int kM = 32; // of the second: two
// shift [64], wm [64], b2 [32], the second convolution [9][32], b3; in the weights padded to 16
constexpr int kConstants = 2 * kU + 10 * kM + 1;
constexpr int kConstantsPadded = (kConstants + 15) / 16 * 16;
constexpr int kBurst = 12; // pieces of 16 bytes a thread asks for before it uses the first
constexpr float kHalfMax = 65504.0f;

// Fragments are loaded from addresses that are multiples of 32 bytes, with strides that are
// multiples of 16 values, which is within what the tensor-core interface asks for.
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> FragRows;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> FragCols;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FragC;

// Where things are. The first layer's output is kept channel-last, 128 bytes a cell, cell (y, x)
// at ((y + 1) * wp + x + 1) * 64 inside a border of zeros one cell wide. The second kernel's
// output is nine planes of h rows, each row padded to a multiple of 16 cells.
struct Layout
{
    int cells;     // h * w
    int wp;        // w + 2
    int wq;        // w rounded up to 16
    int plane;     // h * wq
    int w2;        // offsets into the weights
    int constants; // ... of the rounded constants; what rounding left follows at kConstantsPadded
};

__host__ __device__ __forceinline__ int paddedCells(UncertaintyParams const& p)
{
    // 16 cells of the second kernel read 18 from the one before their first: past the end of a
    // row that is not a multiple of 16 wide, into the row below, and past the last row.
    return (p.h + 2) * (p.w + 2) + 16;
}

Layout layoutOf(UncertaintyParams const& p)
{
    Layout l{};
    l.cells = p.h * p.w;
    l.wp = p.w + 2;
    l.wq = (p.w + 15) / 16 * 16;
    l.plane = p.h * l.wq;
    l.w2 = p.u * p.cv;
    l.constants = l.w2 + 9 * p.m * p.u;
    return l;
}

__device__ __forceinline__ float constant(__half const* weights, Layout const& l, int i)
{
    return __half2float(weights[l.constants + i]) + __half2float(weights[l.constants + kConstantsPadded + i]);
}

// Eight FP16 values from any address.
__device__ __forceinline__ uint4 fetch8(__half const* p)
{
    unsigned short const* s = reinterpret_cast<unsigned short const*>(p);
    uint4 w;
    w.x = s[0] | (static_cast<unsigned>(s[1]) << 16);
    w.y = s[2] | (static_cast<unsigned>(s[3]) << 16);
    w.z = s[4] | (static_cast<unsigned>(s[5]) << 16);
    w.w = s[6] | (static_cast<unsigned>(s[7]) << 16);
    return w;
}

// The maps are small, so what these kernels wait for is memory, and how the loads are laid out
// decides the time. Three things, measured on an RTX 3080:
//   - a thread waits 0.05 to 0.4 us for values that are not in its SM's cache, and it waits at
//     the first instruction that uses one: loads that are asked for one after the other, each
//     used before the next, cost that time each; loads asked for together cost it once;
//   - a warp's load takes the SM about one cycle per 128 bytes of memory its lanes touch, so 32
//     lanes reading neighbouring pieces cost a few cycles and 32 lanes reading 32 cells cost 32;
//   - fragment loads of a 16 x 16 tile that lies across 16 rows of a table touch 16 lines.
// So every kernel copies what it multiplies into shared memory with loads of 16 bytes by
// neighbouring lanes, a batch at a time, and multiplies from there.

// Copies `count` pieces of 16 bytes into shared memory, all threads of the block together.
template <typename From, typename To>
__device__ __forceinline__ void burst(int count, From from, To to)
{
    for (int i = threadIdx.x; i < count; i += blockDim.x * kBurst)
    {
        uint4 got[kBurst];
#pragma unroll
        for (int k = 0; k < kBurst; ++k)
        {
            int const at = i + k * blockDim.x;
            if (at < count) got[k] = ld16(from(at));
        }
#pragma unroll
        for (int k = 0; k < kBurst; ++k)
        {
            int const at = i + k * blockDim.x;
            if (at < count) st16(to(at), got[k]);
        }
    }
}

// ---- 1: the first layer ------------------------------------------------------------------------
// What bounds this kernel is the memory it reads: 4 MB of values for the 68 x 120 grid, at the
// 0.8 GB per millisecond the card's memory delivers. The values arrive channel-first, so 64
// neighbouring cells of a channel are one line of 128 bytes, and a line that is asked for in
// pieces by several SMs is delivered to each of them.
//
// So a block (one per SM) takes a strip of 64 cells at a time, each line once, in rounds of 128
// channels (64 of `value` and of `last` each, with SUB). Four of its warps multiply: W1, which
// the block has copied into shared memory as the 16 x 16 blocks the fragments are, with 16 cells
// each. The other four fetch: while a round is multiplied they copy the next one into shared
// memory, eight pieces of 16 bytes a thread, so that memory and tensor cores both stay busy; and
// once per strip they fetch the two frames' terms and average them over the cells of the level:
// with S they take pieces of 8 cells of the full grid, S rows of them at once; without (S = 0: a
// step other than 1, 2 or 4, or maps that do not start and end at multiples of 16 bytes) value
// by value. Then a lane of the multiplying warps finishes one cell, eight channels of each
// fragment: the factor, the terms, the matte, relu. Cells on the edge of the map also write the
// zeros of the border next to them. The last strip starts early so that it is whole: its first
// cells then belong to the strip before. Where shared memory is short, or the map small, a strip
// is 32 or 16 cells, and two warps or one multiply.
constexpr int kAligned = 1; // `value` and `last`: 8 cells of a strip are 16 bytes at a multiple of 16

template <bool SUB, int S>
__global__ void kFirst(__half const* value, float const* factors, __half const* last, __half const* cur,
    __half const* prev, __half const* mask, __half const* weights, __half* x1, UncertaintyParams p, Layout l, int flags,
    int wide)
{
    constexpr int kRound = SUB ? 64 : 128; // channels of a round, of each tensor
    constexpr int kLoads = SUB ? 4 : 8;    // pieces a thread asks for at once, of each tensor
    extern __shared__ __align__(32) unsigned char shared[];
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const groups = p.cv / 16, perRow = p.cv / 8, span = 16 * wide;
    int const round = (SUB ? 2 : 1) * kRound * span; // FP16 values of a round
    __half* const staged = reinterpret_cast<__half*>(shared); // [4 groups of outputs][groups of inputs][16][16]
    float* const terms = reinterpret_cast<float*>(shared + static_cast<size_t>(kU) * p.cv * sizeof(__half)); // shift, wm
    // Two rounds: [groups of 16 channels, of `value` and then of `last`][16 cells][16 channels][16 cells]
    __half* const strip = reinterpret_cast<__half*>(terms + 2 * kU);
    float* const pooled = reinterpret_cast<float*>(strip + 2 * round);  // [64][cells of the strip]
    float* const sums = pooled + kU * span + warp * (SUB ? 512 : 256); // [16][16], twice with SUB

    int const strips = (l.cells + span - 1) / span, rounds = (p.cv + kRound - 1) / kRound;
    int const pieces = kRound * 2 * wide, shift = wide == 4 ? 3 : wide == 2 ? 2 : 1; // a piece: 8 cells of a channel
    bool const aligned = (flags & kAligned) != 0, worker = warp < wide;
    int const helper = threadIdx.x - 32 * wide, helpers = blockDim.x - 32 * wide;
    size_t const plane = static_cast<size_t>(p.fh) * p.fw;

    // Copies the channels from `k0` of the strip that starts at cell `first`: thread `me` of `crew`.
    auto fetch = [&](int first, int k0, __half* to0, int me, int crew) {
        if (aligned)
            for (int i0 = me; i0 < pieces; i0 += crew * kLoads)
            {
                uint4 a[kLoads], b[SUB ? kLoads : 1];
#pragma unroll
                for (int k = 0; k < kLoads; ++k)
                {
                    int const i = i0 + k * crew, c = k0 + (i >> shift);
                    if (i < pieces && c < p.cv)
                    {
                        size_t const from = static_cast<size_t>(c) * l.cells + first + (i & (2 * wide - 1)) * 8;
                        a[k] = ld16(value + from);
                        if (SUB) b[k] = ld16(last + from);
                    }
                }
#pragma unroll
                for (int k = 0; k < kLoads; ++k)
                {
                    int const i = i0 + k * crew, c = i >> shift, e = i & (2 * wide - 1);
                    if (i < pieces && k0 + c < p.cv)
                    {
                        __half* const to = to0 + (((c >> 4) * wide + (e >> 1)) * 16 + (c & 15)) * 16 + (e & 1) * 8;
                        st16(to, a[k]);
                        if (SUB) st16(to + kRound * span, b[k]);
                    }
                }
            }
        else
            for (int i = me; i < pieces && k0 + (i >> shift) < p.cv; i += crew)
            {
                int const c = i >> shift, e = i & (2 * wide - 1);
                size_t const from = static_cast<size_t>(k0 + c) * l.cells + first + e * 8;
                __half* const to = to0 + (((c >> 4) * wide + (e >> 1)) * 16 + (c & 15)) * 16 + (e & 1) * 8;
                st16(to, fetch8(value + from));
                if (SUB) st16(to + kRound * span, fetch8(last + from));
            }
    };

    burst(kU * perRow, [&](int i) { return weights + static_cast<size_t>(i) * 8; }, [&](int i) {
        int const row = i / perRow, col = i - row * perRow;
        return staged + (((row >> 4) * groups + (col >> 1)) * 16 + (row & 15)) * 16 + (col & 1) * 8;
    });
    for (int i = threadIdx.x; i < 2 * kU; i += blockDim.x) terms[i] = constant(weights, l, i);
    fetch(min(static_cast<int>(blockIdx.x) * span, l.cells - span), 0, strip, threadIdx.x, blockDim.x);
    __syncthreads();

    int turn = 0; // rounds this block has multiplied: a round's values are in half `turn & 1` of the strip's memory
    for (int s = blockIdx.x; s < strips; s += gridDim.x)
    {
        // With one round a strip, the terms of this strip are fetched while the last one is finished.
        if (rounds == 1 && s != static_cast<int>(blockIdx.x)) __syncthreads();
        int const first = min(s * span, l.cells - span);
        FragC acc[kU / 16], accLast[SUB ? kU / 16 : 1];
        if (worker)
        {
#pragma unroll
            for (int g = 0; g < kU / 16; ++g)
            {
                wmma::fill_fragment(acc[g], 0.0f);
                if (SUB) wmma::fill_fragment(accLast[g], 0.0f);
            }
        }
        for (int r = 0; r < rounds; ++r, ++turn)
        {
            if (worker)
            {
                __half const* const from = strip + (turn & 1) * round;
                int const count = min(kRound, p.cv - r * kRound);
                for (int k = 0; k < count; k += 16)
                {
                    FragRows x, y;
                    FragA w[kU / 16];
                    wmma::load_matrix_sync(x, from + ((k >> 4) * wide + warp) * 256, 16);
                    if (SUB) wmma::load_matrix_sync(y, from + (((kRound + k) >> 4) * wide + warp) * 256, 16);
#pragma unroll
                    for (int g = 0; g < kU / 16; ++g)
                        wmma::load_matrix_sync(w[g], staged + (g * groups + ((r * kRound + k) >> 4)) * 256, 16);
#pragma unroll
                    for (int g = 0; g < kU / 16; ++g)
                    {
                        wmma::mma_sync(acc[g], w[g], x, acc[g]);
                        if (SUB) wmma::mma_sync(accLast[g], w[g], y, accLast[g]);
                    }
                }
            }
            else
            {
                // The round after this one: of this strip, or the first of the block's next strip.
                int const s1 = r + 1 < rounds ? s : s + static_cast<int>(gridDim.x), r1 = r + 1 < rounds ? r + 1 : 0;
                if (s1 < strips)
                    fetch(min(s1 * span, l.cells - span), r1 * kRound, strip + ((turn + 1) & 1) * round, helper, helpers);
            }
            if (!worker && r == min(1, rounds - 1) && S > 0)
            {
                // The frames' terms, pooled[channel][cell of the strip]: a piece is 8 cells of the
                // full grid in each of S rows, which are 8 / S cells of the level.
                constexpr int kS = S > 0 ? S : 1;
                constexpr int kWide = 8 / kS;
                constexpr int kPer = kS == 4 ? 2 : 4; // pieces at once: 16 loads at most
                int const parts = span / kWide, items = kU * parts;
                int const y0 = first / p.w, x0 = first - y0 * p.w;
                for (int j0 = helper; j0 < items; j0 += helpers * kPer)
                {
                    uint4 a[kPer * kS], b[kPer * kS];
                    int rows[kPer];
#pragma unroll
                    for (int n = 0; n < kPer; ++n)
                    {
                        int const item = j0 + n * helpers, c = item / parts, q = item - c * parts;
                        rows[n] = 0;
                        if (item < items)
                        {
                            int x = x0 + q * kWide, y = y0;
                            while (x >= p.w) x -= p.w, ++y;
                            rows[n] = min(kS, p.fh - y * kS);
                            size_t const base = c * plane + static_cast<size_t>(y * kS) * p.fw + x * kS;
#pragma unroll
                            for (int dy = 0; dy < kS; ++dy)
                                if (dy < rows[n])
                                {
                                    a[n * kS + dy] = ld16(cur + base + dy * p.fw);
                                    b[n * kS + dy] = ld16(prev + base + dy * p.fw);
                                }
                        }
                    }
#pragma unroll
                    for (int n = 0; n < kPer; ++n)
                    {
                        int const item = j0 + n * helpers, c = item / parts, q = item - c * parts;
                        if (item < items)
                        {
                            float f[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                            for (int dy = 0; dy < kS; ++dy)
                                if (dy < rows[n])
                                {
                                    float v[8], u[8];
                                    unpack8(a[n * kS + dy], v);
                                    unpack8(b[n * kS + dy], u);
#pragma unroll
                                    for (int e = 0; e < 8; ++e) f[e] += v[e] + u[e];
                                }
                            float const share = 1.0f / static_cast<float>(rows[n] * kS);
#pragma unroll
                            for (int e = 0; e < kWide; ++e)
                            {
                                float sum = 0.0f;
#pragma unroll
                                for (int m = 0; m < kS; ++m) sum += f[e * kS + m];
                                pooled[c * span + q * kWide + e] = sum * share;
                            }
                        }
                    }
                }
            }
            else if (!worker && r == min(1, rounds - 1))
                for (int item = helper; item < kU * span; item += helpers)
                {
                    int const c = item / span, i = item - c * span, cell = first + i, y = cell / p.w, x = cell - y * p.w;
                    int const fy = y * p.s, fx = x * p.s, ny = min(p.s, p.fh - fy), nx = min(p.s, p.fw - fx);
                    __half const* const pc = cur + c * plane + static_cast<size_t>(fy) * p.fw + fx;
                    __half const* const pp = prev + c * plane + static_cast<size_t>(fy) * p.fw + fx;
                    float sum = 0.0f;
                    if (p.s <= 4)
                    {
                        unsigned short got[32];
#pragma unroll
                        for (int k = 0; k < 16; ++k)
                            if ((k >> 2) < ny && (k & 3) < nx)
                            {
                                got[k] = __half_as_ushort(pc[(k >> 2) * p.fw + (k & 3)]);
                                got[16 + k] = __half_as_ushort(pp[(k >> 2) * p.fw + (k & 3)]);
                            }
#pragma unroll
                        for (int k = 0; k < 16; ++k)
                            if ((k >> 2) < ny && (k & 3) < nx) sum += halfBits(got[k]) + halfBits(got[16 + k]);
                    }
                    else
                        for (int dy = 0; dy < ny; ++dy)
                            for (int dx = 0; dx < nx; ++dx)
                                sum += __half2float(pc[dy * p.fw + dx]) + __half2float(pp[dy * p.fw + dx]);
                    pooled[c * span + i] = sum / static_cast<float>(ny * nx);
                }
            __syncthreads();
        }
        if (!worker) continue;

        // Lanes 2j and 2j + 1 finish cell j of the warp's 16: eight channels each of every fragment.
        int const j = lane >> 1, half = lane & 1, at16 = warp * 16 + j, cell = first + at16;
        bool const own = cell >= s * span;
        int const y = cell / p.w, x = cell - y * p.w;
        float const factor = factors != nullptr ? factors[cell] : 1.0f;
        float const matte = __half2float(mask[cell]);
        bool const top = y == 0, bottom = y == p.h - 1, left = x == 0, right = x == p.w - 1;
#pragma unroll
        for (int g = 0; g < kU / 16; ++g)
        {
            wmma::store_matrix_sync(sums, acc[g], 16, wmma::mem_row_major);
            if (SUB) wmma::store_matrix_sync(sums + 256, accLast[g], 16, wmma::mem_row_major);
            __syncwarp();
            if (own)
            {
                float v[8];
#pragma unroll
                for (int n = 0; n < 8; ++n)
                {
                    // The odd lanes take their channels in pairs swapped, which keeps every lane
                    // of the warp on a shared-memory bank of its own.
                    int const m = half ? (n ^ 1) : n, i = half * 8 + m, c = g * 16 + i;
                    float a = sums[i * 16 + j] * factor;
                    if (SUB) a -= sums[256 + i * 16 + j];
                    a += pooled[c * span + at16] + terms[c] + terms[kU + c] * matte;
                    v[m] = fminf(fmaxf(a, 0.0f), kHalfMax);
                }
                ptrdiff_t const at = (static_cast<ptrdiff_t>(y + 1) * l.wp + x + 1) * kU + g * 16 + half * 8;
                st16(x1 + at, pack8(v));
                if (top | bottom | left | right)
                {
                    uint4 const zero = make_uint4(0, 0, 0, 0);
#pragma unroll
                    for (int dy = -1; dy <= 1; ++dy)
#pragma unroll
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            bool const on = (dy != 0 || dx != 0) && (dy == 0 || (dy < 0 ? top : bottom))
                                && (dx == 0 || (dx < 0 ? left : right));
                            if (on) st16(x1 + at + static_cast<ptrdiff_t>(dy * l.wp + dx) * kU, zero);
                        }
                }
            }
            __syncwarp();
        }
    }
}

// ---- 2: the first 3x3 convolution, and the second one's products --------------------------------
// Blocks as in the first kernel, with the convolution's weights in shared memory. A warp takes 16
// cells of a row at a time: it copies the 3 x 18 cells around them, 128 bytes each, into a tile
// of its own and multiplies every tap's weights with the tile shifted by the tap. Cells past the
// end of the row are computed from whatever is there and never read.
//
// The second convolution has one output: each of its nine taps is a product of the 32 channels
// of one cell. Those nine products are made here, where the cell's channels are at hand, so that
// the 32 channels never travel: the third kernel adds nine numbers per cell. For the tensor
// cores the channels are split into the FP16 value and what rounding left of it, as that
// convolution's weights are, and the three products that matter are summed in FP32.
constexpr int kSecondFixed = 9 * kM * kU * 2 + 4 * 512 + kM * 4; // bytes of shared memory: weights, taps, b2
constexpr int kSecondWarp = 3 * 4 * 18 * 32;                    // ... and per warp: its tile

__global__ void kSecond(__half const* x1, __half const* weights, float* parts, UncertaintyParams p, Layout l)
{
    extern __shared__ __align__(32) unsigned char shared[];
    int const warps = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // [tap][4 groups of inputs][2 of outputs][16 outputs][16 inputs]
    __half* const staged = reinterpret_cast<__half*>(shared);
    burst(9 * kM * kU / 8, [&](int i) { return weights + l.w2 + static_cast<size_t>(i) * 8; }, [&](int i) {
        int const row = i >> 3, col = i & 7, tap = row >> 5, out = row & 31;
        return staged + (((tap * 4 + (col >> 1)) * 2 + (out >> 4)) * 16 + (out & 15)) * 16 + (col & 1) * 8;
    });
    // The second convolution: [rounded, rest][2 groups of channels][16 taps, nine of them used][16 channels]
    __half* const taps = staged + 9 * kM * kU;
    for (int i = threadIdx.x; i < 128; i += blockDim.x)
    {
        int const which = i >> 6, group = (i >> 5) & 1, tap = (i >> 1) & 15, piece = i & 1;
        uint4 got = make_uint4(0, 0, 0, 0);
        if (tap < 9)
            got = ld16(weights + l.constants + which * kConstantsPadded + 2 * kU + kM + tap * kM + group * 16 + piece * 8);
        st16(taps + ((which * 2 + group) * 16 + tap) * 16 + piece * 8, got);
    }
    float* const bias = reinterpret_cast<float*>(taps + 4 * 256);
    for (int i = threadIdx.x; i < kM; i += blockDim.x) bias[i] = constant(weights, l, 2 * kU + i);
    __syncthreads();

    unsigned char* const mine = shared + kSecondFixed + warp * kSecondWarp;
    __half* const around = reinterpret_cast<__half*>(mine);         // [3 rows][4 groups][18 cells][16]
    float* const sums = reinterpret_cast<float*>(mine);             // after it: [2][16 cells][16 channels and 4]
    __half* const split = reinterpret_cast<__half*>(mine + 2560);   // [rounded, rest][2 groups][16 cells][16]
    int const across = (p.w + 15) / 16, tiles = p.h * across, slots = gridDim.x * warps;

    for (int tile = blockIdx.x + warp * gridDim.x; tile < tiles; tile += slots)
    {
        int const y = tile / across, x0 = (tile - y * across) * 16;
        {
            // Piece i: cell i / 8 of the 3 x 18, an eighth of its channels.
            uint4 got[14];
            __half const* const from = x1 + (static_cast<size_t>(y) * l.wp + x0) * kU;
#pragma unroll
            for (int k = 0; k < 14; ++k)
            {
                int const i = lane + 32 * k, at = i >> 3, row = at / 18, col = at - row * 18;
                if (i < 54 * 8) got[k] = ld16(from + (static_cast<size_t>(row) * l.wp + col) * kU + (i & 7) * 8);
            }
#pragma unroll
            for (int k = 0; k < 14; ++k)
            {
                int const i = lane + 32 * k, at = i >> 3, row = at / 18, col = at - row * 18, part = i & 7;
                if (i < 54 * 8) st16(around + ((row * 4 + (part >> 1)) * 18 + col) * 16 + (part & 1) * 8, got[k]);
            }
        }
        __syncwarp();
        FragC acc[kM / 16];
#pragma unroll
        for (int g = 0; g < kM / 16; ++g) wmma::fill_fragment(acc[g], 0.0f);
        for (int tap = 0; tap < 9; ++tap)
        {
            int const ky = tap / 3, kx = tap - ky * 3;
#pragma unroll
            for (int k = 0; k < kU / 16; ++k)
            {
                FragA a;
                FragCols b[kM / 16];
                wmma::load_matrix_sync(a, around + ((ky * 4 + k) * 18 + kx) * 16, 16);
#pragma unroll
                for (int g = 0; g < kM / 16; ++g) wmma::load_matrix_sync(b[g], staged + ((tap * 4 + k) * 2 + g) * 256, 16);
#pragma unroll
                for (int g = 0; g < kM / 16; ++g) wmma::mma_sync(acc[g], a, b[g], acc[g]);
            }
        }

        // relu(sum + b2) of a cell's 16 channels, split in two FP16 numbers: lane 2i + g, cell i.
        wmma::store_matrix_sync(sums, acc[0], 20, wmma::mem_row_major);
        wmma::store_matrix_sync(sums + 320, acc[1], 20, wmma::mem_row_major);
        __syncwarp();
        {
            int const i = lane >> 1, g = lane & 1;
            float v[16], rest[16];
#pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                float4 const s = Quad<float>::load(sums, g * 320 + i * 20 + q * 4), b = Quad<float>::load(bias, g * 16 + q * 4);
                v[q * 4 + 0] = fminf(fmaxf(s.x + b.x, 0.0f), kHalfMax);
                v[q * 4 + 1] = fminf(fmaxf(s.y + b.y, 0.0f), kHalfMax);
                v[q * 4 + 2] = fminf(fmaxf(s.z + b.z, 0.0f), kHalfMax);
                v[q * 4 + 3] = fminf(fmaxf(s.w + b.w, 0.0f), kHalfMax);
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) rest[n] = v[n] - __half2float(__float2half(v[n]));
            st16(split + (g * 16 + i) * 16, pack8(v));
            st16(split + (g * 16 + i) * 16 + 8, pack8(v + 8));
            st16(split + ((2 + g) * 16 + i) * 16, pack8(rest));
            st16(split + ((2 + g) * 16 + i) * 16 + 8, pack8(rest + 8));
        }
        __syncwarp();
        FragC nine;
        wmma::fill_fragment(nine, 0.0f);
#pragma unroll
        for (int g = 0; g < kM / 16; ++g)
        {
            FragA xh, xl;
            FragCols wh, wl;
            wmma::load_matrix_sync(xh, split + g * 256, 16);
            wmma::load_matrix_sync(xl, split + (2 + g) * 256, 16);
            wmma::load_matrix_sync(wh, taps + g * 256, 16);
            wmma::load_matrix_sync(wl, taps + (2 + g) * 256, 16);
            wmma::mma_sync(nine, xh, wh, nine);
            wmma::mma_sync(nine, xh, wl, nine);
            wmma::mma_sync(nine, xl, wh, nine);
        }
        wmma::store_matrix_sync(sums, nine, 20, wmma::mem_col_major); // [tap][cell]
        __syncwarp();
        {
            // Eight taps of the 16 cells as 32 pieces of 16 bytes, the ninth by the first four lanes.
            size_t const slot = static_cast<size_t>(y) * l.wq + x0;
            float4 const a = Quad<float>::load(sums, (lane >> 2) * 20 + (lane & 3) * 4);
            float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (lane < 4) b = Quad<float>::load(sums, 8 * 20 + lane * 4);
            Quad<float>::store(parts, (lane >> 2) * static_cast<size_t>(l.plane) + slot + (lane & 3) * 4, a);
            if (lane < 4) Quad<float>::store(parts, 8 * static_cast<size_t>(l.plane) + slot + lane * 4, b);
        }
        __syncwarp();
    }
}

// ---- 3: the sum of the nine taps and the sigmoid ------------------------------------------------
template <typename TO>
__global__ void kThird(float const* parts, __half const* weights, TO* out, UncertaintyParams p, Layout l)
{
    int const cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= l.cells) return;
    int const y = cell / p.w, x = cell - y * p.w;
    __half const bias = weights[l.constants + kConstants - 1];
    __half const biasRest = weights[l.constants + kConstantsPadded + kConstants - 1];
    float got[9];
    bool in[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap)
    {
        int const yy = y + tap / 3 - 1, xx = x + tap % 3 - 1;
        in[tap] = yy >= 0 && yy < p.h && xx >= 0 && xx < p.w;
        got[tap] = parts[tap * static_cast<size_t>(l.plane) + (in[tap] ? static_cast<size_t>(yy) * l.wq + xx : static_cast<size_t>(y) * l.wq + x)];
    }
    float logit = __half2float(bias) + __half2float(biasRest);
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) logit += in[tap] ? got[tap] : 0.0f;
    stT(out, cell, 1.0f / (1.0f + __expf(-logit)));
}

// ---- launching --------------------------------------------------------------------------------
std::atomic<int> gStages{0};

struct Device
{
    int sms;
    int sharedPerBlock; // bytes of shared memory a block may ask for
};

Device device()
{
    static Device const found = [] {
        Device d{64, 48 * 1024};
        int id = 0, value = 0;
        if (cudaGetDevice(&id) != cudaSuccess) return d;
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, id) == cudaSuccess && value > 0) d.sms = value;
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlockOptin, id) == cudaSuccess && value > 0)
            d.sharedPerBlock = value;
        return d;
    }();
    return found;
}

// The blocks of the second kernel: one per SM at most, each of as many warps as its shared memory
// has room for. Every thread helps to copy the weights, also where there are fewer tiles than warps.
struct Grid
{
    int blocks, warps;
    size_t shared;
};

Grid gridOf(int tiles, size_t fixed, size_t perWarp)
{
    Device const d = device();
    Grid g{};
    g.blocks = std::max(1, std::min(d.sms, tiles));
    for (int warps = 8; warps >= 1 && g.warps == 0; --warps)
        if (fixed + warps * perWarp <= static_cast<size_t>(d.sharedPerBlock)) g.warps = warps;
    g.shared = fixed + g.warps * perWarp;
    return g;
}

// Shared memory of a block of the first kernel that takes `wide` times 16 cells at once: W1 and
// the constants, the strip's values, the frames' terms, and the sums of each multiplying warp.
size_t firstShared(UncertaintyParams const& p, int wide)
{
    return static_cast<size_t>(kU) * p.cv * sizeof(__half) + 2 * kU * sizeof(float)
        + static_cast<size_t>(wide) * (8192 + 4096 + (p.subtract ? 2048 : 1024));
}

// Cells of a strip, in sixteens: 64 where they fit, 32 where that still gives every SM at most one
// strip (a small map is then spread over twice as many SMs, which outweighs the half lines).
int stripOf(UncertaintyParams const& p)
{
    Device const d = device();
    int const cells = p.h * p.w, forced = gStages.load() >> 8;
    size_t const room = static_cast<size_t>(d.sharedPerBlock);
    if (forced != 0) return 16 * forced <= cells && firstShared(p, forced) <= room ? forced : 0;
    if (cells >= 64 && firstShared(p, 4) <= room && (cells + 31) / 32 > d.sms) return 4;
    if (cells >= 32 && firstShared(p, 2) <= room) return 2;
    return firstShared(p, 1) <= room ? 1 : 0;
}

size_t aligned(size_t bytes) { return (bytes + 127) / 128 * 128; }
size_t firstBytes(UncertaintyParams const& p) { return aligned(static_cast<size_t>(paddedCells(p)) * kU * sizeof(__half)); }
size_t secondBytes(UncertaintyParams const& p) { return aligned(static_cast<size_t>(9) * layoutOf(p).plane * sizeof(float)); }

bool at16(void const* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

// The step to take the frames' terms with (see `kFirst`), 0: value by value.
int wideStep(UncertaintyParams const& p, UncertaintyTensors const& t)
{
    if (!at16(t.cur) || !at16(t.prev)) return 0;
    if (p.s == 1) return (static_cast<long long>(p.h) * p.w) % 8 == 0 ? 1 : 0;
    if (p.s == 2 || p.s == 4) return p.fw % 8 == 0 ? p.s : 0;
    return 0;
}

template <bool SUB, int S>
bool launchFirst(UncertaintyParams const& p, UncertaintyTensors const& t, __half const* weights, __half* x1,
    Layout const& l, cudaStream_t stream)
{
    static std::atomic<size_t> allowed{48 * 1024};
    int const wide = stripOf(p);
    if (wide == 0) return false;
    size_t const shared = firstShared(p, wide);
    if (shared > allowed.load())
    {
        if (cudaFuncSetAttribute(kFirst<SUB, S>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)) != cudaSuccess)
            return false;
        allowed.store(shared);
    }
    int const strips = (l.cells + 16 * wide - 1) / (16 * wide), blocks = std::min(device().sms, strips);
    int const flags = at16(t.value) && (!SUB || at16(t.last)) && l.cells % 8 == 0 ? kAligned : 0;
    kFirst<SUB, S><<<blocks, 256, shared, stream>>>(static_cast<__half const*>(t.value),
        p.scaled ? t.factors : nullptr, static_cast<__half const*>(t.last), static_cast<__half const*>(t.cur),
        static_cast<__half const*>(t.prev), static_cast<__half const*>(t.mask), weights, x1, p, l, flags, wide);
    return true;
}

template <bool SUB>
bool launchFirst(UncertaintyParams const& p, UncertaintyTensors const& t, __half const* weights, __half* x1,
    Layout const& l, cudaStream_t stream)
{
    switch (wideStep(p, t))
    {
    case 1: return launchFirst<SUB, 1>(p, t, weights, x1, l, stream);
    case 2: return launchFirst<SUB, 2>(p, t, weights, x1, l, stream);
    case 4: return launchFirst<SUB, 4>(p, t, weights, x1, l, stream);
    default: return launchFirst<SUB, 0>(p, t, weights, x1, l, stream);
    }
}

bool launchSecond(UncertaintyParams const& p, __half const* weights, __half const* x1, float* parts, Layout const& l,
    cudaStream_t stream)
{
    static std::atomic<size_t> allowed{48 * 1024};
    Grid const g = gridOf(p.h * ((p.w + 15) / 16), kSecondFixed, kSecondWarp);
    if (g.warps == 0) return false;
    if (g.shared > allowed.load())
    {
        if (cudaFuncSetAttribute(kSecond, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(g.shared)) != cudaSuccess)
            return false;
        allowed.store(g.shared);
    }
    kSecond<<<g.blocks, g.warps * 32, g.shared, stream>>>(x1, weights, parts, p, l);
    return true;
}
} // namespace

size_t uncertaintyWeightCount(UncertaintyParams const& p)
{
    return static_cast<size_t>(p.u) * p.cv + static_cast<size_t>(9) * p.m * p.u + 2 * kConstantsPadded;
}

char const* uncertaintyUnsupported(UncertaintyParams const& p)
{
    if (p.u != kU || p.m != kM) return "the head's layers have 64 and 32 channels";
    if (p.cv < 32 || p.cv % 32 != 0) return "the value's channels are a multiple of 32";
    if (p.h < 1 || p.w < 1 || p.s < 1 || p.fh < 1 || p.fw < 1) return "empty map";
    if ((p.fh + p.s - 1) / p.s != p.h || (p.fw + p.s - 1) / p.s != p.w)
        return "the level's grid is not the full grid divided by its step";
    if (static_cast<long long>(p.h) * p.w < 16) return "fewer than 16 cells";
    if (static_cast<long long>(p.fh) * p.fw > 0x1000000LL || static_cast<long long>(p.h + 2) * (p.w + 2) > 0x800000LL)
        return "the map is too large";
    if (firstShared(p, 1) > static_cast<size_t>(device().sharedPerBlock))
        return "the first layer's weights do not fit in a block's shared memory";
    return nullptr;
}

size_t uncertaintyWorkspaceSize(UncertaintyParams const& p)
{
    // Room to move to a multiple of 128 bytes, the two kernels' outputs, and a copy of the weights
    // for when they arrive at another address than a multiple of 16 bytes.
    return 128 + firstBytes(p) + secondBytes(p) + aligned(uncertaintyWeightCount(p) * sizeof(__half));
}

void uncertaintyTuning(int stages) { gStages.store(stages); }

int uncertaintyEnqueue(UncertaintyParams const& p, UncertaintyTensors const& t, void* workspace, cudaStream_t stream)
{
    Layout const l = layoutOf(p);
    char* base = static_cast<char*>(workspace);
    base += (128 - reinterpret_cast<uintptr_t>(base) % 128) % 128;
    auto x1 = reinterpret_cast<__half*>(base);
    auto parts = reinterpret_cast<float*>(base + firstBytes(p));
    auto weights = static_cast<__half const*>(t.weights);
    if (reinterpret_cast<uintptr_t>(weights) % 16 != 0)
    {
        void* const copy = base + firstBytes(p) + secondBytes(p);
        cudaError_t const e = cudaMemcpyAsync(copy, weights, uncertaintyWeightCount(p) * sizeof(__half),
            cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return static_cast<int>(e);
        weights = static_cast<__half const*>(copy);
    }
    int const chosen = gStages.load() & 255, stages = chosen != 0 ? chosen : 7;
    bool ok = true;
    if (stages & 1) ok = p.subtract ? launchFirst<true>(p, t, weights, x1, l, stream) : launchFirst<false>(p, t, weights, x1, l, stream);
    if (ok && (stages & 2)) ok = launchSecond(p, weights, x1, parts, l, stream);
    if (ok && (stages & 4))
    {
        // Small blocks, so that every SM takes part.
        int const threads = std::min(256, std::max(32, (l.cells / device().sms + 31) / 32 * 32));
        unsigned const blocks = (l.cells + threads - 1) / threads;
        if (p.outHalf) kThird<__half><<<blocks, threads, 0, stream>>>(parts, weights, static_cast<__half*>(t.out), p, l);
        else kThird<float><<<blocks, threads, 0, stream>>>(parts, weights, static_cast<float*>(t.out), p, l);
    }
    if (!ok) return static_cast<int>(cudaErrorInvalidConfiguration);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
