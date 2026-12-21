#include "sparse_refine_kernels.h"

#include "kernel_common.h"

#include <cuda_fp16.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace mae
{
namespace
{
enum Counter
{
    kSel0 = 0,
    kNumQueries = 1,
    kNumCandidates = 2,
    kSegmentsUsed = 3,
    kGroupSize = 4,
    kSelected = 5, // coarse cells above the threshold
    kNumCounters = 16
};

constexpr int kMaxTopK = 32;
constexpr int kMaxCk = 64;             // key channels
constexpr int kQueriesPerBlock = 16;   // one query per warp (merging)
constexpr int kScreenQueries = 16;     // queries a screening warp serves: the rows of a tensor-core product
constexpr int kScreenTile = 8;         // candidates of a product: its columns
constexpr int kLanePool = 32;          // contenders a lane holds for one of its queries while screening
constexpr int kScreenPool = 4 * kLanePool; // a query's pool: those of the four lanes that see its similarities
constexpr int kPoolStride = kScreenPool + 4; // from one pool of a warp to the next, in words
constexpr int kKeepMin = 40;           // a cut pool keeps at least this many: the top-k and a margin for the screen's rounding
constexpr int kKeepMax = 64;           // and at most this many, which is also the most a range hands on per query
constexpr int kMaxScreenWarps = 12;    // most warps of a screening block
constexpr int kSegmentTiles = 8192;    // most tiles of a range: a contender's place in its range is kept in 16 bits
constexpr int kMaxSegments = 8;        // most candidate ranges screened by separate blocks and merged afterwards
constexpr int kMergeKeep = kKeepMin + kMaxSegments; // most contenders whose similarity the merge works out exactly
constexpr int kStoredSegments = 4;     // the buffers hold the partial results of (this x fine cells) pairs of query and range
constexpr int kMaxMemRows0 = 32768;    // coarsest memory rows
constexpr int kPruneThreads = 1024;
constexpr int kPruneRows = kMaxMemRows0 / kPruneThreads; // most rows one pruning thread handles
constexpr unsigned kAllLanes = 0xffffffffu;

__device__ __forceinline__ float ld(void const* p, size_t i, int half)
{
    return half ? __half2float(static_cast<__half const*>(p)[i]) : static_cast<float const*>(p)[i];
}

__device__ __forceinline__ float negInf() { return __uint_as_float(0xff800000u); }

// Order-preserving map from float to unsigned (larger float <-> larger key).
__device__ __forceinline__ unsigned orderKey(float v)
{
    unsigned b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// What the query selection counts with starts at zero: thread `i` of a launch with enough threads
// clears its share. The upsampling does that on the side, which saves a launch.
__device__ __forceinline__ void reset(size_t i, int* counters, int* sel0Flag, int n0)
{
    if (i < static_cast<size_t>(kNumCounters)) counters[i] = 0;
    if (i < static_cast<size_t>(n0)) sel0Flag[i] = 0;
}
__global__ void kReset(int* counters, int* sel0Flag, int n0)
{
    reset(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, counters, sel0Flag, n0);
}

// Query pruning: one thread per coarse cell. A selected cell appends its children on the fine
// grid to the query list and marks the coarsest cell it belongs to (used to score the memory).
__global__ void kSelect(void const* uncert, int* counters, int* sel0Flag, int* sel0List, int* qList, RefineParams p)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.hp * p.wp || !(ld(uncert, c, p.uncertHalf) > p.tau)) return;
    atomicAdd(&counters[kSelected], 1);
    int cy = c / p.wp, cx = c % p.wp;
    int c0 = (cy / p.rq) * p.w0 + (cx / p.rq);
    if (atomicExch(&sel0Flag[c0], 1) == 0) sel0List[atomicAdd(&counters[kSel0], 1)] = c0;
    for (int dy = 0; dy < p.r; ++dy)
        for (int dx = 0; dx < p.r; ++dx)
        {
            int y = cy * p.r + dy, x = cx * p.r + dx;
            if (y < p.hs && x < p.ws) qList[atomicAdd(&counters[kNumQueries], 1)] = y * p.ws + x;
        }
}

// Nearest-neighbour upsampling of the coarse readout (cropped to the fine grid), times the factor
// of its coarse cell if `factor` is given, minus `last` if that is given.
template <typename TC, typename TO>
__global__ void kUpsample(TC const* coarse, float const* factor, void const* last, TO* fine, int* counters,
    int* sel0Flag, RefineParams p)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    reset(i, counters, sel0Flag, p.h0 * p.w0);
    int ns = p.hs * p.ws;
    if (i >= static_cast<size_t>(p.cv) * ns) return;
    int c = static_cast<int>(i / ns), pos = static_cast<int>(i % ns);
    int y = pos / p.ws, x = pos % p.ws;
    int const cell = (y / p.r) * p.wp + (x / p.r);
    float v = ldT(coarse, static_cast<size_t>(c) * p.hp * p.wp + cell);
    if (factor != nullptr) v *= factor[cell];
    size_t const at = p.lastPacked ? static_cast<size_t>(pos) * paddedChannels(p.cv) + c : i;
    stT(fine, i, last == nullptr ? v : v - ld(last, at, p.lastHalf));
}

// The same where the step doubles the resolution and the fine rows are a multiple of four cells
// long: one thread per two neighbouring coarse cells writes their eight children, which are four
// neighbouring values in each of two fine rows (see `Quad`).
template <typename TC, typename TL, typename TO>
__global__ void kUpsampleQuads(TC const* coarse, float const* factor, TL const* last, TO* fine, int* counters,
    int* sel0Flag, RefineParams p)
{
    // The launch is one row of blocks per channel, and the blocks of a row share out the pairs: no
    // division of the thread's number by the pairs of a channel.
    int const pairs = p.wp / 2, np = p.hp * pairs;
    int const c = blockIdx.y, at = blockIdx.x * blockDim.x + threadIdx.x;
    reset(static_cast<size_t>(c) * gridDim.x * blockDim.x + at, counters, sel0Flag, p.h0 * p.w0);
    if (at >= np) return;
    int const cy = at / pairs, cx = (at - cy * pairs) * 2;
    int const cell = cy * p.wp + cx;
    size_t const src = static_cast<size_t>(c) * p.hp * p.wp + cell;
    float a = ldT(coarse, src), b = ldT(coarse, src + 1);
    if (factor != nullptr)
    {
        a *= factor[cell];
        b *= factor[cell + 1];
    }
    float4 const v = make_float4(a, a, b, b);
    size_t const dst = static_cast<size_t>(c) * p.hs * p.ws + static_cast<size_t>(2 * cy) * p.ws + 2 * cx;
#pragma unroll
    for (int row = 0; row < 2; ++row)
    {
        if (2 * cy + row >= p.hs) break; // an odd number of fine rows: the last coarse row has one
        size_t const o = dst + static_cast<size_t>(row) * p.ws;
        if (last == nullptr)
        {
            Quad<TO>::store(fine, o, v);
            continue;
        }
        float4 const l = Quad<TL>::load(last, o);
        Quad<TO>::store(fine, o, make_float4(v.x - l.x, v.y - l.y, v.z - l.z, v.w - l.w));
    }
}

// The same with `last` channels-last (FP16): there the neighbouring values are four channels of a
// cell, so a thread takes four channels of the two coarse cells; the loads and stores are as
// many as above.
template <typename TC, typename TO>
__global__ void kUpsampleQuadsPacked(TC const* coarse, float const* factor, __half const* last, TO* fine, int* counters,
    int* sel0Flag, RefineParams p)
{
    // A row of blocks per four channels (see kUpsampleQuads).
    int const pairs = p.wp / 2, np = p.hp * pairs;
    int const c0 = blockIdx.y * 4, where = blockIdx.x * blockDim.x + threadIdx.x;
    reset(static_cast<size_t>(blockIdx.y) * gridDim.x * blockDim.x + where, counters, sel0Flag, p.h0 * p.w0);
    if (where >= np) return;
    int const cy = where / pairs, cx = (where - cy * pairs) * 2;
    int const cell = cy * p.wp + cx;
    size_t const c8 = paddedChannels(p.cv);
    size_t const pixel = static_cast<size_t>(2 * cy) * p.ws + 2 * cx;
    float4 l[2][4]; // [row][child]: four channels of the cell
#pragma unroll
    for (int row = 0; row < 2; ++row)
#pragma unroll
        for (int x = 0; x < 4; ++x)
            l[row][x] = 2 * cy + row < p.hs ? Quad<__half>::load(last, (pixel + static_cast<size_t>(row) * p.ws + x) * c8 + c0)
                                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        if (c0 + k >= p.cv) break;
        size_t const src = static_cast<size_t>(c0 + k) * p.hp * p.wp + cell;
        float a = ldT(coarse, src), b = ldT(coarse, src + 1);
        if (factor != nullptr)
        {
            a *= factor[cell];
            b *= factor[cell + 1];
        }
        size_t const dst = static_cast<size_t>(c0 + k) * p.hs * p.ws + pixel;
#pragma unroll
        for (int row = 0; row < 2; ++row)
        {
            if (2 * cy + row >= p.hs) break; // an odd number of fine rows: the last coarse row has one
            Quad<TO>::store(fine, dst + static_cast<size_t>(row) * p.ws,
                make_float4(a - component(l[row][0], k), a - component(l[row][1], k), b - component(l[row][2], k), b - component(l[row][3], k)));
        }
    }
}

// Returns the number of threads launched (their first ones `reset`).
template <typename TC, typename TO>
size_t launchUpsample(RefineParams const& p, RefineTensors const& t, void const* last, int* counters, int* sel0Flag,
    cudaStream_t stream)
{
    auto coarse = static_cast<TC const*>(t.coarse);
    auto fine = static_cast<TO*>(t.fine);
    float const* const factor = p.coarseScaled ? t.factors0 : nullptr;
    if (p.r != 2 || p.ws % 4 != 0 || p.wp * 2 != p.ws)
    {
        size_t const n = static_cast<size_t>(p.cv) * p.hs * p.ws;
        kUpsample<TC, TO><<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(coarse, factor, last, fine, counters,
            sel0Flag, p);
        return (n + 255) / 256 * 256;
    }
    if (last != nullptr && p.lastPacked)
    {
        dim3 const grid((p.hp * (p.wp / 2) + 127) / 128, (p.cv + 3) / 4); // blocks of the pairs x groups of channels
        kUpsampleQuadsPacked<TC, TO><<<grid, 128, 0, stream>>>(coarse, factor, static_cast<__half const*>(last), fine,
            counters, sel0Flag, p);
        return static_cast<size_t>(grid.x) * grid.y * 128;
    }
    dim3 const grid((p.hp * (p.wp / 2) + 127) / 128, p.cv); // blocks of the pairs x channels
    if (p.lastHalf)
        kUpsampleQuads<TC, __half, TO><<<grid, 128, 0, stream>>>(coarse, factor, static_cast<__half const*>(last), fine,
            counters, sel0Flag, p);
    else
        kUpsampleQuads<TC, float, TO><<<grid, 128, 0, stream>>>(coarse, factor, static_cast<float const*>(last), fine,
            counters, sel0Flag, p);
    return static_cast<size_t>(grid.x) * grid.y * 128;
}

constexpr int kScoreFlight = 4; // loads of a kScore thread on their way at a time (2 measures the same, 8 and 16 slower)

// Memory pruning score: the largest low-resolution affinity (a weight times the factor of its
// row) between a memory location and any refined query cell. Rows without data score -1, below
// every real row.
template <typename TA>
__global__ void kScore(TA const* affinity0, float const* factor0, void const* invalid0, int locations0,
    int const* counters, int const* sel0List, float* score, RefineParams p)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int rows = p.frames * p.h0 * p.w0;
    if (m >= rows) return;
    if (ld(invalid0, m, p.feat0Half) != 0.0f)
    {
        score[m] = -1.0f;
        return;
    }
    size_t stride = static_cast<size_t>(locations0);
    int n = counters[kSel0];
    float best = 0.0f;
    // The thread waits for memory, not for the maximum: kScoreFlight loads are on their way at a
    // time (past the end of the list its last entry once more, which changes no maximum).
    for (int i = 0; i < n; i += kScoreFlight)
    {
        float v[kScoreFlight];
#pragma unroll
        for (int j = 0; j < kScoreFlight; ++j)
        {
            int const q = sel0List[min(i + j, n - 1)];
            v[j] = ldT(affinity0, q * stride + m) * factor0[q];
        }
#pragma unroll
        for (int j = 0; j < kScoreFlight; ++j) best = fmaxf(best, v[j]);
    }
    score[m] = best;
}

// How the screening cuts its work, queries x candidates, into blocks: into groups of `group`
// queries and `segments` ranges of the candidates; a block takes one range for one group and has
// an SM to itself. An SM has four tensor cores, each of which does one product at a time; what
// else a warp does for a tile takes about as long as its products and goes on beside the products
// of the warps it shares a core with. So a block's time for a tile grows with its warps per core
// (measured on an RTX 3080: 0.35, 0.44 and 0.57 us with up to four, eight and twelve warps), and
// starting a range costs a block 8 to 10 us. The cut that is through soonest is found by trying
// them all (kPrune does, a thread each): ranges put idle SMs to work when the queries are few, and
// larger blocks make more of an SM when they are many.
// A block's time for a tile and for starting a range, in 10 ns, with `perCore` warps to a tensor core.
__device__ __forceinline__ int tileTime(int perCore) { return perCore <= 1 ? 35 : perCore == 2 ? 44 : 57; }
__device__ __forceinline__ int rangeTime(int perCore) { return perCore <= 2 ? 800 : 1050; }
static_assert(kMaxScreenWarps <= 12, "tileTime knows blocks of up to twelve warps");
constexpr int kShapeOptions = kMaxSegments * kMaxScreenWarps; // cuts to choose from: ranges x warps of a block
constexpr int kShapeThreads = (kShapeOptions + 31) / 32 * 32;   // a thread tries one
static_assert(kShapeOptions <= 256, "a cut's number fits eight bits");
// What the cut into `segments` ranges and blocks of `group` queries costs; all ones if its blocks are too many.
__device__ __forceinline__ unsigned long long shapeCost(int segments, int group, int numQueries, int tiles, int sms,
    int maxBlocks)
{
    int const groups = (numQueries + group - 1) / group;
    if (groups * segments > maxBlocks) return ~0ull;
    int const waves = (groups * segments + sms - 1) / sms; // of blocks: an SM takes one after another
    int const perCore = (group / kScreenQueries + 3) / 4;
    return static_cast<unsigned long long>(waves) * ((tiles + segments - 1) / segments * tileTime(perCore) + rangeTime(perCore));
}

// Memory pruning in a single block: finds the `memKeep` best rows (by score, and of two rows that
// score the same the earlier), then gives every kept row the position of its first candidate
// with a sum over the rows before it, so the candidate order is deterministic.
//
// The score of the last row to keep is found eight bits at a time from the top: the block counts
// the scores that share the bits found so far by their next eight bits (256 counters in shared
// memory), and the first warp finds the counter that holds the wanted score. Four rounds; the
// rows that share the score found are then taken in their order.
//
// The block has one SM to itself, and what costs there is waiting: for the other threads at a
// barrier, and for a store or a load whose 32 addresses are spread over memory. So a round has
// two barriers, a row that no longer agrees with the bits found is not looked at again, and a
// warp has 32 x `per` neighbouring rows, its thread `lane` those 32 apart from `begin` on: what
// the threads of a warp load or store at a time lies side by side.
__global__ void kPrune(float const* score, int const* memKeep, int* counters, int* slotBase, float* refined, int maxGroup,
    int sms, int maxBlocks, RefineParams p)
{
    __shared__ int sBins[256];
    __shared__ int sWarpTotal[kPruneThreads / 32]; // sums over the warps, for the sums over the block
    __shared__ int sBefore[kPruneThreads / 32];
    __shared__ unsigned long long sShape[kShapeThreads / 32];
    __shared__ unsigned sFound;
    __shared__ int sNeed;
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const n0 = p.h0 * p.w0, rows = p.frames * n0;
    int const per = (rows + kPruneThreads - 1) / kPruneThreads; // rows of a thread
    int const begin = warp * 32 * per + lane;
    int const mine = begin < rows ? min(per, (rows - begin + 31) >> 5) : 0;
    int keep = memKeep[0];
    keep = keep < 1 ? 1 : keep;
    keep = keep > p.maxKeep ? p.maxKeep : keep;
    keep = keep > rows ? rows : keep;

    // For each of the thread's rows i, in order, `use(i, sum)` with the sum over the block's rows
    // before it of what a row counts for, `value(i)` for the thread's row i; returns the sum over
    // all rows. The rows of a warp follow each other lane by lane for one i after another, so the
    // sums go over the lanes for each i, on top of the sum over the warps before. `sparse`: a warp
    // whose rows all count for nothing skips them.
    auto inOrder = [&](bool sparse, auto value, auto use) {
        int total = 0;
        for (int i = 0; i < per; ++i) total += value(i);
        for (int d = 16; d > 0; d >>= 1) total += __shfl_xor_sync(kAllLanes, total, d);
        if (lane == 0) sWarpTotal[warp] = total;
        __syncthreads();
        if (warp == 0)
        {
            int warps = sWarpTotal[lane];
            for (int d = 1; d < 32; d <<= 1)
            {
                int const v = __shfl_up_sync(kAllLanes, warps, d);
                if (lane >= d) warps += v;
            }
            sBefore[lane] = warps;
        }
        __syncthreads();
        int sum = warp > 0 ? sBefore[warp - 1] : 0;
        if (!sparse || total != 0) // the same for the whole warp
            for (int i = 0; i < per; ++i)
            {
                int const own = value(i);
                int upTo = own;
                for (int d = 1; d < 32; d <<= 1)
                {
                    int const v = __shfl_up_sync(kAllLanes, upTo, d);
                    if (lane >= d) upTo += v;
                }
                use(i, sum + upTo - own);
                sum += __shfl_sync(kAllLanes, upTo, 31);
            }
        return sBefore[kPruneThreads / 32 - 1];
    };

    unsigned key[kPruneRows]; // the scores as numbers that order like them
    for (int i = 0; i < mine; ++i) key[i] = orderKey(score[begin + 32 * i]);
    // The thread's rows as bits: those whose score agrees with the bits found so far (after two
    // rounds, a handful in the whole block), and those that are kept.
    unsigned alive = mine >= 32 ? ~0u : (1u << mine) - 1u, kept = 0u;
    if (tid < 256) sBins[tid] = 0;
    if (tid == 0)
    {
        sFound = 0u;
        sNeed = keep; // the wanted score's rank among those that share the bits found so far
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        unsigned const found = sFound;
        int const need = sNeed;
        for (unsigned left = alive; left != 0u; left &= left - 1u)
        {
            int const i = __ffs(left) - 1;
            unsigned const head = key[i] >> shift >> 8, wanted = found >> shift >> 8;
            if (head == wanted)
            {
                atomicAdd(&sBins[(key[i] >> shift) & 255u], 1);
                continue;
            }
            alive &= ~(1u << i);
            if (head > wanted) kept |= 1u << i;
        }
        __syncthreads();
        if (warp == 0) // its thread `lane` has the eight counters from 8 lane on, and clears them for the next round
        {
            int count[8], own = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                count[j] = sBins[8 * lane + j];
                sBins[8 * lane + j] = 0;
                own += count[j];
            }
            int above = own; // scores in the counters from this thread's on
            for (int d = 1; d < 32; d <<= 1)
            {
                int const v = __shfl_down_sync(kAllLanes, above, d);
                if (lane + d < 32) above += v;
            }
            above -= own;
#pragma unroll
            for (int j = 7; j >= 0; --j)
            {
                above += count[j]; // scores in this counter and above
                if (above >= need && above - count[j] < need) // one counter of one thread: the wanted score is in it
                {
                    sFound = found | (static_cast<unsigned>(8 * lane + j) << shift);
                    sNeed = need - (above - count[j]);
                }
            }
        }
        __syncthreads();
    }
    // Rows above the score found are kept, and of those that have it, the first as many as are
    // still wanted.
    unsigned const last = sFound;
    int const wanted = sNeed;
    for (unsigned left = alive; left != 0u; left &= left - 1u)
    {
        int const i = __ffs(left) - 1;
        if (key[i] == last) continue;
        alive &= ~(1u << i);
        if (key[i] > last) kept |= 1u << i;
    }
    inOrder(true, [&](int i) { return static_cast<int>((alive >> i) & 1u); }, [&](int i, int before) {
        if (((alive >> i) & 1u) && before < wanted) kept |= 1u << i;
    });

    // The candidates of the thread's rows: the children of a kept row's cell on the fine grid
    // (cells on the bottom/right edge may have fewer). The cells are found by stepping from the
    // first row's: a division takes a GPU thirty times as long as an addition.
    int const r0 = p.r * p.rq;
    int candidates[kPruneRows];
    {
        int const first = begin % n0;
        int cy = first / p.w0, cx = first - cy * p.w0;
        for (int i = 0; i < mine; ++i)
        {
            candidates[i] = (kept >> i) & 1u ? min(r0, p.hs - cy * r0) * min(r0, p.ws - cx * r0) : 0;
            cx += 32; // the thread's next row
            while (cx >= p.w0)
            {
                cx -= p.w0;
                ++cy;
            }
            while (cy >= p.h0) cy -= p.h0; // of the next frame
        }
    }
    int const numCand = inOrder(false, [&](int i) { return i < mine ? candidates[i] : 0; }, [&](int i, int before) {
        if (i < mine) slotBase[begin + 32 * i] = (kept >> i) & 1u ? before : -1;
    });

    // How the screening cuts its work (see `shapeCost`): the first threads try a cut each, and the
    // cheapest is taken; of two that cost the same, the one with fewer ranges, then larger blocks.
    int const tiles = (numCand + kScreenTile - 1) / kScreenTile;
    int const least = max(1, (tiles + kSegmentTiles - 1) / kSegmentTiles); // a place in a range fits 16 bits
    if (tid < kShapeThreads)
    {
        int const numQueries = counters[kNumQueries];
        int const segments = least + tid / kMaxScreenWarps, group = maxGroup - kScreenQueries * (tid % kMaxScreenWarps);
        unsigned long long best = ~0ull; // the cost, then the cut's number
        if (numQueries > 0 && tiles > 0 && tid < kShapeOptions && group >= kScreenQueries)
        {
            // the partial results have to fit their buffers
            int const most = max(least, min(min(kMaxSegments, tiles), kStoredSegments * (p.hs * p.ws) / numQueries));
            unsigned long long const cost
                = segments <= most ? shapeCost(segments, group, numQueries, tiles, sms, maxBlocks) : ~0ull;
            if (cost != ~0ull) best = (cost << 8) | static_cast<unsigned>(tid);
        }
        for (int d = 16; d > 0; d >>= 1) best = min(best, __shfl_xor_sync(kAllLanes, best, d));
        if (lane == 0) sShape[warp] = best;
    }
    __syncthreads();
    if (tid == 0)
    {
        unsigned long long best = ~0ull;
        for (int w = 0; w < kShapeThreads / 32; ++w) best = min(best, sShape[w]);
        int const option = static_cast<int>(best & 255u);
        counters[kNumCandidates] = numCand;
        counters[kSegmentsUsed] = best == ~0ull ? least : least + option / kMaxScreenWarps;
        counters[kGroupSize] = best == ~0ull ? maxGroup : maxGroup - kScreenQueries * (option % kMaxScreenWarps);
        *refined = static_cast<float>(counters[kSelected]); // this kernel runs whatever the frame: it reports the number
    }
}
static_assert(kPruneThreads == 32 * 32 && kPruneRows <= 32, "kPrune adds up over 32 warps, and a thread's rows are 32 bits");

// A place among `n` for candidate `i`, as if drawn at random: a bijection of [0, n).
//
// The matching goes through the candidates in the order of their places and keeps, per query, a
// threshold that only the best so far have passed. In the order the memory lies in, the good
// matches of a query come in runs (one object, one frame), and every run floods the pools; in a
// scattered order every stretch of candidates is a sample of the whole memory, the thresholds are
// right after a few hundred candidates, and the pools fill at the rate the matching kernel plans
// its cuts for.
__device__ __forceinline__ int scatter(int i, int n)
{
    int const bits = 32 - __clz(max(n - 1, 1)); // n <= 2^bits
    unsigned const mask = (1u << bits) - 1u;
    unsigned x = static_cast<unsigned>(i);
    do // each line is a bijection of the numbers of `bits` bits; out of range, go round again
    {
        x = (x * 0x9E3779B1u) & mask;
        x ^= x >> ((bits + 1) / 2);
        x = (x * 0x85EBCA6Bu) & mask;
        x ^= x >> ((bits + 1) / 2);
    } while (x >= static_cast<unsigned>(n));
    return static_cast<int>(x);
}

// Expands the kept coarsest memory cells into fine-level candidates: the memory row of each, at
// the candidate's place.
__global__ void kCandidateRows(int const* counters, int const* slotBase, int* candRow, RefineParams p)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n0 = p.h0 * p.w0;
    if (m >= p.frames * n0) return;
    int slot = slotBase[m];
    if (slot < 0) return;
    int const numCand = counters[kNumCandidates];
    int t = m / n0, c0 = m % n0;
    int cy = c0 / p.w0, cx = c0 % p.w0;
    int ns = p.hs * p.ws, r0 = p.r * p.rq;
    for (int dy = 0; dy < r0; ++dy)
        for (int dx = 0; dx < r0; ++dx)
        {
            int y = cy * r0 + dy, x = cx * r0 + dx;
            if (y < p.hs && x < p.ws) candRow[scatter(slot++, numCand)] = t * ns + y * p.ws + x;
        }
}

// Two FP16 numbers side by side in a word.
__device__ __forceinline__ unsigned halfPair(float lo, float hi)
{
    __half2 const pair = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned const*>(&pair);
}

// The candidates' operand of the screening product is their key and the squares of it, 128 FP16
// numbers each; the table holds the key (zero past CK channels), and the screening squares it.
// The lane 4 g + t has the candidate g of a tile of eight (see `product`) and loads two 16-byte
// pieces of it: the words [j] = channels 8 j + 2 t and + 1 of the key, j = 0..3 and 4..7. The
// pieces lie so that each of a warp's two loads takes 512 bytes in a row.
constexpr int kTilePieces = 8 * kScreenTile; // pieces of a tile
// The piece k of the candidate g of a tile, for the lanes t.
__device__ __forceinline__ size_t tablePiece(size_t tile, int g, int t, int k) { return (tile * 2 + k) * 32 + (4 * g + t); }
constexpr int kPieceStep = 32; // from a lane's first piece to its second

// The operands of the matching, gathered once per frame: the kernels that use them (the screening
// eight times over) then find them side by side, where in the tensors every number of a query or
// a candidate is a cache line of its own.
//
// Blocks below `candBlocks`, one thread per candidate and t (a warp per tile): the candidate's
// pieces and its scale. The places between the last candidate and the end of its tile get a scale
// that lets none of them pass a threshold.
//
// The other blocks, one warp per refined query: lane l writes the query's terms (e, -2 e k) of
// the channels 2 l and 2 l + 1 in FP32 (zero past CK channels), and the warp sum_c e_c k_c^2.
__global__ void kGather(int const* counters, int const* candRow, void const* memKey, float* candScale, uint4* table,
    int const* qList, void const* qKey, void const* qSel, float4* qTerms, float* qOffset, unsigned candBlocks,
    RefineParams p)
{
    if (blockIdx.x >= candBlocks)
    {
        int const lane = threadIdx.x & 31;
        int const slot = static_cast<int>((blockIdx.x - candBlocks) * (blockDim.x >> 5) + (threadIdx.x >> 5));
        if (slot >= counters[kNumQueries]) return; // whole warps
        int const ns = p.hs * p.ws, pos = qList[slot];
        float4 term = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float offset = 0.0f;
        if (2 * lane < p.ck)
        {
            size_t const at = static_cast<size_t>(2 * lane) * ns + pos;
            float const k0 = ld(qKey, at, p.qHalf), e0 = selectionOf(ld(qSel, at, p.qHalf), p.selLogits);
            float const k1 = ld(qKey, at + ns, p.qHalf), e1 = selectionOf(ld(qSel, at + ns, p.qHalf), p.selLogits);
            term = make_float4(e0, -2.0f * e0 * k0, e1, -2.0f * e1 * k1);
            offset = fmaf(e1 * k1, k1, e0 * k0 * k0);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) offset += __shfl_xor_sync(kAllLanes, offset, off);
        qTerms[static_cast<size_t>(slot) * (kMaxCk / 2) + lane] = term;
        if (lane == 0) qOffset[slot] = offset;
        return;
    }
    unsigned const i = blockIdx.x * blockDim.x + threadIdx.x;
    int const slot = static_cast<int>(i >> 2), t = static_cast<int>(i & 3u);
    int const numCand = counters[kNumCandidates];
    if (slot >= (numCand + kScreenTile - 1) / kScreenTile * kScreenTile) return;
    uint4* const dst = table + tablePiece(slot / kScreenTile, slot % kScreenTile, t, 0);
    if (slot >= numCand)
    {
        dst[0] = dst[kPieceStep] = make_uint4(0u, 0u, 0u, 0u);
        if (t == 0) candScale[slot] = negInf();
        return;
    }
    size_t const row = static_cast<size_t>(candRow[slot]) * (static_cast<size_t>(p.ck) + 1);
    if (t == 0) candScale[slot] = -ld(memKey, row + p.ck, p.memHalf) * (1.0f / sqrtf(static_cast<float>(p.ck)));
    unsigned key[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int const c = 8 * j + 2 * t;
        key[j] = c < p.ck ? halfPair(ld(memKey, row + c, p.memHalf), ld(memKey, row + c + 1, p.memHalf)) : 0u;
    }
    dst[0] = make_uint4(key[0], key[1], key[2], key[3]);
    dst[kPieceStep] = make_uint4(key[4], key[5], key[6], key[7]);
}

// Puts the `topk` best of a warp's pool of at most N contenders at its front, in an order that
// does not depend on how the pool came about: by similarity, and of two equal ones the earlier
// candidate first. A contender's place is the number of contenders that go before it, which
// every lane counts for its own N / 32 entries.
//
// The screening leaves a query's contenders in an order that depends on which queries shared
// its block, and that changes from call to call (the list of queries is filled by whichever
// thread comes first). Sums in FP32 depend on their order in the last bit, so without this the
// same inputs would give outputs that differ in a few hundred FP16 values out of millions, and
// two runs of a clip would never give the same matte.
template <int N>
__device__ __forceinline__ void orderPool(float* poolSim, int* poolIdx, int& count, int topk, int lane)
{
    constexpr int kEach = N / 32;
    float sim[kEach];
    int idx[kEach], place[kEach];
#pragma unroll
    for (int i = 0; i < kEach; ++i)
    {
        int const e = lane + 32 * i;
        bool const has = e < count;
        sim[i] = has ? poolSim[e] : negInf();
        idx[i] = has ? poolIdx[e] : 0x7fffffff;
        place[i] = has ? 0 : N; // an empty place goes nowhere
    }
    for (int j = 0; j < count; ++j)
    {
        float const s = poolSim[j];
        int const c = poolIdx[j];
#pragma unroll
        for (int i = 0; i < kEach; ++i) place[i] += (s > sim[i]) | ((s == sim[i]) & (c < idx[i]));
    }
    __syncwarp(); // every lane has read the pool
#pragma unroll
    for (int i = 0; i < kEach; ++i)
        if (place[i] < topk)
        {
            poolSim[place[i]] = sim[i];
            poolIdx[place[i]] = idx[i];
        }
    __syncwarp();
    count = min(count, topk);
}

// ---- Matching ------------------------------------------------------------------------------
//
// The similarity of a query and a memory candidate is upstream's anisotropic L2,
//     s_m * sum_c e_c (m_c - k_c)^2,      s_m = -shrinkage_m / sqrt(CK),
// and every refined query needs its top-k over all candidates: typically a thousand queries
// against seven thousand candidates at 1920x1080, several times that at 3840x2160. Expanded, the
// sum is the product of two vectors of 2 CK numbers, (-2 e k, e) of the query and (m, m^2) of the
// candidate, plus the query's sum_c e_c k_c^2, so the sums of 16 queries and 8 candidates are
// one small matrix product, which the tensor cores do on FP16 operands (adding up in FP32) about
// twice as fast as an SM does the multiply-adds, and without a load per multiply-add.
//
// FP16 operands are rounded, and the three parts nearly cancel for a good match: on real frames
// the sums are off by up to 0.01, where a query's 30th and 31st best are often closer than that
// and its 30th and 40th best 0.1 to 0.3 apart. So the product only screens. kScreen keeps per
// query the candidates that came out best, never fewer than kKeepMin of them, and kMerge works
// out the similarities of those in FP32 and takes the top-k of that: the result is the exact
// matching's unless ten candidates lie within the screen's rounding of the top-k-th.

// One step of the product, d += a * b for 16 queries x 8 candidates x 16 terms, with the operands
// as `mma.sync` wants them: lane 4 g + t holds
//   of a: the rows g and g + 8 (a query each), their columns 2 t, 2 t + 1 and 2 t + 8, 2 t + 9;
//   of b: the column g (a candidate), its rows 2 t, 2 t + 1 and 2 t + 8, 2 t + 9;
//   of d: the rows g and g + 8, their columns 2 t and 2 t + 1;
// two FP16 numbers to a register for a and b. GPUs before the RTX 30 series have the instruction
// for eight terms at a time only, which takes the same registers half by half: TERMS is 16 or 8,
// and 16 means 8 twice where there is nothing else.
template <int TERMS>
__device__ __forceinline__ void product(float d[4], unsigned const a[4], unsigned b0, unsigned b1)
{
#if __CUDA_ARCH__ >= 800
    if (TERMS == 16)
    {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
        return;
    }
#endif
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// A contender is one word: its screened similarity as the bits of an FP16 number that is not
// positive (larger bits <-> a worse match), then its place in the range of candidates. A smaller
// word is a better contender, and contenders of one pool have different places, so no two of
// their words are equal.
//
// The similarity of the words that begin like `key`: what a candidate has to beat to come before them.
__device__ __forceinline__ float screenFloor(unsigned key)
{
    return __half2float(__ushort_as_half(static_cast<unsigned short>(key >> 16)));
}
constexpr unsigned kNoContender = 0xffffffffu; // above every contender's word
constexpr unsigned kWorstKey = 0xfc00ffffu;    // the last word a contender can have: a similarity of -inf

static_assert((kKeepMax + 3) / 4 + 4 <= kLanePool && kLanePool <= 32,
    "after a cut a lane has room for two tiles' contenders, and what a lane holds fits a byte");
static_assert(kKeepMax % 32 == 0 && kMergeKeep <= kKeepMax && kMaxTopK <= kKeepMin,
    "a cut leaves the top-k and a margin, and the merge's contenders fit its pool");
static_assert(kPoolStride % 32 == 4, "lanes that hold equally many contenders write to different banks");

// Words of shared memory a screening warp has: its queries' pools.
constexpr int kScreenWarpWords = kScreenQueries * kPoolStride;

// Two of the candidates' scales as one load.
struct alignas(8) ScalePair
{
    float a, b;
};

// The squares of two FP16 numbers side by side in a word.
__device__ __forceinline__ unsigned squares(unsigned pair)
{
    __half2 const h = *reinterpret_cast<__half2 const*>(&pair);
    __half2 const s = __hmul2(h, h);
    return *reinterpret_cast<unsigned const*>(&s);
}

// Screening. A warp serves 16 queries against one range of the candidates, eight candidates (a
// tile) at a time, with the queries' terms in registers for the whole range; the warps of a block
// serve different queries against the same range, so that all but the first of them find a tile
// in the SM's cache. Each warp leaves its queries' contenders in `segKey`, at most kKeepMax per
// query and range; kMerge combines the ranges.
//
// The work, queries x candidates, is cut into blocks of (group of queries) x (range of
// candidates), and a block has an SM to itself: kPrune picks the cut for the frame (see
// shapeCost). The products are what the work is; the rest is kept out of their way:
//
//   - A tile's keys come straight from global memory, 32 bytes per lane in two loads, each of
//     which takes 512 bytes in a row for the warp; those of the next tile are asked for before
//     this tile's products. Squaring them here is cheaper than loading the squares.
//   - A lane has four similarities of a tile, two for each of its two queries, and four lanes
//     have a query's. Each lane keeps the contenders it finds for a query in places of its own,
//     every fourth of the query's pool: it writes every similarity to its next place and moves
//     on if that one beat the query's threshold, which costs the warp nothing.
//   - When a lane has no room for another two tiles, the warp cuts its pools: every query that
//     holds more than kKeepMax contenders gets a threshold that its best kKeepMin to kKeepMax
//     pass, and what passes goes back to the pools, a query's spread evenly over its four lanes.
//     A range of a thousand candidates is cut about five times.
//   - The threshold is a word that the right number of contenders lie at or below: a guess is
//     tried, each lane counts those of its 32 contenders that lie below, and four lanes add up;
//     then the guess is moved by bisection. The first guess is the mean of the similarities, which
//     for the best of a set of matches (many more near the threshold than far above it) leaves
//     about four in ten below: three tries are enough.
template <int TERMS>
__global__ void kScreen(int const* counters, float4 const* qTerms, float const* qOffset, float const* candScale,
    uint4 const* table, unsigned* segKey, int* segCount, RefineParams p)
{
    extern __shared__ unsigned sScreen[];
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    int const numQueries = counters[kNumQueries], segments = counters[kSegmentsUsed], group = counters[kGroupSize];
    int const first = (blockIdx.x / segments) * group;
    if (first >= numQueries) return; // nothing to do for the whole block
    int const segment = blockIdx.x % segments;
    int const slot = first + warp * kScreenQueries; // this warp's first query, as a position in the query list
    int const mine = min(min(first + group, numQueries) - slot, kScreenQueries); // and how many it has
    if (mine <= 0) return; // the warps of a block share nothing but the cache

    // The queries' operand: for the rows g and g + 8, the lane's four columns of each block of 16
    // terms. Blocks 0..3 are -2 e k of the channels (the candidate's key goes with them), blocks
    // 4..7 are e (with its squares). A row without a query is zero.
    unsigned a[8][4];
    float offset[2]; // sum_c e_c k_c^2 of the two queries
    bool real[2];
#pragma unroll
    for (int which = 0; which < 2; ++which)
    {
        int const i = g + 8 * which;
        real[which] = i < mine;
        int const q = slot + min(i, mine - 1);
        offset[which] = real[which] ? qOffset[q] : 0.0f;
        float4 const* const terms = qTerms + static_cast<size_t>(q) * (kMaxCk / 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) // the channels 8 j + 2 t and + 1: columns 2 t, 2 t + 1 (j even) or 2 t + 8, 2 t + 9 (j odd) of block j / 2
        {
            float4 term = terms[4 * j + t];
            if (!real[which]) term = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            a[j >> 1][2 * (j & 1) + which] = halfPair(term.y, term.w);
            a[4 + (j >> 1)][2 * (j & 1) + which] = halfPair(term.x, term.z);
        }
    }

    // The pools of the lane's two queries; its own places in them are t, t + 4, t + 8, ... The
    // pools of a warp's rows lie four words further apart than they are long, so that lanes that
    // hold equally many write to different banks of the shared memory.
    int const pool0 = (warp * kScreenQueries + g) * kPoolStride, pool1 = pool0 + 8 * kPoolStride; // words of sScreen
    int at0 = pool0 + t, at1 = pool1 + t;            // where its next contender goes
    unsigned bound0 = kWorstKey, bound1 = kWorstKey; // the queries' thresholds as words: no contender lies above
    float tau0 = real[0] ? negInf() : -negInf();     // and as similarities; a row without a query lets nothing pass
    float tau1 = real[1] ? negInf() : -negInf();
    int kept0 = 0, kept1 = 0;                        // the queries' contenders after the last cut

    int const numCand = counters[kNumCandidates];
    int const numTiles = (numCand + kScreenTile - 1) / kScreenTile;
    int const perSegment = (numTiles + segments - 1) / segments;
    int const tileBegin = min(segment * perSegment, numTiles);
    int const tiles = min(tileBegin + perSegment, numTiles) - tileBegin; // of this range
    // The lane's share of a tile: two pieces of the candidate g, and the scales of the candidates 2 t and 2 t + 1.
    uint4 const* const pieces = table + tablePiece(tileBegin, g, t, 0);
    ScalePair const* const scales
        = reinterpret_cast<ScalePair const*>(candScale + static_cast<size_t>(tileBegin) * kScreenTile + 2 * t);
    auto fetch = [&](uint4* words, ScalePair& scale, int index) {
        uint4 const* const src = pieces + static_cast<size_t>(index) * kTilePieces;
        words[0] = src[0], words[1] = src[kPieceStep];
        scale = scales[index * (kScreenTile / 2)];
    };
    // One tile: its similarities, and what becomes of them.
    auto screen = [&](uint4 const* w, ScalePair scale, int index) {
        float sum[4] = {offset[0], offset[0], offset[1], offset[1]};
        product<TERMS>(sum, a[0], w[0].x, w[0].y);
        product<TERMS>(sum, a[1], w[0].z, w[0].w);
        product<TERMS>(sum, a[2], w[1].x, w[1].y);
        product<TERMS>(sum, a[3], w[1].z, w[1].w);
        product<TERMS>(sum, a[4], squares(w[0].x), squares(w[0].y));
        product<TERMS>(sum, a[5], squares(w[0].z), squares(w[0].w));
        product<TERMS>(sum, a[6], squares(w[1].x), squares(w[1].y));
        product<TERMS>(sum, a[7], squares(w[1].z), squares(w[1].w));
        float const v0 = sum[0] * scale.a, v1 = sum[1] * scale.b;
        float const v2 = sum[2] * scale.a, v3 = sum[3] * scale.b;
        // Every word is written to the lane's next place; one that passed keeps it.
        unsigned const place = static_cast<unsigned>(index) * kScreenTile + 2 * t;
        unsigned const half0 = halfPair(fminf(v0, -0.0f), fminf(v1, -0.0f));
        unsigned const half1 = halfPair(fminf(v2, -0.0f), fminf(v3, -0.0f));
        sScreen[at0] = (half0 << 16) | place;
        if (v0 > tau0) at0 += 4;
        sScreen[at0] = (half0 & 0xffff0000u) | (place + 1u);
        if (v1 > tau0) at0 += 4;
        sScreen[at1] = (half1 << 16) | place;
        if (v2 > tau1) at1 += 4;
        sScreen[at1] = (half1 & 0xffff0000u) | (place + 1u);
        if (v3 > tau1) at1 += 4;
    };

    uint4 wa[2], wb[2];
    ScalePair sa = {0.0f, 0.0f}, sb = {0.0f, 0.0f};
    wa[0] = wa[1] = wb[0] = wb[1] = make_uint4(0u, 0u, 0u, 0u);
    if (tiles > 0) fetch(wa, sa, 0);
    for (int index = 0;; index += 2) // two tiles a round: one's operands are in registers while the other's arrive
    {
        bool full = false;
        if (index < tiles)
        {
            if (index + 1 < tiles) fetch(wb, sb, index + 1);
            screen(wa, sa, index);
            if (index + 1 < tiles)
            {
                if (index + 2 < tiles) fetch(wa, sa, index + 2);
                screen(wb, sb, index + 1);
            }
            // No room for another two tiles' contenders in some lane?
            full = __any_sync(kAllLanes, max(at0 - pool0, at1 - pool1) > 4 * (kLanePool - 4) + t);
        }
        bool const last = index + 2 >= tiles; // the range is through: a last cut, then the lists
        if (last || full)
        {
            // The cut. The lane takes its contenders into registers (an empty place counts as a
            // word above all others); the rows add up how many theirs hold, the first halves of
            // the words (for the mean) and find the least word.
            int const n0 = (at0 - pool0) >> 2, n1 = (at1 - pool1) >> 2;
            unsigned e0[kLanePool], e1[kLanePool];
            unsigned sum0 = 0u, sum1 = 0u, least0 = kNoContender, least1 = kNoContender;
#pragma unroll
            for (int j = 0; j < kLanePool; ++j)
            {
                e0[j] = j < n0 ? sScreen[pool0 + 4 * j + t] : kNoContender;
                e1[j] = j < n1 ? sScreen[pool1 + 4 * j + t] : kNoContender;
                sum0 += e0[j] >> 16;
                sum1 += e1[j] >> 16;
                least0 = min(least0, e0[j]);
                least1 = min(least1, e1[j]);
            }
            sum0 -= static_cast<unsigned>(kLanePool - n0) * 0xffffu;
            sum1 -= static_cast<unsigned>(kLanePool - n1) * 0xffffu;
            unsigned held = static_cast<unsigned>(n0) | (static_cast<unsigned>(n1) << 16);
#pragma unroll
            for (int off = 1; off <= 2; off <<= 1) // over the four lanes of a row
            {
                held += __shfl_xor_sync(kAllLanes, held, off);
                sum0 += __shfl_xor_sync(kAllLanes, sum0, off);
                sum1 += __shfl_xor_sync(kAllLanes, sum1, off);
                least0 = min(least0, __shfl_xor_sync(kAllLanes, least0, off));
                least1 = min(least1, __shfl_xor_sync(kAllLanes, least1, off));
            }
            int const held0 = held & 0xffffu, held1 = held >> 16;
            // A query with more than kKeepMax gets a new threshold, the word `trial` once
            // kKeepMin..kKeepMax of its contenders lie at or below it: fewer than kKeepMin lie at
            // or below `low`, more than kKeepMax at or below `high`. The others keep everything.
            bool const cut0 = held0 > kKeepMax, cut1 = held1 > kKeepMax;
            bool open0 = cut0, open1 = cut1;
            unsigned low0 = least0, high0 = bound0 | 0xffffu, low1 = least1, high1 = bound1 | 0xffffu;
            int need0 = kKeepMin, need1 = kKeepMin;
            unsigned trial0 = kNoContender - 1u, trial1 = kNoContender - 1u;
            if (cut0) trial0 = (static_cast<unsigned>(static_cast<float>(sum0) / static_cast<float>(held0)) << 16) | 0xffffu;
            if (cut1) trial1 = (static_cast<unsigned>(static_cast<float>(sum1) / static_cast<float>(held1)) << 16) | 0xffffu;
            unsigned own0 = n0, own1 = n1; // the lane's contenders at or below the trial words
            // The search halves what lies between `low` and `high`, so 32 tries are the most it can take.
            for (int tries = 0; tries < 34 && __any_sync(kAllLanes, open0 || open1); ++tries)
            {
                own0 = 0u, own1 = 0u;
#pragma unroll
                for (int j = 0; j < kLanePool; ++j)
                {
                    own0 += e0[j] <= trial0;
                    own1 += e1[j] <= trial1;
                }
                unsigned below = own0 | (own1 << 16);
                below += __shfl_xor_sync(kAllLanes, below, 1);
                below += __shfl_xor_sync(kAllLanes, below, 2);
                int const below0 = below & 0xffffu, below1 = below >> 16;
                if (open0)
                {
                    if (below0 >= need0 && below0 <= kKeepMax)
                        open0 = false;
                    else
                    {
                        if (below0 < need0) low0 = trial0;
                        else high0 = trial0;
                        // No two words are equal, so there is always a word between; if there were not, `low` would do.
                        if (high0 - low0 < 2u) trial0 = low0, need0 = 0;
                        else trial0 = low0 + ((high0 - low0) >> 1);
                    }
                }
                if (open1)
                {
                    if (below1 >= need1 && below1 <= kKeepMax)
                        open1 = false;
                    else
                    {
                        if (below1 < need1) low1 = trial1;
                        else high1 = trial1;
                        if (high1 - low1 < 2u) trial1 = low1, need1 = 0;
                        else trial1 = low1 + ((high1 - low1) >> 1);
                    }
                }
            }
            // What stays goes back, a query's i-th contender to place i of its pool: every lane
            // then holds a quarter of them, whatever it held before. The lanes of a row tell each
            // other how many of theirs stay, a byte each.
            unsigned stay0 = own0 << (8 * t), stay1 = own1 << (8 * t);
#pragma unroll
            for (int off = 1; off <= 2; off <<= 1)
            {
                stay0 |= __shfl_xor_sync(kAllLanes, stay0, off);
                stay1 |= __shfl_xor_sync(kAllLanes, stay1, off);
            }
            unsigned const before = (1u << (8 * t)) - 1u; // the bytes of the row's lanes before this one
            int to0 = static_cast<int>(((stay0 & before) * 0x01010101u) >> 24);
            int to1 = static_cast<int>(((stay1 & before) * 0x01010101u) >> 24);
            kept0 = static_cast<int>((stay0 * 0x01010101u) >> 24);
            kept1 = static_cast<int>((stay1 * 0x01010101u) >> 24);
            __syncwarp(); // every lane has its contenders in registers before their places are written
#pragma unroll
            for (int j = 0; j < kLanePool; ++j)
            {
                if (e0[j] <= trial0) sScreen[pool0 + to0++] = e0[j];
                if (e1[j] <= trial1) sScreen[pool1 + to1++] = e1[j];
            }
            __syncwarp();
            at0 = pool0 + 4 * ((kept0 + 3 - t) >> 2) + t;
            at1 = pool1 + 4 * ((kept1 + 3 - t) >> 2) + t;
            if (cut0) bound0 = trial0, tau0 = screenFloor(trial0);
            if (cut1) bound1 = trial1, tau1 = screenFloor(trial1);
        }
        if (last) break;
    }
    // What the range hands on: the queries' pools, which hold their contenders in the first
    // places. A lane writes its 16 places of a pool as four pieces, and the four lanes of a row
    // write theirs side by side: the word 16 m + 4 t + i of a list is the contender 4 (4 m + i) + t.
#pragma unroll
    for (int which = 0; which < 2; ++which)
    {
        if (!real[which]) continue;
        size_t const list = static_cast<size_t>(slot + g + 8 * which) * segments + segment;
        unsigned const* const pool = sScreen + (which ? pool1 : pool0) + t;
        uint4* const dst = reinterpret_cast<uint4*>(segKey + list * kKeepMax) + t;
#pragma unroll
        for (int m = 0; m < kKeepMax / 16; ++m)
            dst[4 * m] = make_uint4(pool[16 * m], pool[16 * m + 4], pool[16 * m + 8], pool[16 * m + 12]);
        if (t == 0) segCount[list] = which ? kept1 : kept0;
    }
}

// What the launch of the screening kernel depends on: the device, and what a test asks for.
struct Tuning
{
    int warps; // warps of a block if a test asks for a number, else 0
    int sms;   // SMs the work is cut for
    int most;  // warps a block can have: what an SM has shared memory and registers for
    int terms; // terms of a tensor-core product: 16, or 8 if a test asks
};
std::atomic<int> gForcedWarps{0}, gForcedSms{0}, gForcedTerms{0};

Tuning tuning()
{
    static Tuning const device = [] {
        Tuning t{0, 64, 4, 16};
        int id = 0, value = 0;
        if (cudaGetDevice(&id) != cudaSuccess) return t;
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, id) == cudaSuccess && value > 0) t.sms = value;
        int shared = 48 * 1024, registers = 255; // of a block, of a thread
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlockOptin, id) == cudaSuccess && value > 0)
            shared = value;
        cudaFuncAttributes wide{}, narrow{};
        if (cudaFuncGetAttributes(&wide, kScreen<16>) == cudaSuccess && cudaFuncGetAttributes(&narrow, kScreen<8>) == cudaSuccess
            && wide.numRegs > 0 && narrow.numRegs > 0)
            registers = wide.numRegs > narrow.numRegs ? wide.numRegs : narrow.numRegs;
        int const byShared = shared / static_cast<int>(kScreenWarpWords * sizeof(unsigned));
        int const byRegisters = 65536 / (32 * registers); // an SM's register file
        t.most = byShared < byRegisters ? byShared : byRegisters;
        if (t.most < 1) t.most = 1;
        if (t.most > kMaxScreenWarps) t.most = kMaxScreenWarps;
        return t;
    }();
    Tuning t = device;
    if (int const w = gForcedWarps.load()) t.warps = w;
    if (int const n = gForcedSms.load()) t.sms = n;
    if (gForcedTerms.load() == 8) t.terms = 8;
    return t;
}

//! Most warps of a screening block: what an SM holds, or fewer if a test asks.
int screenWarps(Tuning const& tune) { return tune.warps > 0 && tune.warps < tune.most ? tune.warps : tune.most; }

//! Blocks the screening kernel is launched with: what kPrune may cut a frame's work into.
int screenBlocks(RefineParams const& p, Tuning const& tune, int warps)
{
    int const most = (p.hs * p.ws + warps * kScreenQueries - 1) / (warps * kScreenQueries);
    return 4 * tune.sms > kStoredSegments * most ? 4 * tune.sms : kStoredSegments * most;
}

// Screening with products of TERMS terms. Returns 0 on success.
template <int TERMS>
int launchScreen(RefineParams const& p, int const* counters, float4 const* qTerms, float const* qOffset,
    float const* candScale, uint4 const* table, unsigned* segKey, int* segCount, int warps, int blocks, cudaStream_t stream)
{
    static std::atomic<size_t> allowed{48 * 1024}; // shared memory a block of this kernel may ask for
    size_t const shared = static_cast<size_t>(warps) * kScreenWarpWords * sizeof(unsigned);
    if (shared > allowed.load())
    {
        if (cudaFuncSetAttribute(kScreen<TERMS>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared))
            != cudaSuccess)
            return 1;
        allowed.store(shared);
    }
    kScreen<TERMS><<<blocks, warps * 32, shared, stream>>>(counters, qTerms, qOffset, candScale, table, segKey, segCount, p);
    return 0;
}

// The readout of every refined query, a warp per query: the contenders its ranges handed on are
// cut to the best by their screened similarity (kKeepMin to kMergeKeep of them, found like the
// thresholds of the screening), the similarities of those are worked out in FP32, the top-k of
// that are put in an order of their own (see orderPool) and turned into weights, and the weights
// applied to the memory values.
//
// The exact similarity is sum_c m_c (e_c m_c - 2 e_c k_c) + sum_c e_c k_c^2, two fused
// multiply-adds per channel (on real keys the rounding error is that of the squared differences,
// ~1e-5), times the candidate's scale. A lane works out a contender's, channel after channel,
// from the candidate's key as kGather left it (eight loads) and the query's terms.
//
// A query's work is a chain of memory accesses, each of which a lane waits several hundred cycles
// for, so what counts is how many times a lane waits, not how much it fetches: everything that
// can be asked for at once is, before the first answer is used (all range counts and lists and
// the query's terms; the keys of both contenders a lane works on; the previous frame's values
// together with the first memory rows; the memory rows `kMergeRows` at a time). With FP16 values
// a lane takes eight neighbouring channels, which are one 16-byte load from each memory row, so a
// row is one load per lane of the warp.
constexpr int kMergeRows = 16; // memory rows a lane asks for at once

template <typename TV, typename TO>
__global__ void kMerge(int const* counters, int const* qList, float4 const* qTerms, float const* qOffset,
    unsigned const* segKey, int const* segCount, int const* candRow, float const* candScale, uint4 const* table,
    void const* memKey, TV const* memValue, void const* last, TO* fine, RefineParams p)
{
    __shared__ float4 sTerm[kQueriesPerBlock][kMaxCk / 2];
    __shared__ float sPoolSim[kQueriesPerBlock][kKeepMax];
    __shared__ int sPoolIdx[kQueriesPerBlock][kKeepMax];
    constexpr int kEach = kKeepMax / 32; // a lane's words of a range's list
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int slot = blockIdx.x * kQueriesPerBlock + warp;
    int const ns = p.hs * p.ws;
    int const numQueries = counters[kNumQueries], segments = counters[kSegmentsUsed], pos = qList[min(slot, ns - 1)];
    if (slot >= numQueries) return; // warps are independent here
    float* poolSim = sPoolSim[warp];
    int* poolIdx = sPoolIdx[warp];
    float4* const terms = sTerm[warp];
    size_t const lists = static_cast<size_t>(slot) * segments;

    // Everything the lane needs from memory first: the ranges' counts and lists, and the query's
    // terms (e, -2 e k) of the channels 2 lane and 2 lane + 1.
    int n[kMaxSegments];
    unsigned key[kMaxSegments][kEach];
#pragma unroll
    for (int g = 0; g < kMaxSegments; ++g)
    {
        size_t const list = lists + min(g, segments - 1);
        n[g] = segCount[list];
#pragma unroll
        for (int e = 0; e < kEach; ++e) key[g][e] = segKey[list * kKeepMax + lane + 32 * e];
    }
    terms[lane] = qTerms[static_cast<size_t>(slot) * (kMaxCk / 2) + lane];
    float const offset = qOffset[slot]; // sum_c e_c k_c^2

    int total = 0;
    unsigned scores = 0u, least = kNoContender; // of the first halves of the lane's words, and the least of the words
#pragma unroll
    for (int g = 0; g < kMaxSegments; ++g)
    {
        if (g >= segments) n[g] = 0;
        total += n[g];
#pragma unroll
        for (int e = 0; e < kEach; ++e)
        {
            int const word = lane + 32 * e; // of the list: the contender 4 (4 m + i) + t, for word = 16 m + 4 t + i (see kScreen)
            bool const has = ((word >> 4) << 4) + ((word & 3) << 2) + ((word >> 2) & 3) < n[g];
            key[g][e] = has ? key[g][e] : kNoContender;
            scores += has ? key[g][e] >> 16 : 0u;
            least = min(least, key[g][e]);
        }
    }
    // The contenders to work out exactly are those at or below the word `trial`: all of them,
    // or the best by the screen, kKeepMin to kMergeKeep (two ranges can hold the same word, but
    // fewer do than that window is wide).
    unsigned trial = kNoContender - 1u;
    if (total > kMergeKeep)
    {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            scores += __shfl_xor_sync(kAllLanes, scores, off);
            least = min(least, __shfl_xor_sync(kAllLanes, least, off));
        }
        unsigned low = least, high = kNoContender - 1u; // too few at or below the one, too many at or below the other
        int need = kKeepMin;
        trial = (static_cast<unsigned>(static_cast<float>(scores) / static_cast<float>(total)) << 16) | 0xffffu;
        for (int tries = 0; tries < 34; ++tries) // the search halves what lies between `low` and `high`
        {
            int below = 0;
#pragma unroll
            for (int g = 0; g < kMaxSegments; ++g)
#pragma unroll
                for (int e = 0; e < kEach; ++e) below += key[g][e] <= trial;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) below += __shfl_xor_sync(kAllLanes, below, off);
            if (below >= need && below <= kMergeKeep) break;
            if (below < need) low = trial;
            else high = trial;
            if (high - low < 2u) trial = low, need = 0; // cannot be; `low` would do
            else trial = low + ((high - low) >> 1);
        }
    }
    unsigned stay = 0u; // a bit per (range, word of this lane)
#pragma unroll
    for (int g = 0; g < kMaxSegments; ++g)
#pragma unroll
        for (int e = 0; e < kEach; ++e)
            if (key[g][e] <= trial) stay |= 1u << (kEach * g + e);
    int inclusive = __popc(stay); // how many of them the lanes up to this one hold
#pragma unroll
    for (int d = 1; d < 32; d <<= 1)
    {
        int const v = __shfl_up_sync(kAllLanes, inclusive, d);
        if (lane >= d) inclusive += v;
    }
    int count = min(__shfl_sync(kAllLanes, inclusive, 31), kKeepMax);
    {
        int const numCand = counters[kNumCandidates];
        int const perSegment = ((numCand + kScreenTile - 1) / kScreenTile + segments - 1) / segments * kScreenTile; // candidates of a range
        int at = inclusive - __popc(stay);
#pragma unroll
        for (int g = 0; g < kMaxSegments; ++g)
#pragma unroll
            for (int e = 0; e < kEach; ++e)
                if ((stay >> (kEach * g + e)) & 1u)
                {
                    if (at < kKeepMax) poolIdx[at] = g * perSegment + static_cast<int>(key[g][e] & 0xffffu);
                    ++at;
                }
    }
    __syncwarp();

    // Their similarities, exactly: the lane takes the contenders `lane` and `lane + 32`.
    if (p.memHalf)
    {
        // It asks for the keys of both before it works on either.
        uint4 piece[kEach][2][4]; // [contender][piece][t]: the words 4 piece.. of the channels 8 word + 2 t and + 1
        float scale[kEach];
#pragma unroll
        for (int e = 0; e < kEach; ++e)
        {
            scale[e] = 0.0f;
#pragma unroll
            for (int t = 0; t < 4; ++t) piece[e][0][t] = piece[e][1][t] = make_uint4(0u, 0u, 0u, 0u);
            if (lane + 32 * e >= count) continue;
            int const cand = poolIdx[lane + 32 * e];
            scale[e] = candScale[cand];
#pragma unroll
            for (int t = 0; t < 4; ++t)
            {
                uint4 const* const src = table + tablePiece(cand / kScreenTile, cand % kScreenTile, t, 0);
                piece[e][0][t] = src[0];
                piece[e][1][t] = src[kPieceStep];
            }
        }
#pragma unroll
        for (int e = 0; e < kEach; ++e)
        {
            if (lane + 32 * e >= count) continue;
            float acc = 0.0f;
#pragma unroll
            for (int pair = 0; pair < kMaxCk / 2; ++pair) // the channels 2 pair and + 1: the word pair / 4 of t = pair % 4
            {
                if (2 * pair >= p.ck) break;
                uint4 const& from = piece[e][pair >> 4][pair & 3];
                unsigned const word = ((pair >> 2) & 3) == 0 ? from.x : ((pair >> 2) & 3) == 1 ? from.y : ((pair >> 2) & 3) == 2 ? from.z : from.w;
                float2 const m = __half22float2(*reinterpret_cast<__half2 const*>(&word));
                float4 const term = terms[pair];
                acc = fmaf(m.x, fmaf(term.x, m.x, term.y), acc);
                acc = fmaf(m.y, fmaf(term.z, m.y, term.w), acc);
            }
            poolSim[lane + 32 * e] = (acc + offset) * scale[e];
        }
    }
    else
    {
#pragma unroll 1
        for (int e = 0; e < kEach; ++e)
        {
            int const mine = lane + 32 * e;
            if (mine >= count) continue;
            int const cand = poolIdx[mine];
            size_t const row = static_cast<size_t>(candRow[cand]) * (static_cast<size_t>(p.ck) + 1);
            float acc = 0.0f;
            for (int c = 0; c < p.ck; c += 2)
            {
                float const m0 = ld(memKey, row + c, 0), m1 = ld(memKey, row + c + 1, 0);
                float4 const term = terms[c >> 1];
                acc = fmaf(m0, fmaf(term.x, m0, term.y), acc);
                acc = fmaf(m1, fmaf(term.z, m1, term.w), acc);
            }
            poolSim[mine] = (acc + offset) * candScale[cand];
        }
    }
    __syncwarp();
    orderPool<kKeepMax>(poolSim, poolIdx, count, p.topk, lane);

    // Softmax over the pool (one entry per lane), then the readout.
    bool has = lane < count;
    float sim = has ? poolSim[lane] : negInf();
    int cand = has ? poolIdx[lane] : 0;
    float top = sim;
    for (int off = 16; off > 0; off >>= 1) top = fmaxf(top, __shfl_xor_sync(kAllLanes, top, off));
    float weight = has ? expf(sim - top) : 0.0f;
    float sum = weight;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(kAllLanes, sum, off);
    int const row = candRow[cand];
    __syncwarp();
    if (has)
    {
        poolSim[lane] = weight / sum;
        poolIdx[lane] = row;
    }
    __syncwarp();
    if (std::is_same<TV, __half>::value && p.cv % 8 == 0)
    {
        auto const rows = reinterpret_cast<__half const*>(memValue);
        for (int g = lane; g * 8 < p.cv; g += 32)
        {
            float prev[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (last != nullptr && p.lastPacked) // the eight channels are one load
                unpack8(ld16(static_cast<__half const*>(last) + static_cast<size_t>(pos) * paddedChannels(p.cv) + g * 8), prev);
            else if (last != nullptr)
            {
#pragma unroll
                for (int i = 0; i < 8; ++i) prev[i] = ld(last, static_cast<size_t>(g * 8 + i) * ns + pos, p.lastHalf);
            }
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int base = 0; base < count; base += kMergeRows)
            {
                uint4 raw[kMergeRows];
#pragma unroll
                for (int i = 0; i < kMergeRows; ++i) // past the pool's end: its last row once more, unused
                    raw[i] = ld16(rows + static_cast<size_t>(poolIdx[min(base + i, count - 1)]) * p.cv + g * 8);
#pragma unroll
                for (int i = 0; i < kMergeRows; ++i)
                {
                    if (base + i >= count) break;
                    float v[8];
                    unpack8(raw[i], v);
                    float const w = poolSim[base + i];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(w, v[j], acc[j]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) stT(fine, static_cast<size_t>(g * 8 + i) * ns + pos, acc[i] - prev[i]);
        }
        return;
    }
    for (int c = lane; c < p.cv; c += 32)
    {
        float acc = 0.0f;
        for (int k = 0; k < count; ++k)
            acc = fmaf(poolSim[k], ldT(memValue, static_cast<size_t>(poolIdx[k]) * p.cv + c), acc);
        size_t at = static_cast<size_t>(c) * ns + pos;
        if (last != nullptr)
            acc -= ld(last, p.lastPacked ? static_cast<size_t>(pos) * paddedChannels(p.cv) + c : at, p.lastHalf);
        stT(fine, at, acc);
    }
}

size_t align(size_t n) { return (n + 255) & ~static_cast<size_t>(255); }

struct Workspace
{
    int* counters;
    int* sel0Flag;
    int* sel0List;
    int* qList;
    float* score;
    int* slotBase;
    int* candRow;
    float* candScale;
    uint4* table;    // the candidates' keys as the screening loads them
    float4* qTerms;  // the queries' terms
    float* qOffset;
    unsigned* segKey;
    int* segCount;
    int slots; // most candidates, in whole tiles
    size_t bytes;
};

Workspace layout(RefineParams const& p, void* base)
{
    size_t n0 = static_cast<size_t>(p.h0) * p.w0, ns = static_cast<size_t>(p.hs) * p.ws;
    size_t r0 = static_cast<size_t>(p.r) * p.rq;
    size_t maxCand = (static_cast<size_t>(p.maxKeep) * r0 * r0 + kScreenTile - 1) / kScreenTile * kScreenTile; // whole tiles
    // The buffers start at multiples of 256 bytes of memory: a tile's operands are whole cache lines.
    char* b = static_cast<char*>(base);
    size_t const lead = (256 - reinterpret_cast<uintptr_t>(base) % 256) % 256;
    size_t off = lead;
    Workspace w{};
    auto take = [&](size_t bytes) { char* q = b + off; off += align(bytes); return q; };
    w.counters = reinterpret_cast<int*>(take(kNumCounters * sizeof(int)));
    w.sel0Flag = reinterpret_cast<int*>(take(n0 * sizeof(int)));
    w.sel0List = reinterpret_cast<int*>(take(n0 * sizeof(int)));
    w.qList = reinterpret_cast<int*>(take(ns * sizeof(int)));
    w.score = reinterpret_cast<float*>(take(p.frames * n0 * sizeof(float)));
    w.slotBase = reinterpret_cast<int*>(take(p.frames * n0 * sizeof(int)));
    w.candRow = reinterpret_cast<int*>(take(maxCand * sizeof(int)));
    w.candScale = reinterpret_cast<float*>(take(maxCand * sizeof(float)));
    w.table = reinterpret_cast<uint4*>(take(maxCand * 8 * sizeof(uint4)));
    w.qTerms = reinterpret_cast<float4*>(take(ns * (kMaxCk / 2) * sizeof(float4)));
    w.qOffset = reinterpret_cast<float*>(take(ns * sizeof(float)));
    w.segKey = reinterpret_cast<unsigned*>(take(ns * kStoredSegments * kKeepMax * sizeof(unsigned)));
    w.segCount = reinterpret_cast<int*>(take(ns * kStoredSegments * sizeof(int)));
    w.slots = static_cast<int>(maxCand);
    w.bytes = off - lead + 256;
    return w;
}

unsigned blocks(size_t n, unsigned perBlock) { return static_cast<unsigned>((n + perBlock - 1) / perBlock); }

// MAE_TRT_PLUGIN_TRACE=1 prints how long every kernel of a call took, in microseconds, measured on
// the GPU with events; the call then waits for the stream once, at its end (for debugging only).
struct Trace
{
    static constexpr int kMost = 16;
    bool on;
    cudaStream_t stream;
    cudaEvent_t events[kMost];
    char const* names[kMost];
    int count = 0;
    int const* counters = nullptr; // of the call, to print how the frame's work was cut
    explicit Trace(cudaStream_t s)
        : on(enabled()), stream(s)
    {
        mark("start");
    }
    ~Trace()
    {
        if (!on) return;
        cudaStreamSynchronize(stream);
        std::fprintf(stderr, "[MaeSparseRefine]");
        for (int i = 1; i < count; ++i)
        {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, events[i - 1], events[i]);
            std::fprintf(stderr, " %s %.1f", names[i], ms * 1000.0f);
        }
        int c[kNumCounters] = {};
        if (counters != nullptr && cudaMemcpy(c, counters, sizeof(c), cudaMemcpyDeviceToHost) == cudaSuccess)
            std::fprintf(stderr, " | %d queries x %d candidates in %d ranges, %d queries to a block", c[kNumQueries],
                c[kNumCandidates], c[kSegmentsUsed], c[kGroupSize]);
        std::fprintf(stderr, "\n");
        for (int i = 0; i < count; ++i) cudaEventDestroy(events[i]);
    }
    static bool enabled()
    {
        static const bool value = [] {
            char const* v = std::getenv("MAE_TRT_PLUGIN_TRACE");
            return v != nullptr && v[0] == '1';
        }();
        return value;
    }
    void mark(char const* what)
    {
        if (!on || count == kMost) return;
        cudaEventCreate(&events[count]);
        cudaEventRecord(events[count], stream);
        names[count++] = what;
    }
};

template <typename TV, typename TO>
int enqueue(RefineParams const& p, RefineTensors const& t, void* workspace, cudaStream_t stream)
{
    Workspace w = layout(p, workspace);
    int n0 = p.h0 * p.w0, ns = p.hs * p.ws, rows = p.frames * n0;
    size_t resetN = n0 > kNumCounters ? n0 : kNumCounters;
    Trace trace(stream);
    trace.counters = w.counters;
    void const* last = p.subtract ? t.last : nullptr;
    // The upsampling's first threads clear what the selection counts with; a grid so small that
    // it has too few of them gets a launch for that.
    size_t const cleared = p.coarseHalf ? launchUpsample<__half, TO>(p, t, last, w.counters, w.sel0Flag, stream)
                                        : launchUpsample<float, TO>(p, t, last, w.counters, w.sel0Flag, stream);
    if (cleared < resetN) kReset<<<blocks(resetN, 256), 256, 0, stream>>>(w.counters, w.sel0Flag, n0);
    trace.mark("upsample");
    kSelect<<<blocks(static_cast<size_t>(p.hp) * p.wp, 256), 256, 0, stream>>>(
        t.uncert, w.counters, w.sel0Flag, w.sel0List, w.qList, p);
    trace.mark("select");
    if (p.affinityHalf)
        kScore<__half><<<blocks(rows, 256), 256, 0, stream>>>(static_cast<__half const*>(t.affinity0), t.factors0,
            t.invalid0, t.locations0, w.counters, w.sel0List, w.score, p);
    else
        kScore<float><<<blocks(rows, 256), 256, 0, stream>>>(static_cast<float const*>(t.affinity0), t.factors0,
            t.invalid0, t.locations0, w.counters, w.sel0List, w.score, p);
    trace.mark("score");
    Tuning const tune = tuning();
    int const warps = screenWarps(tune), maxBlocks = screenBlocks(p, tune, warps);
    kPrune<<<1, kPruneThreads, 0, stream>>>(w.score, static_cast<int const*>(t.memKeep), w.counters, w.slotBase,
        t.count, warps * kScreenQueries, tune.sms, maxBlocks, p);
    trace.mark("prune");
    kCandidateRows<<<blocks(rows, 256), 256, 0, stream>>>(w.counters, w.slotBase, w.candRow, p);
    trace.mark("candidates");
    unsigned const candBlocks = blocks(static_cast<size_t>(w.slots) * 4, 256);
    kGather<<<candBlocks + blocks(ns, 8), 256, 0, stream>>>(w.counters, w.candRow, t.memKey, w.candScale, w.table, w.qList,
        t.qKey, t.qSel, w.qTerms, w.qOffset, candBlocks, p);
    trace.mark("gather");
    if (tune.terms == 8 ? launchScreen<8>(p, w.counters, w.qTerms, w.qOffset, w.candScale, w.table, w.segKey, w.segCount,
                              warps, maxBlocks, stream)
                        : launchScreen<16>(p, w.counters, w.qTerms, w.qOffset, w.candScale, w.table, w.segKey, w.segCount,
                              warps, maxBlocks, stream))
        return 1;
    trace.mark("match");
    kMerge<TV, TO><<<blocks(ns, kQueriesPerBlock), kQueriesPerBlock * 32, 0, stream>>>(w.counters, w.qList, w.qTerms,
        w.qOffset, w.segKey, w.segCount, w.candRow, w.candScale, w.table, t.memKey, static_cast<TV const*>(t.memValue), last,
        static_cast<TO*>(t.fine), p);
    trace.mark("merge");
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
} // namespace

char const* refineUnsupported(RefineParams const& p)
{
    if (p.topk < 1 || p.topk > kMaxTopK) return "top_k must be between 1 and 32";
    if (p.ck < 2 || p.ck > kMaxCk || (p.ck & 1)) return "the number of key channels must be even and at most 64";
    if (p.frames * p.h0 * p.w0 > kMaxMemRows0) return "the coarsest memory level may hold at most 32768 locations";
    if (p.r < 1 || p.rq < 1 || p.maxKeep < 1) return "invalid grid ratios";
    if (static_cast<long long>(p.maxKeep) * p.r * p.rq * p.r * p.rq > static_cast<long long>(kStoredSegments) * kSegmentTiles * kScreenTile)
        return "too many memory candidates";
    if (p.subtract != 0 && p.subtract != 1) return "subtract must be 0 or 1";
    if (p.lastPacked != 0 && (p.lastPacked != 1 || !p.subtract || !p.lastHalf))
        return "only an FP16 `last` can be channels-last";
    if (p.coarseScaled != 0 && (p.coarseScaled != 1 || p.rq != 1))
        return "coarse_scaled is for the step from the coarsest grid";
    return nullptr;
}

size_t refineWorkspaceSize(RefineParams const& p) { return layout(p, nullptr).bytes; }

void refineTuning(int matchWarps, int sms, int terms)
{
    gForcedWarps.store(matchWarps > 0 && matchWarps <= kMaxScreenWarps ? matchWarps : 0);
    gForcedSms.store(sms > 0 ? sms : 0);
    gForcedTerms.store(terms == 8 ? 8 : 0);
}

int refineEnqueue(RefineParams const& p, RefineTensors const& t, void* workspace, cudaStream_t stream)
{
    if (refineUnsupported(p)) return 1;
    if (p.valueHalf) return p.fineHalf ? enqueue<__half, __half>(p, t, workspace, stream)
                                       : enqueue<__half, float>(p, t, workspace, stream);
    return p.fineHalf ? enqueue<float, __half>(p, t, workspace, stream) : enqueue<float, float>(p, t, workspace, stream);
}
} // namespace mae
