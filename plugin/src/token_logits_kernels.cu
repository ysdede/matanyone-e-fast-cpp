#include "token_logits_kernels.h"

#include "kernel_common.h"

namespace mae
{
namespace
{
constexpr int kLogitsRound = 4; // pixels a warp asks for at once

// A warp takes `kLogitsRound` pixels at a time. Lane l has channels 8l .. 8l+7 of each, which in
// FP16 are one 16-byte load, so the tokens of a pixel are one load of the warp and whole lines of
// memory; the loads of a round are all asked for before the first is used. The lanes' parts are
// added up pairwise, the same way for every pixel.
template <typename T>
__global__ void kTokenLogits(T const* tokens, float* logits, TokenLogitsParams p)
{
    int const lane = threadIdx.x & 31;
    unsigned const warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned const first = warp * kLogitsRound;
    if (first >= static_cast<unsigned>(p.n)) return;
    int const c0 = 8 * lane;
    Strides const s{static_cast<size_t>(p.c), 1};
    float w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) w[k] = c0 + k < p.c ? p.weight[c0 + k] : 0.0f;
    float v[kLogitsRound][8];
#pragma unroll
    for (int i = 0; i < kLogitsRound; ++i)
#pragma unroll
        for (int k = 0; k < 8; ++k) v[i][k] = 0.0f;
    if (c0 < p.c)
    {
#pragma unroll
        for (int i = 0; i < kLogitsRound; ++i)
            if (first + i < static_cast<unsigned>(p.n)) load8(tokens, s, first + i, c0, p.c, v[i]);
    }
    float part[kLogitsRound];
#pragma unroll
    for (int i = 0; i < kLogitsRound; ++i)
    {
        float a = 0.0f, b = 0.0f; // two chains of four
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            a = fmaf(w[2 * k], fmaxf(v[i][2 * k], 0.0f), a);
            b = fmaf(w[2 * k + 1], fmaxf(v[i][2 * k + 1], 0.0f), b);
        }
        part[i] = a + b;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int i = 0; i < kLogitsRound; ++i) part[i] += __shfl_xor_sync(0xffffffffu, part[i], off);
    if (lane < kLogitsRound && first + lane < static_cast<unsigned>(p.n))
    {
        float mine = part[0];
#pragma unroll
        for (int i = 1; i < kLogitsRound; ++i)
            if (lane == i) mine = part[i];
        logits[first + lane] = mine + p.bias;
    }
}
} // namespace

char const* tokenLogitsUnsupported(TokenLogitsParams const& p)
{
    if (p.n < 1) return "no tokens";
    if (p.c < 8 || p.c > kLogitsMaxChannels || p.c % 8) return "the number of channels must be a multiple of 8, at most 256";
    return nullptr;
}

int tokenLogitsEnqueue(TokenLogitsParams const& p, void const* tokens, float* logits, cudaStream_t stream)
{
    unsigned const warps = (static_cast<unsigned>(p.n) + kLogitsRound - 1) / kLogitsRound;
    unsigned const blocks = (warps + 3) / 4;
    if (p.half)
        kTokenLogits<__half><<<blocks, 128, 0, stream>>>(static_cast<__half const*>(tokens), logits, p);
    else
        kTokenLogits<float><<<blocks, 128, 0, stream>>>(static_cast<float const*>(tokens), logits, p);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
