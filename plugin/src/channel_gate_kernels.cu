#include "channel_gate_kernels.h"

#include "kernel_common.h"

#include <type_traits>

namespace mae
{
namespace
{
constexpr int kChunk = 256; // pixels per block

inline int chunksOf(ChannelGateParams const& p) { return (p.h * p.w + kChunk - 1) / kChunk; }

// Step 1: the sum of every channel over the pixels of one chunk. One thread per pixel and eight
// channels; the threads of a warp add up among themselves, then the warps' sums are added in
// order, so the result does not depend on timing.
template <typename T, bool PACKED>
__global__ void kGateSums(T const* x, float* partial, ChannelGateParams p, Strides sx)
{
    __shared__ float sWarp[kChunk / 32][8];
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    unsigned const pixel = blockIdx.x * kChunk + threadIdx.x;
    int const first = blockIdx.y * 8;
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (pixel < pixels)
    {
        if (PACKED)
            unpack8(ld16(x + static_cast<size_t>(pixel) * sx.pixel + first), v);
        else
        {
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (first + k < p.c)
                    v[k] = ldT(x, static_cast<size_t>(pixel) * sx.pixel + static_cast<size_t>(first + k) * sx.channel);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] += __shfl_down_sync(0xffffffffu, v[k], offset);
    }
    if ((threadIdx.x & 31) == 0)
    {
#pragma unroll
        for (int k = 0; k < 8; ++k) sWarp[threadIdx.x >> 5][k] = v[k];
    }
    __syncthreads();
    if (threadIdx.x < 8 && first + static_cast<int>(threadIdx.x) < p.c)
    {
        float sum = 0.0f;
#pragma unroll
        for (int warp = 0; warp < kChunk / 32; ++warp) sum += sWarp[warp][threadIdx.x];
        partial[static_cast<size_t>(blockIdx.x) * p.c + first + threadIdx.x] = sum;
    }
}

// Step 2: one thread per channel adds up its chunks, and once all means are known works out the
// channel's weight from those of its neighbours.
__global__ void kGateWeights(float const* partial, float* weight, ChannelGateParams p, int chunks)
{
    extern __shared__ float sMean[];
    int const c = threadIdx.x;
    float sum = 0.0f;
    for (int i = 0; i < chunks; ++i) sum += partial[static_cast<size_t>(i) * p.c + c];
    sMean[c] = sum / static_cast<float>(p.h * p.w);
    __syncthreads();
    int const pad = (p.taps - 1) / 2;
    float acc = 0.0f;
    for (int j = 0; j < p.taps; ++j)
    {
        int const at = c + j - pad;
        if (at >= 0 && at < p.c) acc = fmaf(p.weight[j], sMean[at], acc);
    }
    weight[c] = 1.0f / (1.0f + expf(-acc));
}

// Step 3: one thread per pixel and eight channels. Every map may have its own layout, so that
// TensorRT can hand each over as its producer made it and take the result as its consumer reads it.
template <typename T, bool RELU>
__global__ void kGate(T const* x, T const* r, float const* weight, T* out, T* outRelu, ChannelGateParams p, Strides sx,
    Strides sr, Strides so, Strides sor)
{
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    unsigned const pixel = blockIdx.x * kChunk + threadIdx.x;
    if (pixel >= pixels) return;
    int const first = blockIdx.y * 8;
    float a[8], b[8], w[8], y[8];
    // Everything is requested before the first value is used: the thread waits for memory once.
    load8(x, sx, pixel, first, p.c, a);
    load8(r, sr, pixel, first, p.c, b);
#pragma unroll
    for (int k = 0; k < 8; ++k) w[k] = first + k < p.c ? weight[first + k] : 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = first + k < p.c ? fmaf(a[k], w[k], b[k]) : 0.0f; // zero in the layout's padding
    store8(out, so, pixel, first, p.c, y);
    if (RELU)
    {
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = fmaxf(y[k], 0.0f);
        store8(outRelu, sor, pixel, first, p.c, y);
    }
}

// A value as it reads back from a map of type T.
template <typename T>
__device__ __forceinline__ float stored(float v)
{
    return std::is_same<T, __half>::value ? __half2float(__float2half(v)) : v;
}

// Step 3 with the prediction. Again one thread per pixel and eight channels, but with the
// threads of a pixel side by side (a warp holds whole pixels), so that they can add up their
// parts of the pixel's prediction among themselves: pairs, pairs of pairs and so on.
template <typename T, bool RELU>
__global__ void kGatePred(T const* x, T const* r, float const* weight, T* out, T* outRelu, float* logits,
    ChannelGateParams p, Strides sx, Strides sr, Strides so, Strides sor)
{
    int const groups = (p.c + 7) >> 3; // a power of two up to 32
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    unsigned const t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const pixel = t / groups;
    int const first = static_cast<int>(t - pixel * groups) << 3;
    float part = 0.0f;
    if (pixel < pixels)
    {
        float a[8], b[8], w[8], y[8];
        load8(x, sx, pixel, first, p.c, a);
        load8(r, sr, pixel, first, p.c, b);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = first + k < p.c ? weight[first + k] : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = first + k < p.c ? fmaf(a[k], w[k], b[k]) : 0.0f;
        store8(out, so, pixel, first, p.c, y);
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = fmaxf(stored<T>(y[k]), 0.0f);
        if (RELU) store8(outRelu, sor, pixel, first, p.c, y);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (first + k < p.c) part = fmaf(p.predWeight[first + k], y[k], part);
    }
    for (int step = 1; step < groups; step <<= 1) part += __shfl_xor_sync(0xffffffffu, part, step);
    if (pixel < pixels && first == 0) logits[pixel] = part + p.predBias;
}

// The prediction on its own, from the stored output, for channel counts that the kernel above
// does not cover: one thread per pixel. It adds up in the same order.
template <typename T>
__global__ void kPred(T const* out, float* logits, ChannelGateParams p, Strides so)
{
    unsigned const pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= static_cast<unsigned>(p.h) * p.w) return;
    float part[kGatePredMaxChannels / 8];
    int const groups = (p.c + 7) >> 3;
    for (int g = 0; g < groups; ++g)
    {
        float acc = 0.0f;
        for (int k = 0; k < 8 && g * 8 + k < p.c; ++k)
        {
            int const c = g * 8 + k;
            acc = fmaf(p.predWeight[c], fmaxf(ldT(out, pixel * so.pixel + static_cast<size_t>(c) * so.channel), 0.0f), acc);
        }
        part[g] = acc;
    }
    for (int step = 1; step < groups; step <<= 1)
        for (int g = 0; g + step < groups; g += 2 * step) part[g] += part[g + step];
    logits[pixel] = part[0] + p.predBias;
}

inline bool predInKernel(ChannelGateParams const& p)
{
    int const groups = (p.c + 7) / 8;
    return p.pred && groups <= 32 && (groups & (groups - 1)) == 0;
}

template <typename T>
void launch(ChannelGateParams const& p, void const* x, Strides sx, void const* r, Strides sr, void* out, Strides so,
    void* outRelu, Strides sor, float* logits, void* workspace, cudaStream_t stream)
{
    int const chunks = chunksOf(p);
    float* partial = static_cast<float*>(workspace);
    float* weight = partial + static_cast<size_t>(chunks) * p.c;
    dim3 const block(kChunk), grid(chunks, (p.c + 7) / 8);
    T const* xs = static_cast<T const*>(x);
    T const* rs = static_cast<T const*>(r);
    T* outs = static_cast<T*>(out);
    T* relus = static_cast<T*>(outRelu);
    if (std::is_same<T, __half>::value && packedLayout(sx)) kGateSums<T, true><<<grid, block, 0, stream>>>(xs, partial, p, sx);
    else kGateSums<T, false><<<grid, block, 0, stream>>>(xs, partial, p, sx);
    kGateWeights<<<1, p.c, static_cast<size_t>(p.c) * sizeof(float), stream>>>(partial, weight, p, chunks);
    if (predInKernel(p))
    {
        unsigned const threads = static_cast<unsigned>(p.h) * p.w * ((p.c + 7) / 8);
        dim3 const byPixel((threads + kChunk - 1) / kChunk);
        if (p.relu) kGatePred<T, true><<<byPixel, block, 0, stream>>>(xs, rs, weight, outs, relus, logits, p, sx, sr, so, sor);
        else kGatePred<T, false><<<byPixel, block, 0, stream>>>(xs, rs, weight, outs, relus, logits, p, sx, sr, so, sor);
        return;
    }
    if (p.relu) kGate<T, true><<<grid, block, 0, stream>>>(xs, rs, weight, outs, relus, p, sx, sr, so, sor);
    else kGate<T, false><<<grid, block, 0, stream>>>(xs, rs, weight, outs, relus, p, sx, sr, so, sor);
    if (p.pred) kPred<T><<<chunks, block, 0, stream>>>(outs, logits, p, so);
}
} // namespace

char const* channelGateUnsupported(ChannelGateParams const& p)
{
    if (p.c < 1 || p.h < 1 || p.w < 1) return "empty feature map";
    if (p.c > kGateMaxChannels) return "at most 1024 channels are supported";
    if (static_cast<long long>(p.h) * p.w > 0x3fffffffLL) return "the feature map is too large";
    if (p.taps < 1 || p.taps > kGateMaxTaps || p.taps % 2 == 0) return "the convolution over the channels needs an odd number of taps, at most 15";
    if (p.pred && p.c > kGatePredMaxChannels) return "a prediction is supported for at most 256 channels";
    return nullptr;
}

size_t channelGateWorkspace(ChannelGateParams const& p)
{
    return (static_cast<size_t>(chunksOf(p)) + 1) * p.c * sizeof(float);
}

int channelGateEnqueue(ChannelGateParams const& p, void const* x, Strides xStrides, void const* r, Strides rStrides,
    void* out, Strides outStrides, void* outRelu, Strides outReluStrides, float* logits, void* workspace,
    cudaStream_t stream)
{
    if (workspace == nullptr || (p.relu && outRelu == nullptr) || (p.pred && logits == nullptr))
        return static_cast<int>(cudaErrorInvalidValue);
    if (p.half)
        launch<__half>(p, x, xStrides, r, rStrides, out, outStrides, outRelu, outReluStrides, logits, workspace, stream);
    else
        launch<float>(p, x, xStrides, r, rStrides, out, outStrides, outRelu, outReluStrides, logits, workspace, stream);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
