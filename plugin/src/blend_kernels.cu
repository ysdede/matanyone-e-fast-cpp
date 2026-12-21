#include "blend_kernels.h"

#include "kernel_common.h"

namespace mae
{
namespace
{
// One thread per four pixels and four channels: the pixels' weights are loaded once for them.
// The sixteen values of a map are four loads in either layout: channel-first, four pixels of
// each channel lie side by side; channels-last, four channels of each pixel.
template <typename TB, typename TD, typename TW, typename TO>
__global__ void kBlendQuads(TB const* base, TD const* delta, TW const* weight, TO* out, BlendParams p)
{
    unsigned const quad = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    if (quad >= pixels / 4) return;
    size_t const pixel = static_cast<size_t>(quad) * 4, c8 = paddedChannels(p.c);
    int const first = blockIdx.y * 4;
    float4 const zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 const w = Quad<TW>::load(weight, pixel);
    float4 b[4], d[4]; // [channel], the four pixels
    if (p.basePacked)
    {
        float4 a[4]; // [pixel], the four channels
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = Quad<TB>::load(base, (pixel + j) * c8 + first);
#pragma unroll
        for (int k = 0; k < 4; ++k) b[k] = make_float4(component(a[0], k), component(a[1], k), component(a[2], k), component(a[3], k));
    }
    else
    {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            b[k] = first + k < p.c ? Quad<TB>::load(base, static_cast<size_t>(first + k) * pixels + pixel) : zero;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
        d[k] = first + k < p.c ? Quad<TD>::load(delta, static_cast<size_t>(first + k) * pixels + pixel) : zero;
#pragma unroll
    for (int k = 0; k < 4; ++k) // channels of the padding come out as zero
        b[k] = first + k < p.c
            ? make_float4(fmaf(d[k].x, w.x, b[k].x), fmaf(d[k].y, w.y, b[k].y), fmaf(d[k].z, w.z, b[k].z),
                  fmaf(d[k].w, w.w, b[k].w))
            : zero;
    if (p.outPacked)
    {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            Quad<TO>::store(out, (pixel + j) * c8 + first, make_float4(component(b[0], j), component(b[1], j), component(b[2], j), component(b[3], j)));
    }
    else
    {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (first + k < p.c) Quad<TO>::store(out, static_cast<size_t>(first + k) * pixels + pixel, b[k]);
    }
}

// One thread per pixel and four channels, for maps whose pixels do not come in fours.
template <typename TB, typename TD, typename TW, typename TO>
__global__ void kBlend(TB const* base, TD const* delta, TW const* weight, TO* out, BlendParams p)
{
    unsigned const pixel = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    if (pixel >= pixels) return;
    size_t const c8 = paddedChannels(p.c);
    float const w = ldT(weight, pixel);
    int const first = blockIdx.y * 4;
    float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (p.basePacked) b = Quad<TB>::load(base, pixel * c8 + first);
    float r[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        int const c = first + k;
        r[k] = 0.0f;
        if (c >= p.c) continue;
        size_t const i = static_cast<size_t>(c) * pixels + pixel;
        r[k] = fmaf(ldT(delta, i), w, p.basePacked ? component(b, k) : ldT(base, i));
        if (!p.outPacked) stT(out, i, r[k]);
    }
    if (p.outPacked) Quad<TO>::store(out, pixel * c8 + first, make_float4(r[0], r[1], r[2], r[3]));
}

template <typename TB, typename TD, typename TW, typename TO>
void launch(BlendParams const& p, void const* base, void const* delta, void const* weight, void* out, cudaStream_t stream)
{
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    // Groups of four channels; channels-last, the output's padding is written too.
    unsigned const groups = p.outPacked ? static_cast<unsigned>((p.c + 7) / 8 * 2) : static_cast<unsigned>((p.c + 3) / 4);
    auto b = static_cast<TB const*>(base);
    auto d = static_cast<TD const*>(delta);
    auto w = static_cast<TW const*>(weight);
    auto o = static_cast<TO*>(out);
    if (pixels % 4 == 0)
        kBlendQuads<TB, TD, TW, TO><<<dim3((pixels / 4 + 127) / 128, groups), 128, 0, stream>>>(b, d, w, o, p);
    else
        kBlend<TB, TD, TW, TO><<<dim3((pixels + 255) / 256, groups), 256, 0, stream>>>(b, d, w, o, p);
}

// The sixteen combinations of types, one template argument at a time.
template <typename... Chosen>
struct Pick
{
    template <typename... Flags>
    static void go(BlendParams const& p, void const* base, void const* delta, void const* weight, void* out,
        cudaStream_t stream, int half, Flags... rest)
    {
        if (half) Pick<Chosen..., __half>::go(p, base, delta, weight, out, stream, rest...);
        else Pick<Chosen..., float>::go(p, base, delta, weight, out, stream, rest...);
    }
    static void go(BlendParams const& p, void const* base, void const* delta, void const* weight, void* out,
        cudaStream_t stream)
    {
        launch<Chosen...>(p, base, delta, weight, out, stream);
    }
};
} // namespace

char const* blendUnsupported(BlendParams const& p)
{
    if (p.c < 1 || p.h < 1 || p.w < 1) return "empty feature map";
    if (static_cast<long long>(p.h) * p.w > 0x7fffffffLL || (p.c + 7) / 4 > 65535) return "the feature map is too large";
    if ((p.basePacked && !p.baseHalf) || (p.outPacked && !p.outHalf)) return "only FP16 maps can be channels-last";
    return nullptr;
}

int blendEnqueue(BlendParams const& p, void const* base, void const* delta, void const* weight, void* out,
    cudaStream_t stream)
{
    Pick<>::go(p, base, delta, weight, out, stream, p.baseHalf, p.deltaHalf, p.weightHalf, p.outHalf);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
