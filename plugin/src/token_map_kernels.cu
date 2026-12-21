#include "token_map_kernels.h"

#include "kernel_common.h"

namespace mae
{
namespace
{
constexpr int kChunk = 256; // pixels per block

// One thread per pixel and eight channels.
template <typename T, bool RELU>
__global__ void kTokenMap(T const* tokens, T* map, TokenMapParams p, Strides st, Strides sm)
{
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    unsigned const pixel = blockIdx.x * kChunk + threadIdx.x;
    if (pixel >= pixels) return;
    int const first = blockIdx.y * 8;
    float v[8];
    load8(tokens, st, pixel, first, p.c, v);
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        if (RELU) v[k] = fmaxf(v[k], 0.0f);
        if (first + k >= p.c) v[k] = 0.0f; // zero in the layout's padding
    }
    store8(map, sm, pixel, first, p.c, v);
}

template <typename T>
void launch(TokenMapParams const& p, void const* tokens, void* map, Strides sm, cudaStream_t stream)
{
    dim3 const block(kChunk), grid((p.h * p.w + kChunk - 1) / kChunk, (p.c + 7) / 8);
    Strides const st{static_cast<size_t>(p.c), 1};
    T const* in = static_cast<T const*>(tokens);
    T* out = static_cast<T*>(map);
    if (p.relu) kTokenMap<T, true><<<grid, block, 0, stream>>>(in, out, p, st, sm);
    else kTokenMap<T, false><<<grid, block, 0, stream>>>(in, out, p, st, sm);
}
} // namespace

char const* tokenMapUnsupported(TokenMapParams const& p)
{
    if (p.c < 1 || p.h < 1 || p.w < 1) return "empty feature map";
    if (static_cast<long long>(p.h) * p.w > 0x3fffffffLL) return "the feature map is too large";
    return nullptr;
}

int tokenMapEnqueue(TokenMapParams const& p, void const* tokens, void* map, Strides mapStrides, cudaStream_t stream)
{
    if (p.half) launch<__half>(p, tokens, map, mapStrides, stream);
    else launch<float>(p, tokens, map, mapStrides, stream);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
