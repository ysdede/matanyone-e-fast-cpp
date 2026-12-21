#include "gates_kernels.h"

#include "kernel_common.h"

#include <type_traits>

namespace mae
{
namespace
{
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// One thread per pixel and eight channels. Along a row of threads the pixels are neighbours, so
// that what they read of the channel-first memory, and write to it, lies side by side; in the
// channel-last layout a thread's eight values of each group are one 16-byte load.
template <typename T, bool PACKED_IN, bool PACKED_OUT>
__global__ void kGates(T const* values, float const* state, float* out, __half* outHalf, GatesParams p, Strides sv,
    Strides so)
{
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    unsigned const pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixels) return;
    int const first = blockIdx.y * 8;
    float v[3][8], s[8], r[8];
    if (PACKED_IN)
    {
        // Everything is requested before the first value is used: the thread waits for memory once.
        T const* at = values + static_cast<size_t>(pixel) * sv.pixel + first;
        uint4 raw[3];
#pragma unroll
        for (int g = 0; g < 3; ++g) raw[g] = ld16(at + g * p.c);
#pragma unroll
        for (int k = 0; k < 8; ++k) s[k] = state[static_cast<size_t>(first + k) * pixels + pixel];
#pragma unroll
        for (int g = 0; g < 3; ++g) unpack8(raw[g], v[g]);
    }
    else
    {
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            int const c = first + k;
            bool const real = c < p.c;
#pragma unroll
            for (int g = 0; g < 3; ++g)
                v[g][k] = real ? ldT(values, static_cast<size_t>(pixel) * sv.pixel + static_cast<size_t>(g * p.c + c) * sv.channel)
                               : 0.0f;
            s[k] = real ? state[static_cast<size_t>(c) * pixels + pixel] : 0.0f;
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        float const update = sigmoid(v[1][k]);
        r[k] = sigmoid(v[0][k]) * s[k] * (1.0f - update) + update * tanhf(v[2][k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        int const c = first + k;
        if (c >= p.c)
        {
            r[k] = 0.0f; // padding of the channel-last layout
            continue;
        }
        out[static_cast<size_t>(c) * pixels + pixel] = r[k];
        if (!PACKED_OUT) outHalf[static_cast<size_t>(pixel) * so.pixel + static_cast<size_t>(c) * so.channel] = __float2half(r[k]);
    }
    if (PACKED_OUT) st16(outHalf + static_cast<size_t>(pixel) * so.pixel + first, pack8(r));
}

template <typename T>
void launch(GatesParams const& p, void const* values, Strides sv, float const* state, float* out, void* outHalf,
    Strides so, cudaStream_t stream)
{
    unsigned const pixels = static_cast<unsigned>(p.h) * p.w;
    dim3 const block(256), grid((pixels + 255) / 256, (p.c + 7) / 8);
    T const* in = static_cast<T const*>(values);
    __half* half = static_cast<__half*>(outHalf);
    // The three groups start at a multiple of eight channels only if the memory has such a number.
    bool const packedIn = std::is_same<T, __half>::value && packedLayout(sv) && p.c % 8 == 0;
    bool const packedOut = packedLayout(so);
    if (packedIn && packedOut) kGates<T, true, true><<<grid, block, 0, stream>>>(in, state, out, half, p, sv, so);
    else if (packedIn) kGates<T, true, false><<<grid, block, 0, stream>>>(in, state, out, half, p, sv, so);
    else if (packedOut) kGates<T, false, true><<<grid, block, 0, stream>>>(in, state, out, half, p, sv, so);
    else kGates<T, false, false><<<grid, block, 0, stream>>>(in, state, out, half, p, sv, so);
}
} // namespace

char const* gatesUnsupported(GatesParams const& p)
{
    if (p.c < 1 || p.h < 1 || p.w < 1) return "empty feature map";
    if (static_cast<long long>(p.h) * p.w > 0x7fffffffLL || (p.c + 7) / 8 > 65535) return "the feature map is too large";
    return nullptr;
}

int gatesEnqueue(GatesParams const& p, void const* values, Strides valuesStrides, float const* state, float* out,
    void* outHalf, Strides outHalfStrides, cudaStream_t stream)
{
    if (p.valuesHalf) launch<__half>(p, values, valuesStrides, state, out, outHalf, outHalfStrides, stream);
    else launch<float>(p, values, valuesStrides, state, out, outHalf, outHalfStrides, stream);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
