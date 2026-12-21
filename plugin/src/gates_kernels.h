// The arithmetic of a recurrent update of the sensory memory as one kernel:
//
//     forget = sigmoid(v[0 .. c)),  update = sigmoid(v[c .. 2c)),  value = tanh(v[2c .. 3c))
//     out    = forget * state * (1 - update) + update * value
//
// `values` is what the update's convolution produced, which the engines compute in FP16; `state`
// is the memory, FP32. With stock layers the three groups of channels are each converted to FP32
// (three copies of a feature map) before a fourth layer does the arithmetic. Here the FP16 data
// is read as it lies and the result is written once in FP32, the memory itself, and once in FP16,
// which is what the next frame's decoder reads: it would otherwise convert the memory itself,
// before its matte.
#pragma once

#include "layout.h"

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
struct GatesParams
{
    int c;          // channels of the memory; `values` has three times as many
    int h, w;
    int valuesHalf; // storage of `values`: 1 = FP16, 0 = FP32
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* gatesUnsupported(GatesParams const& p);

//! Queues the kernel on `stream`. `values` is [3 c, h, w] in the type of `p` and the layout its
//! strides say; `state` and `out` are FP32 [c, h, w], channel-first; `outHalf` is FP16 [c, h, w]
//! in the layout its strides say. Returns 0 on success, else the CUDA error code.
int gatesEnqueue(GatesParams const& p, void const* values, Strides valuesStrides, float const* state, float* out,
    void* outHalf, Strides outHalfStrides, cudaStream_t stream);
} // namespace mae
