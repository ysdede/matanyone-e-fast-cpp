// Tokens to a feature map: `out = relu(tokens)` (or just `tokens`), handed over as a map.
//
// A transformer keeps a feature map as tokens, [pixels, channels], and its convolutions want
// [channels, height, width]. In memory, tokens already are the channel-last layout TensorRT's
// FP16 convolutions work on - but TensorRT does not see that, so going from one to the other
// through a transposition costs a rearranging copy, plus a pass for the ReLU in front of the
// convolution. This layer is that ReLU, reading tokens and writing the map in whichever layout
// its consumer takes.
#pragma once

#include "layout.h"

#include <cuda_runtime.h>

namespace mae
{
struct TokenMapParams
{
    int c;    // channels
    int h, w;
    int half; // storage of both tensors: 1 = FP16, 0 = FP32
    int relu; // 1: relu on the way
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* tokenMapUnsupported(TokenMapParams const& p);

//! Queues the kernel on `stream`. `tokens` is [h * w, c], `map` is [c, h, w] in the layout its
//! strides say, both in the type of `p`. Returns 0 on success, else the CUDA error code.
int tokenMapEnqueue(TokenMapParams const& p, void const* tokens, void* map, Strides mapStrides, cudaStream_t stream);
} // namespace mae
