// A linear layer with one output on relu(tokens), summed in FP32 from tokens the engine keeps in
// FP16:
//
//     logits[pixel] = bias + sum over the channels of weight[channel] * relu(tokens[pixel][channel])
//
// In the object transformer this is the mask prediction in front of the first block: its sign
// decides what the block's attention may look at, so the sum has to be FP32 (in FP16 a few cells
// near zero flip, and the flips spread to every pixel). With stock layers that is a conversion
// of all the tokens to FP32 and a matrix product on the copy; here the FP16 tokens are read as
// they lie. (The predictions behind the blocks come from `MaeChannelGate`, which has the tokens
// in hand.)
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
constexpr int kLogitsMaxChannels = 256; // a warp takes a pixel: eight channels per lane

struct TokenLogitsParams
{
    int n;    // pixels
    int c;    // channels: a multiple of 8
    int half; // storage of the tokens: 1 = FP16, 0 = FP32
    float bias;
    float weight[kLogitsMaxChannels];
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* tokenLogitsUnsupported(TokenLogitsParams const& p);

//! Queues the kernel on `stream`. `tokens` is [n, c] in the type of `p` and `logits` [n], FP32.
//! Returns 0 on success, else the CUDA error code.
int tokenLogitsEnqueue(TokenLogitsParams const& p, void const* tokens, float* logits, cudaStream_t stream);
} // namespace mae
