// The channel attention at the end of a residual block (upstream's CAResBlock) as one layer:
//
//     weight = sigmoid(conv1d over the channels of (the mean of x over the map))
//     out    = x * weight + r
//
// `x` is the block's second convolution, `r` its shortcut. With stock layers this is a pooling
// layer, a few tiny ones for the weights, and a layer for the multiplication and addition that
// works on channel-first data: TensorRT's convolutions keep FP16 maps channel-last, so `x` and
// `r` are each copied into the other layout in front of it and the result is copied back behind
// it. Here the maps are read and written as they lie. The next block starts with a ReLU, another
// pass over the map with stock layers; with `relu` the layer has relu(out) as a second output.
//
// In the object transformer the block sits between attention layers, which work on tokens,
// [pixels, channels]. `r` can be taken and the result handed over in that shape (`rTokens`,
// `outTokens`): in memory it is the channel-last layout, so nothing is rearranged for it.
#pragma once

#include "layout.h"

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
constexpr int kGateMaxTaps = 15;
constexpr int kGateMaxChannels = 1024; // the weights of all channels are made by one block of threads
constexpr int kGatePredMaxChannels = 256; // with a prediction: its weights travel with the parameters

struct ChannelGateParams
{
    int c;    // channels
    int h, w;
    int half; // storage of the maps: 1 = FP16, 0 = FP32
    int relu; // 1: relu(out) as a second output
    int rTokens;   // 1: `r` is [h * w, c] instead of a map
    int outTokens; // 1: so are the outputs
    int taps; // odd number of taps of the convolution over the channels
    float weight[kGateMaxTaps];
    // 1: also a prediction per pixel, a linear layer on relu(out) (as the output is stored):
    //     logits[pixel] = predBias + sum over the channels of predWeight[channel] * relu(out[channel][pixel])
    // In the object transformer that is the mask prediction between two blocks, which decides
    // what the next block's attention may look at. It takes FP32 sums of a map that the engine
    // keeps in FP16: with stock layers a conversion of the whole map, here a few additions more
    // for the threads that have the values in hand.
    int pred;
    float predBias;
    float predWeight[kGatePredMaxChannels];
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* channelGateUnsupported(ChannelGateParams const& p);

//! Bytes of scratch memory `channelGateEnqueue` needs.
size_t channelGateWorkspace(ChannelGateParams const& p);

//! Queues the kernels on `stream`. All maps are [c, h, w] in the type of `p`, each in the layout
//! its strides say; `outRelu` is only written with `p.relu` and `logits` ([h * w], FP32) only
//! with `p.pred`. `workspace` has to stay untouched by others until the kernels have run.
//! Returns 0 on success, else the CUDA error code.
int channelGateEnqueue(ChannelGateParams const& p, void const* x, Strides xStrides, void const* r, Strides rStrides,
    void* out, Strides outStrides, void* outRelu, Strides outReluStrides, float* logits, void* workspace,
    cudaStream_t stream);
} // namespace mae
