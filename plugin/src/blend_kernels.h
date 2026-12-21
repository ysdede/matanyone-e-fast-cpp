// The last step of the memory readout as one kernel:
//
//     out = base + delta * weight
//
// `base` is the previous frame's value, `delta` what the readout would change and `weight` (one
// number per pixel) how far the uncertainty head trusts the readout. The engine keeps `base` and
// the result in FP16 and computes this in FP32, so with stock layers it is a conversion, a
// multiplication, an addition and another conversion, each of which writes a feature map; here
// the FP16 data is read and written as it is and the map is written once. `delta` and `weight`
// come in whichever type the layers before hand them over in.
//
// `base` and the result are feature maps that other engines hand over and take: each can be in
// the channels-last layout of TensorRT's FP16 convolutions (HWC8), so that the convolution that
// made or reads it does so without a rearranging copy; the kernel reads and writes four values
// at a time either way, four pixels of a channel or four channels of a pixel.
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
struct BlendParams
{
    int c;        // channels of `base`, `delta` and the output
    int h, w;
    int baseHalf;   // storage of `base`: 1 = FP16, 0 = FP32
    int outHalf;    // storage of the output
    int deltaHalf;  // storage of `delta`
    int weightHalf; // storage of `weight`
    int basePacked; // 1: `base` is channels-last, the channels padded to a multiple of 8 (FP16 only)
    int outPacked;  // the same for the output, whose padding channels are set to zero
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* blendUnsupported(BlendParams const& p);

//! Queues the kernel on `stream`. `base`, `delta` and `out` are [c, h, w] and `weight` [h, w], in
//! the types of `p`; `delta` is channel-first, `base` and `out` as `p` says. Returns 0 on
//! success, else the CUDA error code.
int blendEnqueue(BlendParams const& p, void const* base, void const* delta, void const* weight, void* out,
    cudaStream_t stream);
} // namespace mae
