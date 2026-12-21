// A decoder block's input as one kernel:
//
//     out = relu(skip + upsample2(g))
//
// `skip` is a feature map of the output's size or, for the full-resolution block, a 1x1
// convolution of the frame which the kernel computes on the way, from the image's bytes. With
// stock layers that is a resize, an addition and an activation (plus the convolution), each of
// which writes a feature map of the output's size; here the map is written once.
//
// With `pool` the layer has a second output: `g` averaged over windows of pool x pool pixels,
// which is what the sensory update takes of a decoder feature map (it sees them all at 1/16 of
// the frame). The kernel has every value of `g` in hand anyway, so the averages cost it a few
// additions instead of another pass over the map.
//
// With `linear` there is no activation, out = skip + upsample2(g): the sum of the two terms of
// a block's shortcut, where both arrive as feature maps (the decoder for still images).
#pragma once

#include "layout.h"

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
constexpr int kSkipUpMaxC = 512;    // channels
constexpr int kSkipUpMaxConvC = 64; // channels when the skip is a convolution of the frame

struct SkipUpParams
{
    int c;    // channels of `g` and of the output
    int h, w; // size of the output (even); `g` has half of it in both directions
    int half; // storage of the feature maps: 1 = FP16, 0 = FP32
    int conv; // 1: `skip` holds the bytes of the frame's image, and the skip is the convolution
              //    below of the [h, w] frame;
              // 0: `skip` is the [c, h, w] feature map itself
    float weight[kSkipUpMaxConvC * 3]; // the convolution, [channel][image channel]
    float bias[kSkipUpMaxConvC];
    FrameBytes frame;                  // with `conv`: where the image lies in the frame
    int pool; // 0, or the window of the averages of `g` to return as well; it divides the size of `g`
    int linear; // 1: no activation, out = skip + upsample2(g)
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* skipUpUnsupported(SkipUpParams const& p);

//! Queues the kernel on `stream`. `skip` is the image's bytes or [c, h, w] (see
//! `SkipUpParams::conv`; the bytes have no strides), `g` [c, h / 2, w / 2], `out` [c, h, w], each
//! feature map in the layout its strides describe. The upsampling
//! is bilinear with half-pixel centres (PyTorch's `align_corners=False`). With `pool`, `pooled`
//! [c, h / 2 / pool, w / 2 / pool] receives the averages of `g`, stored like the other feature
//! maps; it is not used otherwise. Returns 0 on success, else the CUDA error code.
int skipUpEnqueue(SkipUpParams const& p, void const* skip, Strides skipStrides, void const* g, Strides gStrides,
    void* out, Strides outStrides, void* pooled, Strides pooledStrides, cudaStream_t stream);
} // namespace mae
