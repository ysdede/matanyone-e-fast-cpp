// Alpha head of the decoder as one kernel: ReLU, 3x3 convolution to one channel and clamp, plus
// the average-pooled features the sensory update needs.
//
// The decoder's last feature map is FP16 while the alpha matte has to be computed in FP32. With
// stock layers that costs a conversion of the whole full-resolution map (several times the cost
// of the convolution itself). Here the FP16 values are read once and accumulated in FP32.
//
// Optionally the kernel also finishes the feature map itself. The decoder's last block ends by
// adding its shortcut, a 1x1 convolution of the frame plus an upsampled half-resolution map:
//
//     features = x + conv1x1(frame) + upsample2(g)
//
// With `shortcut` set, `x` is the block's output before that addition and the kernel adds the
// rest while it reads the pixel, so the sum never exists as a feature map of its own. The frame
// is read from the image's bytes.
//
// With `encoderInput` on top of that, the kernel also writes what the mask encoder's first
// convolution reads: the normalised frame with the matte as a fourth channel, in 2x2 blocks
// (that convolution runs on blocks, see ops.StemConv):
//
//     encoderInput[(2 py + px) * 4 + c][by][bx] = (normalised frame, matte)[c][2 by + py][2 bx + px]
//
// It has both at hand, which saves the next engine a conversion of the frame, a copy that joins
// the two and one that regroups them.
//
// `encoderInput` 2 writes the matte's blocks alone, [4, h / 2, w / 2]:
//
//     encoderInput[2 py + px][by][bx] = matte[2 by + py][2 bx + px]
//
// for a mask encoder that is given the frame's share of its first convolution ready-made: a
// still image is predicted many times, and that share is the same every time. Stored with room
// for eight channels per block, the four unused ones are written as zeros.
//
// With `pooledMatte` the window averages of the matte are a result of their own: what the memory
// keeps of a matte at the pooled resolution, which otherwise takes another pass over the matte.
#pragma once

#include "layout.h"

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
constexpr int kAlphaMaxC = 16; // the decoder's last feature map has 16 channels
constexpr int kAlphaMaxPool = 32;
constexpr size_t kAlphaMaxShared = 48 * 1024; // shared memory a kernel may use without asking for more

struct AlphaParams
{
    int c;    // channels of the feature map
    int h, w; // its size, multiples of `pool`
    int pool; // window of the average pooling
    int xHalf; // storage of the feature map: 1 = FP16, 0 = FP32
    float bias;
    float weight[kAlphaMaxC * 9]; // 3x3 kernel, [channel][ky][kx]
    int shortcut;                       // 1: add the shortcut of the image and of `g` to `x` first
    float shortWeight[kAlphaMaxC * 3];  // its convolution of the image, [channel][image channel]
    float shortBias[kAlphaMaxC];
    int encoderInput;                   // (needs `shortcut`) 1: also write the mask encoder's input; 2: the matte's blocks alone
    int pooledMatte;                    // 1: also the window averages of the (clamped) matte; 2: those in FP16
    float imageScale[3];                // its image channels: frame * imageScale + imageBias
    float imageBias[3];
    FrameBytes frame;                   // with `shortcut`: where the image lies in the [h, w] frame
};

//! The tensors of a call, the feature maps each in the layout its strides describe. `image` (the
//! image's bytes, see `FrameBytes`) and `g` [c, h / 2, w / 2] are only read with `shortcut`; `g`
//! is stored like `x`, and so is `encoderInput` [16, h / 2, w / 2] (or [4, h / 2, w / 2] with the
//! parameter 2), which is only written with the parameter of that name. `pooledMatte`
//! [h / pool, w / pool] likewise, FP32 or (with the parameter 2) FP16.
struct AlphaTensors
{
    void const* x;
    Strides xStrides;
    void const* image;
    void const* g;
    Strides gStrides;
    void* encoderInput;
    Strides encoderInputStrides;
    void* pooledMatte;
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* alphaUnsupported(AlphaParams const& p);

//! Queues the head on `stream`. `alpha` is [h, w] and `pooled` [c + 1, h / pool, w / pool], both
//! FP32: the clamped matte, and the window averages of the features followed by those of the
//! unclamped matte. The upsampling of `g` is bilinear with half-pixel centres (PyTorch's
//! `align_corners=False`). Returns 0 on success, else the CUDA error code.
int alphaEnqueue(AlphaParams const& p, AlphaTensors const& t, float* alpha, float* pooled, cudaStream_t stream);
} // namespace mae
