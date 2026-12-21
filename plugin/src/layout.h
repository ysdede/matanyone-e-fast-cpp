// How the kernels address feature maps, so that they can read and write them in whichever
// layout TensorRT keeps them in.
#pragma once

#include <cstddef>

namespace mae
{
//! Element (channel, y, x) of a feature map lies at `(y * width + x) * pixel + channel * channel`
//! (in elements): {1, height * width} for the channel-first layout, {channels padded to a
//! multiple of 8, 1} for TensorRT's channel-last FP16 layout, {channels, 1} for its FP32 one.
struct Strides
{
    size_t pixel;
    size_t channel;
};

//! The frame as the kernels read it: the bytes of an RGB image, [3, imageH, imageW] with one byte
//! per value, whose first pixel is pixel (top, left) of the frame the networks work on. Whatever
//! of the frame the image does not cover is zero (the padding to a multiple of 16).
//!
//! TensorRT has no byte tensors inside a network, so the graphs declare the image as the int32
//! words its bytes form; the kernels read bytes from that memory.
struct FrameBytes
{
    int imageH, imageW;
    int top, left;
};

//! Whether the image lies inside a frame of the given size.
inline bool frameFits(FrameBytes const& f, int h, int w)
{
    return f.imageH >= 1 && f.imageW >= 1 && f.top >= 0 && f.left >= 0 && f.top + f.imageH <= h && f.left + f.imageW <= w;
}
} // namespace mae
