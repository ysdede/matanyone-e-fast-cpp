// The uncertainty head of the memory readout (upstream's UncertPred and its sigmoid) on tensor
// cores, for one level of the matching grid:
//
//     x1 = relu(W1 (value [* factor] [- last]) + pooled(cur + prev) + mask * wm + shift)    64 channels
//     x2 = relu(conv3x3(x1) + b2)                                                           32 channels
//     u  = sigmoid(conv3x3(x2) + b3)                                                        1 channel
//
// `value` is the level's readout (or, at the full grid, the readout minus the previous frame's
// value: then there is no `last`), `cur` and `prev` are the two terms of the first layer that
// depend on one frame each, given on the full grid and averaged here over the cells of the level,
// and `mask` is the previous matte on the level's grid.
//
// The maps are small (2040 to 32400 cells), so a stock engine spends its time on launching a
// dozen layers and on handing maps from one to the next rather than on arithmetic: 0.122 ms for
// the head on the 68x120 grid and 0.080 ms on the 34x60 one (RTX 3080, replayed as a CUDA graph).
// Here it is three kernels, 0.034 and 0.024 ms:
//
//   1. the first layer: W1 against the FP16 values, 16 cells per matrix product; its result is
//      kept in FP16 with a border of zeros, so that no cell of the next kernel is a special case;
//   2. the first 3x3 convolution, nine matrix products per 16 cells of a row, and with its
//      result still in registers the nine products of each cell with the second convolution's
//      taps: nine planes, so the 32 channels never go to memory;
//   3. per cell the sum of the nine neighbours' products, and the sigmoid.
//
// Accuracy. Tensor cores multiply FP16 numbers and add up in FP32. The two weight tables are
// rounded to FP16 (which no engine with the FP16 flag avoids) and so is the first layer's output;
// everything after the first convolution is carried as an FP16 number plus what rounding left of
// it, as are the constants. The result differs from FP32 arithmetic by at most 8e-4 (3e-3 before
// the sigmoid) on random weights of the head's size, the FP16 rounding of the weights included.
// Values beyond FP16's range are clamped to it.
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
struct UncertaintyParams
{
    int h, w;     // grid of this level
    int fh, fw;   // grid of `cur` and `prev`: h = ceil(fh / s), w = ceil(fw / s)
    int s;        // cells of that grid per cell of this level, along each side
    int cv;       // channels of the value: a multiple of 32
    int u;        // channels of the first layer: 64
    int m;        // channels of the second: 32
    int scaled;   // 1: `value` is the readout before its cells' factors, `factors` given
    int subtract; // 1: `last` given
    int outHalf;  // storage of the result: 1 = FP16, 0 = FP32
};

struct UncertaintyTensors
{
    void const* value;    // [cv, h, w] FP16
    float const* factors; // [h * w] FP32, with `scaled`
    void const* last;     // [cv, h, w] FP16, with `subtract`
    void const* cur;      // [u, fh, fw] FP16
    void const* prev;     // [u, fh, fw] FP16
    void const* mask;     // [h, w] FP16
    // The head's numbers in FP16 (`uncertaintyWeightCount` of them): W1 [u, cv]; the first
    // convolution [9 taps, m, u] (tap = 3 * row + column, batch norm folded in); then the
    // constants, rounded: shift [u], wm [u], b2 [m], the second convolution [9 taps, m] and b3,
    // followed by zeros up to 464 values; then what rounding left of each constant, the same way.
    void const* weights;
    void* out;            // [h, w]
};

//! Number of FP16 values in `weights`.
size_t uncertaintyWeightCount(UncertaintyParams const& p);

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* uncertaintyUnsupported(UncertaintyParams const& p);

//! Bytes of scratch memory `uncertaintyEnqueue` needs.
size_t uncertaintyWorkspaceSize(UncertaintyParams const& p);

//! Queues the kernels on `stream`. Returns 0 on success, else the CUDA error code.
int uncertaintyEnqueue(UncertaintyParams const& p, UncertaintyTensors const& t, void* workspace, cudaStream_t stream);

//! For tests: bit 1 the first kernel, 2 the second, 4 the third, 0 = all; plus 256 times the
//! number of 16 cells that the first kernel takes at once (4, 2 or 1), 0 = as it chooses.
void uncertaintyTuning(int stages);
} // namespace mae
