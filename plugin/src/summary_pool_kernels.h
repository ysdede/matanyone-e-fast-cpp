// The object summaries of a frame, added to their running sums (upstream's ObjectSummarizer after
// its linear layers, and the streaming average of the object memory). With Q queries, the first
// half for the object and the second for the background:
//
//     w[q][p]      = sigmoid(logits[q][p]) * (q < Q / 2 ? mask[p] : 1 - mask[p])
//     total[q][c]  = sums[q][c] + sum over the pixels p of w[q][p] * feature[c][p]      (c < C)
//     total[q][C]  = sums[q][C] + sum over the pixels p of w[q][p]
//     values[q][c] = total[q][c] / (total[q][C] + 1e-4)
//
// Everything is summed in FP32, in a fixed order, from features and logits that the engine's
// convolutions leave in FP16, channels-last. With stock layers both maps are first converted to
// FP32 and rearranged, and the products are a matrix product on the copies.
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
struct SummaryPoolParams
{
    int h, w; // grid of the features
    int q;    // queries: a multiple of 8
    int c;    // channels of the features: a multiple of 8
};

struct SummaryPoolTensors
{
    void const* feature; // FP16 [h, w, c], channels-last
    void const* logits;  // FP16 [h, w, q], channels-last
    void const* mask;    // FP16 [h, w]
    float const* sums;   // [q, c + 1]: the running sums, and as last column those of the weights
    float* total;        // [q, c + 1]
    float* values;       // [q, c]
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* summaryPoolUnsupported(SummaryPoolParams const& p);

//! Bytes of scratch memory the kernels need.
size_t summaryPoolWorkspace(SummaryPoolParams const& p);

//! Queues the kernels on `stream`. Returns 0 on success, else the CUDA error code.
int summaryPoolEnqueue(SummaryPoolParams const& p, SummaryPoolTensors const& t, void* workspace, cudaStream_t stream);
} // namespace mae
