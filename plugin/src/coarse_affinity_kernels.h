// The low-resolution matching pass of the memory readout: how well every cell of the coarsest
// query grid matches every memory location, as one layer on the GPU's tensor cores.
//
//     S[q, m] = shrinkage[m] / sqrt(CK) * -sum_c sel[q, c] (key[q, c] - mem[m, c])^2  - penalty * flag[m]
//     affinity[q, m] = softmax over m of S[q, m]
//
// with key and sel the query key and selection averaged over the cells of a coarse cell. The
// layer returns the affinity as two tensors,
//
//     affinity[q, m] = weights[q, m] * factors[q]
//
// `weights` in FP16 and `factors` in FP32. A row of the affinity sums to one over thousands of
// locations, so its entries are small numbers that FP16 keeps few digits of; `weights` holds the
// same row scaled to where FP16 is precise (its larger entries around 0.1), and what reads it
// multiplies its own result by the row's factor once: the readout (a matrix product of `weights`
// with the memory values, then a multiplication per row) and the pruning scores of
// MaeSparseRefine. Stored this way the rows are also written once: normalising them needs every
// entry of a row, which would mean a second pass over the 40 MB of the result.
//
// The similarity is a matrix product (expand the square: terms in mem^2 and mem, and one that
// only depends on the query), which tensor cores compute from FP16 operands. Three kernels:
//
//   1. the query's side of the product, from the key and selection maps;
//   2. a reference for every row: its largest similarity over a quarter of the memory locations
//      (every fourth, staggered from row to row), from products accumulated in FP16. It only
//      decides the scale a row is stored at, so it can be rough;
//   3. the weights, exp(S - reference) / 16 with S from products accumulated in FP32, and their
//      row sums.
//
// A last kernel turns the sums into the factors. Where a row's reference turned out too low for
// its weights to fit (the best location was not among the sampled ones, by a wide margin), the
// block that notices stores its part of the row scaled down by a power of two, and the last
// kernel brings the rest of that row to the same scale: an exact operation on FP16 numbers, on
// the few rows it concerns. The same step keeps a row's sum below `kCoarseMaxSum`, which is what
// keeps the readout's matrix product within FP16's range for memory values up to +-255.
//
// The flags are expected to mark whole memory frames, as the pipeline's memory bank does: every
// frame has sampled locations, so a row has a reference whenever any location holds data. (A row
// without one is stored relative to similarity 0, the largest there can be.)
//
// The products round their operands to FP16. For the memory keys that is what they are stored
// in, but mem^2 and the query's terms have more digits; with `exact` each of them is split into
// an FP16 number and the FP16 remainder, and the products of the remainders are added, which
// gives the similarity to FP32 accuracy for a third more work.
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
//! A row of `weights` sums to at most this.
constexpr float kCoarseMaxSum = 256.0f;

struct CoarseParams
{
    int h, w;    // grid of the query key and selection
    int s;       // cells of that grid per coarse cell along one axis; the coarse grid is ceil(h / s) x ceil(w / s)
    int frames;  // memory frames the bank can hold
    int ck;      // key channels
    int exact;   // 1: products of the operands' remainders too (FP32-accurate similarity)
    int qHalf;   // storage of key and selection: 1 = FP16, 0 = FP32
    int locations; // of the memory table: frames * coarse cells, then locations that never hold data; a multiple of 8
    float penalty; // what a flagged memory location's similarity is lowered by
    int selLogits; // 1: `selection` holds the selection before its sigmoid, which the layer applies
};

struct CoarseTensors
{
    void const* key;       // [ck, h, w]
    void const* selection; // [ck, h, w]
    void const* table;     // [ck + 2, locations] FP16: memory key, then shrinkage, then != 0 for a location without data
    void* weights;         // [coarse cells, locations] FP16
    float* factors;        // [coarse cells]
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* coarseUnsupported(CoarseParams const& p);

//! Bytes of scratch memory `coarseEnqueue` needs, on any device.
size_t coarseWorkspaceSize(CoarseParams const& p);

//! Queues the layer on `stream`. Returns 0 on success, else a CUDA error code.
int coarseEnqueue(CoarseParams const& p, CoarseTensors const& t, void* workspace, cudaStream_t stream);

//! For tests: how the layer is launched from now on, instead of what the device suggests; 0
//! returns a value to the device's. `sms` is the number of SMs the work is cut for, `tiles` and
//! `tilesFirst` how many groups of 16 memory locations a block of the third and of the second
//! kernel holds at a time (4, 5, 6 or 8; 4, 8 or 12), `step` which memory locations the reference is
//! taken over (1: all, 2: every second, 4: every fourth) and `stages` which kernels run (bit 0
//! the first, and so on; for timing). Only the scale of `weights` depends on any of it.
void coarseTuning(int sms, int tiles, int tilesFirst, int step, int stages);
} // namespace mae
