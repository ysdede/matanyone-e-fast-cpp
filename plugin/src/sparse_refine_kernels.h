// Fused coarse-to-fine step of MatAnyone-E's sparse memory propagation.
//
// Everything that is data dependent upstream (which queries to refine, which memory locations
// survive pruning) is resolved on the GPU: kernels are always launched with the same grid sizes
// and read their loop bounds from device memory. Nothing is copied back to the host, so the step
// costs no synchronisation and can be captured in a CUDA graph.
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
struct RefineParams
{
    int hp, wp;  // grid of the uncertainty map (the coarse query level)
    int hs, ws;  // fine grid this step produces
    int h0, w0;  // coarsest grid: rows of the low-resolution affinity, cells of memory pruning
    int r;       // fine cells per coarse cell along one axis
    int rq;      // coarse cells per coarsest cell along one axis
    int frames;  // memory frames the bank can hold
    int ck, cv;  // key and value channels
    int topk;    // memory locations blended per query
    int maxKeep; // upper bound of the runtime `mem_keep`
    float tau;   // coarse cells whose uncertainty exceeds this are refined
    // Storage types: 1 = FP16, 0 = FP32.
    int qHalf;     // query key / selection
    int memHalf;   // memory key table
    int valueHalf; // memory value table
    int coarseHalf; // coarse readout in
    int fineHalf;   // fine readout out
    int uncertHalf; // uncertainty map
    int feat0Half;  // coarsest memory table (of which only the flags are read)
    int subtract;  // 1: the step also takes `last` and returns the fine readout minus it
    int lastHalf;  // storage of `last`
    // Storage of the low-resolution affinity's weights (see `affinity0`). The affinity only ranks
    // memory locations for pruning, but rounding decides between two nearly equal ones: the
    // graph says which type it is, so that the same model always builds into an engine with the
    // same results.
    int affinityHalf;
    // 1: `coarse` is the low-resolution readout as the matrix product of the weights with the
    // memory values leaves it, and the step multiplies every cell's values by the factor of the
    // cell. Only for the step from the coarsest grid (rq == 1).
    int coarseScaled;
    // 1: `last` is in the channels-last layout of TensorRT's FP16 convolutions (HWC8: the
    // channels of a cell side by side, padded to a multiple of 8), which is how the engines hand
    // the previous frame's value over. FP16 only.
    int lastPacked;
    int selLogits;    // 1: `qSel` holds the selection before its sigmoid, which the layer applies
};

struct RefineTensors
{
    void const* uncert;    // [hp*wp]                    uncert: uncertainty of every coarse cell
    void const* coarse;    // [cv, hp, wp]               coarse: low-resolution readout
    void const* qKey;      // [ck, hs, ws]               q:     query key at the fine level
    void const* qSel;      // [ck, hs, ws]               q:     query selection at the fine level
    void const* affinity0; // [h0*w0, locations0]        affinity: weights of the low-resolution pass (MaeCoarseAffinity); a
                           //                            row times its factor is the affinity of a coarsest cell
    float const* factors0; // [h0*w0]                    float: the factors of those rows
    void const* invalid0;  // [locations0]               feat0: != 0 marks a coarse memory location without data
    void const* memKey;    // [frames*hs*ws + 1, ck + 1] mem:   memory key, then shrinkage
    void const* memValue;  // [frames*hs*ws + 1, cv]     value: memory values
    void const* memKeep;   // [1]                        int32: coarsest memory cells kept by pruning
    void const* last;      // [cv, hs, ws]               last:  with `subtract`, what the output is relative to; else nullptr
                           //                            (with `lastPacked`: [hs, ws, cv padded to 8])
    void* fine;            // [cv, hs, ws]               fine:  upsampled readout, refined cells replaced (minus `last`)
    float* count;          // [1]                        float: coarse cells whose uncertainty exceeds `tau`
    int locations0;        // memory locations in the coarsest tables: frames*h0*w0, then locations that never hold data
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* refineUnsupported(RefineParams const& p);

//! Bytes of scratch memory `refineEnqueue` needs.
size_t refineWorkspaceSize(RefineParams const& p);

//! Queues the step on `stream`. Returns 0 on success.
int refineEnqueue(RefineParams const& p, RefineTensors const& t, void* workspace, cudaStream_t stream);

//! For tests: how the screening kernel is launched from now on, instead of what the device
//! suggests. `matchWarps` is the number of warps of a block (1 to 12; 16 queries each, and a block
//! needs 8.5 KB of shared memory per warp) and `sms` the number of SMs the work is cut for; 0
//! returns either to the device's value. `terms` = 8 makes it use the tensor-core instruction of
//! GPUs before the RTX 30 series (0: the best the GPU has). The results do not depend on any of
//! this, except for which of several exactly equal similarities make the top-k.
void refineTuning(int matchWarps, int sms, int terms);
} // namespace mae
