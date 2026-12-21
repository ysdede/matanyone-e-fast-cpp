// What a frame adds to the memory bank, in the layouts the bank keeps it in: for every matching
// level the frame's key with its shrinkage, and its value features, averaged over the level's
// cells (windows that reach beyond the grid average the cells that exist).
//
// With stock layers this is a chain of copies: the value features (which arrive channels-last in
// FP16) are converted to FP32 and transposed, pooled, flattened, transposed again into the
// bank's rows and converted back, and the key likewise. Here every table is written once, from
// the inputs as they lie; a level whose cells are the grid's own is a copy.
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
constexpr int kMemoryRowsLevels = 3;

struct MemoryRowsParams
{
    int h, w;        // grid of the frame's key and value features
    int ck, cv;      // channels of the key and of the value features (cv: a multiple of 8)
    int valuePacked; // 1: the value features arrive channels-last (TensorRT's HWC8), 0: [cv, h, w]
    // Per level, coarsest first: cells of the grid per cell of the level along an axis (0: no such
    // level), whether its tables are [channels, cells] (1) or [cells, channels] (0), and whether
    // its key table ends with a channel of zeros (the bank's "holds no data" flag).
    int s0, s1, s2;
    int major0, major1, major2;
    int flag0, flag1, flag2;
};

struct MemoryRowsLevel
{
    int s, major, flag;
};

inline MemoryRowsLevel memoryRowsLevel(MemoryRowsParams const& p, int i)
{
    return i == 0 ? MemoryRowsLevel{p.s0, p.major0, p.flag0}
        : i == 1 ? MemoryRowsLevel{p.s1, p.major1, p.flag1} : MemoryRowsLevel{p.s2, p.major2, p.flag2};
}

//! Levels in use: the leading ones with s > 0.
inline int memoryRowsLevels(MemoryRowsParams const& p)
{
    int n = 0;
    while (n < kMemoryRowsLevels && memoryRowsLevel(p, n).s > 0) ++n;
    return n;
}

struct MemoryRowsTensors
{
    void const* value; // FP16 [cv, h, w], or [h, w, cv] with `valuePacked`
    void const* key;   // FP16 [ck, h, w]
    void const* root;  // FP16 [h, w]: the shrinkage is its square plus one
    // FP16, per level: key, shrinkage (and flag) of every cell, and its value features.
    void* keyTable[kMemoryRowsLevels];   // [cells, ck + 1 + flag], or [ck + 1 + flag, cells] with `major`
    void* valueTable[kMemoryRowsLevels]; // [cells, cv], or [cv, cells] with `major`
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* memoryRowsUnsupported(MemoryRowsParams const& p);

//! Queues the kernels on `stream`. Returns 0 on success, else the CUDA error code.
int memoryRowsEnqueue(MemoryRowsParams const& p, MemoryRowsTensors const& t, cudaStream_t stream);
} // namespace mae
