// Pure C/C++17 TensorRT + CUDA inference runtime for MatAnyone-E-Fast.
// Zero Python / zero PyTorch dependency — designed for real-time VFX, broadcast, and post-production hosts.
#pragma once

#include <stdint.h>

#if defined(_WIN32)
#if defined(MAE_RUNTIME_BUILD)
#define MAE_API __declspec(dllexport)
#else
#define MAE_API __declspec(dllimport)
#endif
#else
#define MAE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MaeSession MaeSession;

typedef enum MaeImageLayout {
    MAE_LAYOUT_PLANAR_RGB = 0, // [3, height, width] uint8 planar RGB
    MAE_LAYOUT_RGBA8      = 1, // [height, width, 4] uint8 packed RGBA (zero-copy GPU buffer/texture)
    MAE_LAYOUT_BGRA8      = 2  // [height, width, 4] uint8 packed BGRA (zero-copy GPU buffer/texture)
} MaeImageLayout;

typedef enum MaeYuvColorSpace {
    MAE_YUV_BT709_LIMITED = 0, // HD/4K broadcast limited range (16..235)
    MAE_YUV_BT709_FULL    = 1, // HD/4K full range (0..255)
    MAE_YUV_BT601_LIMITED = 2, // SD/untagged limited range (16..235)
    MAE_YUV_BT601_FULL    = 3  // camera/JPEG full range (0..255)
} MaeYuvColorSpace;

typedef struct MaeConfig {
    int device_id;         // CUDA device index (default 0)
    int enable_cuda_graph; // 1 = capture & replay CUDA graphs (default 1), 0 = eager enqueueV3
    int obj_mem_window;    // EMA window in memorize updates (default 200 = ~1000 frames; 0 = unbounded)
    int enable_lookahead;  // 1 = allocate twin encoder context & lookahead stream for maePrepare* (default 0)
} MaeConfig;

//! Returns a default-initialized MaeConfig.
MAE_API MaeConfig maeDefaultConfig(void);

//! Creates a matting session from a converted model directory (`work/<W>x<H>`).
//! `plugin_lib_path` may be NULL to auto-locate `mae_trt_plugin.dll` / `libmae_trt_plugin.so`.
//! Returns NULL on failure (call `maeLastError()` for details).
MAE_API MaeSession* maeCreateSession(const char* model_dir, const char* plugin_lib_path, const MaeConfig* cfg);

//! Destroys a session and releases all GPU memory, CUDA graphs, and TensorRT engines.
MAE_API void maeDestroySession(MaeSession* session);

//! Queries the static frame geometry of a loaded session. Returns 0 on success.
MAE_API int maeGetDimensions(
    const MaeSession* session,
    int* width,
    int* height,
    int* padded_w,
    int* padded_h,
    int* crop_top,
    int* crop_left);

//! Initializes a sequence on frame 0 with an initial [height, width] FP32 mask in [0, 1] (device pointer).
//! Runs `n_warmup` refinement passes (default 10) matching upstream MatAnyone-E.
//! `out_alpha_hw_dev` may be NULL; otherwise receives [height, width] FP32 alpha on `cuda_stream`.
MAE_API int maeStart(
    MaeSession* session,
    const void* image_dev,
    const float* mask_hw_dev,
    MaeImageLayout layout,
    int n_warmup,
    float* out_alpha_hw_dev,
    void* cuda_stream);

//! Processes one video frame on `cuda_stream` (all pointers are CUDA device pointers).
//! - `image_dev`: device pointer in `layout`, or NULL to consume the frame queued by `maePrepare*()`.
//! - `out_alpha_hw_dev`: device pointer for tight [height, width] FP32 alpha output (may be NULL).
//! - `alpha_ready_event`: optional `cudaEvent_t` recorded immediately after `decode` + crop, BEFORE
//!   `mask_encode` / `memorize` finish, enabling minimum-latency downstream compositing.
MAE_API int maeStep(
    MaeSession* session,
    const void* image_dev,
    MaeImageLayout layout,
    float* out_alpha_hw_dev,
    void* alpha_ready_event,
    void* cuda_stream);

//! Processes a lower-resolution frame (e.g. 1080p/1440p) and refines the alpha directly to high-res
//! (e.g. 4K 3840x2160) via the fused single-pass 3x3 RGB-covariance Guided Filter (`maeGuidedUpsample4K`).
//! `image_lo_dev` may be NULL to consume a frame queued by `maePrepare*()`.
//! `rgba_hi_dev` must be packed [out_h, out_w, 4] uint8 RGBA8 in device memory.
MAE_API int maeStepGuided(
    MaeSession* session,
    const void* image_lo_dev,
    MaeImageLayout layout_lo,
    const void* rgba_hi_dev,
    int out_h,
    int out_w,
    float eps,
    float* out_alpha_hi_dev,
    void* alpha_ready_event,
    void* cuda_stream);

//! Queues next-frame encoding asynchronously on the session's lookahead stream (requires
//! `cfg.enable_lookahead = 1`), overlapping `encode(t+1)` with `mask_encode(t)`/`memorize(t)`.
//! `producer_stream` may be NULL if `image_dev` is already ready in VRAM, or the CUDA stream that
//! wrote `image_dev` (never pass the active matting stream or overlap is serialized).
//! Follow with `maeStep(session, NULL, ...)` or `maeStepGuided(session, NULL, ...)`.
MAE_API int maePrepare(
    MaeSession* session,
    const void* image_dev,
    MaeImageLayout layout,
    void* producer_stream);

//! Initializes a sequence on frame 0 directly from GPU-resident 8-bit 4:2:0 NV12 planes.
MAE_API int maeStartNv12(
    MaeSession* session,
    const uint8_t* y_dev,
    int64_t y_stride,
    const uint8_t* uv_dev,
    int64_t uv_stride,
    MaeYuvColorSpace color_space,
    const float* mask_hw_dev,
    int n_warmup,
    float* out_alpha_hw_dev,
    void* cuda_stream);

//! Processes one video frame directly from GPU-resident 8-bit 4:2:0 NV12 planes (zero RGBA intermediate).
MAE_API int maeStepNv12(
    MaeSession* session,
    const uint8_t* y_dev,
    int64_t y_stride,
    const uint8_t* uv_dev,
    int64_t uv_stride,
    MaeYuvColorSpace color_space,
    float* out_alpha_hw_dev,
    void* alpha_ready_event,
    void* cuda_stream);

//! Processes a lower-resolution NV12 frame and refines alpha directly to high-res via Guided Filter.
MAE_API int maeStepNv12Guided(
    MaeSession* session,
    const uint8_t* y_lo_dev,
    int64_t y_stride,
    const uint8_t* uv_lo_dev,
    int64_t uv_stride,
    MaeYuvColorSpace color_space,
    const void* rgba_hi_dev,
    int out_h,
    int out_w,
    float eps,
    float* out_alpha_hi_dev,
    void* alpha_ready_event,
    void* cuda_stream);

//! Queues next-frame encoding on the lookahead stream directly from GPU-resident NV12 planes.
MAE_API int maePrepareNv12(
    MaeSession* session,
    const uint8_t* y_dev,
    int64_t y_stride,
    const uint8_t* uv_dev,
    int64_t uv_stride,
    MaeYuvColorSpace color_space,
    void* producer_stream);

//! Returns the last human-readable error message (thread-local).
MAE_API const char* maeLastError(void);

#ifdef __cplusplus
} // extern "C"
#endif
