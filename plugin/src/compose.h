// Image maths around the networks as single kernels: a decoded Y'CbCr frame, or a frame of
// interleaved pixels as cameras and image files deliver them, to the RGB planes the engines
// read; and the frame with its alpha matte to the Y'CbCr images the video encoders take, or to
// pixels for a window, an image file or a virtual camera. And one kernel that computes nothing
// of use: it keeps the GPU's clocks up while a live source's next frame is awaited.
// These are not TensorRT layers; Python calls them through ctypes (matanyone_e_trt/plugin.py) on
// a CUDA stream of its choice.
#pragma once

#include <cstdint>

#ifndef MAE_EXPORT
#if defined(_WIN32)
#define MAE_EXPORT __declspec(dllexport)
#else
#define MAE_EXPORT __attribute__((visibility("default")))
#endif
#endif

extern "C"
{
struct MaeComposeArgs
{
    uint8_t const* image;  //!< RGB frame, [3][height][width]
    float const* alpha;    //!< matte, `height` rows of `alphaStride` values of which the first `width` are used
    int64_t alphaStride;
    int32_t height;        //!< both even
    int32_t width;
    uint8_t* pha;          //!< out: luma plane of the matte image, [height][width]
    uint8_t* phaChroma;    //!< out, may be null: its chroma (neutral everywhere), laid out like fgrChroma
    uint8_t* fgr;          //!< out: luma plane of the composite over the background, [height][width]
    uint8_t* fgrChroma;    //!< out: its chroma at half size, [2][height/2][width/2] or interleaved [height/2][width]
    int32_t interleaved;   //!< chroma layout: 0 = a U plane then a V plane (I420), 1 = one UV plane (NV12)
    float background[3];   //!< RGB, 0..255
    float matrix[9];       //!< RGB (0..255) -> Y'CbCr, row-major
    float offset[3];
    float phaScale;        //!< matte luma = alpha * phaScale + phaOffset (219 and 16 for limited range)
    float phaOffset;
};

//! Queues the kernel on `stream` (a cudaStream_t). Returns 0 on success, a CUDA error code otherwise.
MAE_EXPORT int maeCompose(MaeComposeArgs const* args, void* stream);

struct MaeYuvArgs
{
    uint8_t const* y;   //!< luma, `height` rows `yStride` bytes apart
    int64_t yStride;
    uint8_t const* u;   //!< chroma at half size: `height / 2` rows `uvStride` bytes apart, with
    uint8_t const* v;   //!< neighbouring samples `uvStep` bytes apart. NV12: v = u + 1 and a step of 2;
    int64_t uvStride;   //!< I420: two planes and a step of 1.
    int64_t uvStep;
    int32_t height;     //!< both even
    int32_t width;
    uint8_t* rgb;       //!< out: [3][height][width]
    int32_t yCoeff;     //!< the six whole numbers of the conversion below
    int32_t yOffset;
    int32_t vrCoeff;
    int32_t ugCoeff;
    int32_t vgCoeff;
    int32_t ubCoeff;
};

//! 8-bit 4:2:0 Y'CbCr to planar RGB in whole numbers, the way FFmpeg's converter (libswscale on
//! x86, without its accurate-rounding option) does it, so that the result is the same bit for bit:
//!     y  = ((Y' << 3) - yOffset) * yCoeff >> 16
//!     cb = (Cb << 3) - 1024,  cr = (Cr << 3) - 1024
//!     R  = y + (cr * vrCoeff >> 16)
//!     G  = y + (cb * ugCoeff >> 16) + (cr * vgCoeff >> 16)
//!     B  = y + (cb * ubCoeff >> 16)
//! each limited to 0..255. Every shift rounds down, also below zero, and every 2x2 block of pixels
//! takes the one chroma sample it shares. Returns 0 or a CUDA error code.
MAE_EXPORT int maeYuvToRgb(MaeYuvArgs const* args, void* stream);

struct MaeUnpackArgs
{
    uint8_t const* pixels; //!< `height` rows `stride` bytes apart, three bytes per pixel
    int64_t stride;
    int32_t height;
    int32_t width;
    int32_t bgr;           //!< order of a pixel's bytes: 0 = R, G, B; 1 = B, G, R
    uint8_t* rgb;          //!< out: [3][height][width]
    uint8_t const* host;   //!< null, or the same pixels in page-locked CPU memory: copied to `pixels` first
};

//! Interleaved pixels to planar RGB. With `host`, the frame's way from CPU memory into an
//! engine's input in one call: the copy to the GPU is queued on the stream, the kernel behind
//! it. Returns 0 or a CUDA error code.
MAE_EXPORT int maeUnpack(MaeUnpackArgs const* args, void* stream);

struct MaeShowArgs
{
    uint8_t const* image; //!< RGB frame, [3][height][width]
    float const* alpha;   //!< matte, laid out as in MaeComposeArgs; null for none (the frame as it is)
    int64_t alphaStride;
    int32_t height;
    int32_t width;
    uint8_t* out;         //!< out: [outHeight][outWidth][channels]
    int32_t outHeight;    //!< each output pixel is the average of the part of the frame it covers,
    int32_t outWidth;     //!< so a smaller size gives a properly filtered reduction
    int32_t channels;     //!< 3: colours; 4: colours and the matte (0..255); 1: the matte alone
    int32_t bgr;          //!< order of the colour bytes: 0 = R, G, B; 1 = B, G, R
    int32_t composite;    //!< 1: the subject over `background`; 0: the frame's own colours
    float background[3];  //!< RGB, 0..255
};

//! The frame, its matte, or the two combined as pixels of any size up to the frame's. Returns 0
//! or a CUDA error code.
MAE_EXPORT int maeShow(MaeShowArgs const* args, void* stream);

struct MaeKeepBusyArgs
{
    uint32_t const* turn; //!< one number in GPU memory: the kernel ends as soon as it has moved past `mine`
    uint32_t mine;
    int64_t rounds;       //!< otherwise it ends after this many rounds of a few hundred operations each
    uint32_t* sink;       //!< out: one number in GPU memory, which nothing reads
};

//! One thread of the GPU doing arithmetic. A GPU with nothing queued lowers its clocks within
//! milliseconds and needs far longer than a frame's matting to raise them again; with this
//! running while a live source's next frame is awaited (on a stream of its own), the frame is
//! matted at full speed. It is one thread on purpose: a kernel that occupies more than a few of
//! the GPU's processors holds up larger kernels on other streams until it ends, this one does
//! not. Returns 0 or a CUDA error code.
MAE_EXPORT int maeKeepBusy(MaeKeepBusyArgs const* args, void* stream);

//! Writes `value` to `*turn` (on another stream than the kernels above run on): those with a
//! lower `mine` end within microseconds. Returns 0 or a CUDA error code.
MAE_EXPORT int maeKeepBusyTurn(uint32_t* turn, uint32_t value, void* stream);

//! Version of this interface, so that Python can tell an older library apart.
MAE_EXPORT int maeComposeVersion();
}
