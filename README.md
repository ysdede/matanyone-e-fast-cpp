# matanyone-e-fast-cpp

Pure C++17 / CUDA / TensorRT 10.x inference runtime and plugin library for MatAnyone-E video matting.
Zero Python. Zero PyTorch. Static-shape CUDA Graph execution with a C ABI (`include/mae_runtime.h`).

## What is built

- `mae_trt_plugin` (`dll`/`so`): TensorRT 10.x CUDA plugins (sparse memory refinement, coarse affinity, channel gates, alpha head, `kUnpackRgba4`, single-pass 3x3 RGB-covariance Guided 4K upsampler `maeGuidedUpsample4K`).
- `mae_runtime` (`dll`/`so`): C ABI session runtime. Dynamically loads `nvinfer_10.dll` / `libnvinfer.so.10` at runtime (only TensorRT headers needed to compile). Supports planar RGB, GPU-resident `RGBA8`/`BGRA8`, `alpha_ready` CUDA event handoff prior to `mask_encode`/`memorize`, and bounded GPU EMA `obj_mem` decay for continuous streams.
- `mae_bench_cli`: standalone zero-copy GPU benchmark binary.

## Requirements

- CUDA Toolkit 12.8+ (`sm_89`, `sm_120` supported out of the box)
- CMake 3.20+, Ninja (optional), C++17 compiler (MSVC 2022 or GCC 11+)
- TensorRT 10.x headers (`-DTENSORRT_INCLUDE_DIR=...`) and `nvinfer_10` runtime library on `PATH` / `LD_LIBRARY_PATH`
- Pre-converted TensorRT engine directory (`work/<W>x<H>/` with `model.json` and `engines/*.engine`).
  On Blackwell (`sm_120`) with TensorRT 10.16, build `decode.engine` with `--tiling 0` to avoid L2-tiling (`l2tc`) empty-alpha collapse.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTENSORRT_INCLUDE_DIR=/path/to/tensorrt/include \
    -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
```

## Run benchmark

```bash
./build/mae_bench_cli /path/to/work/1920x1080
```

## C ABI

```c
MaeConfig cfg = maeDefaultConfig();
MaeSession* s = maeCreateSession("work/1920x1080", NULL, &cfg);

maeStart(s, d_rgba0, d_mask0, MAE_LAYOUT_RGBA8, 10, d_alpha, stream);
maeStep(s, d_rgba, MAE_LAYOUT_RGBA8, d_alpha, ev_alpha_ready, stream);

// 1080p/1440p matting -> native 4K alpha in VRAM via 3x3 RGB Guided Filter:
maeStepGuided(s, d_rgba_lo, MAE_LAYOUT_RGBA8, d_rgba_4k, 2160, 3840, 1e-3f,
              d_alpha_4k, ev_alpha_ready, stream);

maeDestroySession(s);
```

## Measured zero-copy VRAM performance (`TensorRT 10.16`, `MAD = 0.0000` vs Python ref)

| Resolution / Path | RTX 5060 Ti (`sm_120`, 8 GB) | RTX 5090 (`sm_120`, 32 GB) |
| :--- | :---: | :---: |
| 1080p (`alpha_ready` / synced) | 18.7 ms / 45.2 FPS | 4.91 ms (203.8 FPS) / 172.8 FPS |
| 1440p (`alpha_ready` / synced) | - | 9.02 ms (110.8 FPS) / 95.1 FPS |
| 1080p -> 4K GuidedRGB | 19.2 ms / 44.5 FPS | 5.02 ms (199.2 FPS) / 168.5 FPS |
| 1440p -> 4K GuidedRGB | - | 9.13 ms (109.5 FPS) / 93.8 FPS |
| Native 4K (`--tiling 0` decode) | 88.9 ms / 9.5 FPS | 20.58 ms (48.6 FPS) / 41.7 FPS |

## License

S-Lab License 1.0 (non-commercial; see `LICENSE` and `NOTICE`).
