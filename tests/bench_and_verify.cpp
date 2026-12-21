// Standalone C++17 zero-copy benchmark CLI (zero Python, zero PyTorch).
// Usage: mae_bench_cli <model_dir> [plugin_lib|auto] [frames=300] [mode=1(RGBA8)|0(Planar)|2(NV12)]
#include "mae_runtime.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

static double percentile(std::vector<float> v, double p)
{
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>((p / 100.0) * (v.size() - 1));
    return v[idx];
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("Usage: %s <model_dir> [plugin_lib|auto] [frames=300] [mode=1(RGBA8)|0(Planar)|2(NV12)]\n", argv[0]);
        return 1;
    }
    const char* modelDir = argv[1];
    const char* pluginLib = (argc >= 3 && std::string(argv[2]) != "auto") ? argv[2] : nullptr;
    int totalFrames = (argc >= 4) ? std::atoi(argv[3]) : 300;
    int mode = (argc >= 5) ? std::atoi(argv[4]) : 1;

    MaeConfig cfg = maeDefaultConfig();
    MaeSession* s = maeCreateSession(modelDir, pluginLib, &cfg);
    if (!s)
    {
        std::fprintf(stderr, "maeCreateSession failed: %s\n", maeLastError());
        return 1;
    }

    int w = 0, h = 0, pw = 0, ph = 0, top = 0, left = 0;
    maeGetDimensions(s, &w, &h, &pw, &ph, &top, &left);
    const char* modeName = (mode == 0) ? "Planar RGB" : (mode == 1) ? "RGBA8" : "NV12(BT709)";
    std::printf("Loaded C++ MatAnyone-E session: %dx%d (padded %dx%d, mode=%s)\n", w, h, pw, ph, modeName);

    MaeImageLayout layout = (mode == 0) ? MAE_LAYOUT_PLANAR_RGB : MAE_LAYOUT_RGBA8;
    size_t imgBytes = static_cast<size_t>(w) * h * (layout == MAE_LAYOUT_RGBA8 ? 4 : 3);
    size_t yBytes = static_cast<size_t>(w) * h;
    size_t uvBytes = static_cast<size_t>(w) * (h / 2);
    size_t maskBytes = static_cast<size_t>(w) * h * sizeof(float);

    void* dImg[2] = {nullptr, nullptr};
    uint8_t* dY[2] = {nullptr, nullptr};
    uint8_t* dUV[2] = {nullptr, nullptr};
    float* dMask = nullptr;
    float* dAlpha[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i)
    {
        cudaMalloc(&dImg[i], imgBytes);
        std::vector<uint8_t> hImg(imgBytes);
        for (size_t k = 0; k < imgBytes; ++k)
            hImg[k] = static_cast<uint8_t>((k * 37 + i * 53 + (k / 1920) * 13) & 0xFF);
        cudaMemcpy(dImg[i], hImg.data(), imgBytes, cudaMemcpyHostToDevice);
        cudaMalloc(&dY[i], yBytes);
        cudaMemset(dY[i], 120 + i * 12, yBytes);
        cudaMalloc(&dUV[i], uvBytes);
        cudaMemset(dUV[i], 128, uvBytes);
        cudaMalloc(&dAlpha[i], maskBytes);
    }
    cudaMalloc(&dMask, maskBytes);
    std::vector<float> hMask(static_cast<size_t>(w) * h, 0.0f);
    for (int y = h / 4; y < 3 * h / 4; ++y)
        for (int x = w / 4; x < 3 * w / 4; ++x)
            hMask[static_cast<size_t>(y) * w + x] = 1.0f;
    cudaMemcpy(dMask, hMask.data(), maskBytes, cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEvent_t evStart = nullptr, evReady = nullptr;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evReady);

    auto runStart = [&]() -> int {
        if (mode == 2)
            return maeStartNv12(s, dY[0], w, dUV[0], w, MAE_YUV_BT709_LIMITED, dMask, 10, dAlpha[0], stream);
        return maeStart(s, dImg[0], dMask, layout, 10, dAlpha[0], stream);
    };
    auto runStep = [&](int slot, cudaEvent_t ev) -> int {
        if (mode == 2)
            return maeStepNv12(s, dY[slot], w, dUV[slot], w, MAE_YUV_BT709_LIMITED, dAlpha[slot], ev, stream);
        return maeStep(s, dImg[slot], layout, dAlpha[slot], ev, stream);
    };

    if (runStart() != 0)
    {
        std::fprintf(stderr, "maeStart failed: %s\n", maeLastError());
        return 1;
    }
    for (int i = 1; i <= 15; ++i)
    {
        if (runStep(i % 2, nullptr) != 0)
        {
            std::fprintf(stderr, "warmup step failed: %s\n", maeLastError());
            return 1;
        }
    }
    cudaStreamSynchronize(stream);

    // Synced per-frame alpha_ready measurement
    runStart();
    cudaStreamSynchronize(stream);
    std::vector<float> lats;
    lats.reserve(totalFrames);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 1; i <= totalFrames; ++i)
    {
        cudaEventRecord(evStart, stream);
        if (runStep(i % 2, evReady) != 0)
        {
            std::fprintf(stderr, "step failed at frame %d: %s\n", i, maeLastError());
            return 1;
        }
        cudaEventSynchronize(evReady);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, evStart, evReady);
        if (i >= 5) lats.push_back(ms);
    }
    cudaStreamSynchronize(stream);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Queued zero-copy FPS
    runStart();
    cudaStreamSynchronize(stream);
    auto tq0 = std::chrono::steady_clock::now();
    for (int i = 1; i <= totalFrames; ++i)
        runStep(i % 2, nullptr);
    cudaStreamSynchronize(stream);
    double qSecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tq0).count();

    size_t freeMem = 0, totalMem = 0;
    cudaMemGetInfo(&freeMem, &totalMem);

    double p50 = percentile(lats, 50.0);
    double p95 = percentile(lats, 95.0);
    double p99 = percentile(lats, 99.0);
    std::printf("[Pure C++17 %s] %d frames | queued=%.2f FPS | synced=%.2f FPS | alpha_ready p50=%.2f ms (%.1f FPS) p95=%.2f p99=%.2f | VRAM used=%.0f MB\n",
        modeName, totalFrames, totalFrames / qSecs, totalFrames / secs, p50, 1000.0 / p50, p95, p99,
        static_cast<double>(totalMem - freeMem) / (1024.0 * 1024.0));

    cudaEventDestroy(evReady);
    cudaEventDestroy(evStart);
    cudaStreamDestroy(stream);
    for (int i = 0; i < 2; ++i)
    {
        cudaFree(dImg[i]);
        cudaFree(dY[i]);
        cudaFree(dUV[i]);
        cudaFree(dAlpha[i]);
    }
    cudaFree(dMask);
    maeDestroySession(s);
    return 0;
}
