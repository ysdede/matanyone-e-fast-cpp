cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "89;120")
endif()

project(matanyone_e_fast_cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(TENSORRT_INCLUDE_DIR "" CACHE PATH "Directory containing NvInferRuntime.h")
if(NOT TENSORRT_INCLUDE_DIR)
    find_path(TENSORRT_INCLUDE_DIR NvInferRuntime.h
        HINTS
            "$ENV{TENSORRT_INCLUDE_DIR}"
            "$ENV{TENSORRT_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tensorrt/include"
            /usr/include/x86_64-linux-gnu
            /usr/include
    )
endif()
if(NOT EXISTS "${TENSORRT_INCLUDE_DIR}/NvInferRuntime.h")
    message(FATAL_ERROR
        "NvInferRuntime.h not found. Pass -DTENSORRT_INCLUDE_DIR=<dir> or set TENSORRT_DIR.")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# Native TensorRT 10.x CUDA plugin library (mae_trt_plugin.dll / libmae_trt_plugin.so)
add_subdirectory(plugin)
set_target_properties(mae_trt_plugin PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# Pure C++17 inference runtime with C ABI (dynamically loads nvinfer_10 / libnvinfer.so.10)
add_library(mae_runtime SHARED
    src/mae_runtime.cpp
    src/mae_runtime_kernels.cu
)
target_compile_definitions(mae_runtime PRIVATE MAE_RUNTIME_BUILD)
target_include_directories(mae_runtime
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${TENSORRT_INCLUDE_DIR}"
)
target_link_libraries(mae_runtime PRIVATE CUDA::cudart)
if(UNIX)
    target_link_libraries(mae_runtime PRIVATE dl)
endif()

option(MAE_BUILD_BENCH "Build standalone C++ benchmark CLI" ON)
if(MAE_BUILD_BENCH)
    add_executable(mae_bench_cli tests/bench_and_verify.cpp)
    target_link_libraries(mae_bench_cli PRIVATE mae_runtime CUDA::cudart)
endif()
