// ============================================================================
// cuda_utils.cuh - CUDA error checks, event timer and device info (V1+)
//
// Author  : Dang Le Duc Thinh (23120360)
// Update  : Tran Nguyen Tri Thanh (23120356), device buffers for Stage 2.
// Sources : interfaces from the CSC14120 project starter notebook;
//           CHECK/timer/device-query conventions from Ref/Demo/02-MatAdd.cu
//           and 05-MemoryDemo.cu; developed with Codex assistance.
// ============================================================================
#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <cuda_runtime.h>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

// ============================================================================
// CUDA Error Checking Macro
// ============================================================================

#define CHECK_CUDA_ERROR(call)                                                 \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "[CUDA Error] %s at %s:%d (Code: %d)\n",      \
                         cudaGetErrorString(err), __FILE__, __LINE__, err);    \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CHECK_LAST_CUDA_ERROR()                                               \
    do {                                                                       \
        cudaError_t err = cudaGetLastError();                                  \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "[CUDA Kernel Error] %s at %s:%d (Code: %d)\n",\
                         cudaGetErrorString(err), __FILE__, __LINE__, err);    \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// ============================================================================
// CUDA Event-Based Timer
// ============================================================================

/**
 * High-precision timer using CUDA events for profiling kernel execution times.
 */
struct GpuTimer {
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;

    GpuTimer() {
        CHECK_CUDA_ERROR(cudaEventCreate(&start_event));
        CHECK_CUDA_ERROR(cudaEventCreate(&stop_event));
    }

    ~GpuTimer() {
        if (start_event) cudaEventDestroy(start_event);
        if (stop_event) cudaEventDestroy(stop_event);
    }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start(cudaStream_t stream = 0) {
        CHECK_CUDA_ERROR(cudaEventRecord(start_event, stream));
    }

    void stop(cudaStream_t stream = 0) {
        CHECK_CUDA_ERROR(cudaEventRecord(stop_event, stream));
    }

    // Synchronizes and returns elapsed time in milliseconds
    float elapsed_ms() {
        CHECK_CUDA_ERROR(cudaEventSynchronize(stop_event));
        float ms = 0.0f;
        CHECK_CUDA_ERROR(cudaEventElapsedTime(&ms, start_event, stop_event));
        return ms;
    }
};

// ============================================================================
// GPU Device Query
// ============================================================================

inline void print_cuda_device_info() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        std::cout << "[Device Query] No CUDA-capable devices detected.\n";
        return;
    }

    int dev_id = 0;
    CHECK_CUDA_ERROR(cudaGetDevice(&dev_id));
    cudaDeviceProp prop;
    CHECK_CUDA_ERROR(cudaGetDeviceProperties(&prop, dev_id));

    std::cout << "============================================================\n";
    std::cout << "CUDA Device Information:\n";
    std::cout << "  Device Name:            " << prop.name << "\n";
    std::cout << "  Compute Capability:     " << prop.major << "." << prop.minor << "\n";
    std::cout << "  Total Global Memory:    " << (prop.totalGlobalMem / (1024 * 1024)) << " MB\n";
    std::cout << "  Multiprocessors (SMs):  " << prop.multiProcessorCount << "\n";
    std::cout << "  Warp Size:              " << prop.warpSize << "\n";
    std::cout << "  Max Threads Per Block:  " << prop.maxThreadsPerBlock << "\n";
    std::cout << "============================================================\n";
}

// Owns one device allocation. Allocate outside timed kernels; keep the owner
// alive until the consuming stream completes. No implicit copies/double frees.
template <typename T>
struct DeviceBuffer
{
    T* data = nullptr;
    size_t size = 0;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer()
    {
        if (data != nullptr) cudaFree(data);
    }

    void allocate(size_t count)
    {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::overflow_error("DeviceBuffer byte count overflow");
        if (count == size) return;
        if (data != nullptr) CHECK_CUDA_ERROR(cudaFree(data));
        data = nullptr;
        size = 0;
        if (count != 0)
            CHECK_CUDA_ERROR(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
        size = count;
    }
};

#endif // CUDA_UTILS_CUH
