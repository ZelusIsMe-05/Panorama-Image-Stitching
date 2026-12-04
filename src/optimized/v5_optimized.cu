// ============================================================================
// v5_optimized.cu - V5 CUDA pipeline: the fastest measured option per stage
//
// V5 adds no new kernel. For each stage it runs the version that was fastest
// on a T4 (medium Outdoor pair 3; CUDA events and Nsight Systems, V1-V4):
//   Stage 1  V4: page-locked inputs + two streams (1.97 ms; V2 3.66 ms).
//   Stage 2  V4: fused Harris kernel + V3's Top-K and packing (2.02 ms;
//            V3 3.68 ms).
//   Stage 3  V4: one warp per keypoint (0.27 ms; V1 1.03 ms, V2/V3 with the
//            pattern in constant memory 2.75-2.85 ms).
//   Stage 4  V2: train descriptors tiled in shared memory (1.03-1.10 ms).
//            V4's warp per query took 2.63 ms: each warp reads the whole
//            train set for a single query, where V1 shares every read among
//            the 32 queries of a warp and V2 among the whole block.
//   Stage 5  V1 kernels (the same in every version).
//   Stage 6  V4: crop rectangle on the GPU (7.26 ms; V1 21.4 ms).
//
// Data stay on the device from the image upload to the matches. The host only
// reads what V0's host code needs (the matches for the RANSAC normalization
// and refinement, the crop rectangle) and the final panorama. Each stage is
// timed with CUDA events on the default stream; NVTX ranges S1..S6 mark the
// stages for Nsight Systems.
// ============================================================================
#include "versions.h"

#include "stage1_preprocess.cuh"
#include "stage2_keypoints.cuh"
#include "stage3_orb.cuh"
#include "stage4_matching.cuh"
#include "stage5_homography.cuh"
#include "stage6_warp_blend.cuh"

#include <nvtx3/nvToolsExt.h>

#include <iostream>

namespace
{
// Page-locks an existing host buffer while the object lives, so cudaMemcpyAsync
// from it is a direct DMA transfer that can overlap kernels (pageable memory
// goes through a staging copy first). If the driver refuses, the copies still
// work from pageable memory.
class PinnedHostRange
{
public:
    PinnedHostRange(const void* p, size_t bytes)
    {
        void* q = const_cast<void*>(p);
        if (q != nullptr && bytes > 0 && cudaHostRegister(q, bytes, cudaHostRegisterDefault) == cudaSuccess)
            ptr_ = q;
        else
            cudaGetLastError();   // clear the error of a refused registration
    }
    ~PinnedHostRange()
    {
        if (ptr_ != nullptr) cudaHostUnregister(ptr_);
    }
    PinnedHostRange(const PinnedHostRange&) = delete;
    PinnedHostRange& operator=(const PinnedHostRange&) = delete;

private:
    void* ptr_ = nullptr;
};

struct OwnedStream
{
    cudaStream_t stream = nullptr;
    OwnedStream() { CHECK_CUDA_ERROR(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~OwnedStream()
    {
        if (stream != nullptr) cudaStreamDestroy(stream);
    }
    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;
};

struct OwnedEvent
{
    cudaEvent_t event = nullptr;
    OwnedEvent() { CHECK_CUDA_ERROR(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    ~OwnedEvent()
    {
        if (event != nullptr) cudaEventDestroy(event);
    }
    OwnedEvent(const OwnedEvent&) = delete;
    OwnedEvent& operator=(const OwnedEvent&) = delete;
};
} // namespace

bool run_v5(const Image& imgA, const Image& imgB, Image& output,
            StageTimings& timings, const StitchConfig& config)
{
    timings = StageTimings();
    output = Image();
    if (!imgA.is_valid() || !imgB.is_valid()) {
        std::cerr << "[V5 Error] Invalid input image(s).\n";
        return false;
    }

    const bool verbose = config.verbose;
    if (verbose) {
        std::cout << "[V5 Optimized CUDA] Starting panorama stitching pipeline...\n"
                  << "  Input A: " << imgA.width << "x" << imgA.height << " (" << imgA.channels << " channels)\n"
                  << "  Input B: " << imgB.width << "x" << imgB.height << " (" << imgB.channels << " channels)\n";
    }

    // Setup (not timed): device buffers, constant tables, page-locked inputs,
    // the two Stage 1 streams and their fork/join events.
    const cudaStream_t stream = 0;
    Stage1CudaWorkspace s1a, s1b;
    Stage2CudaWorkspace s2a, s2b;
    Stage3CudaWorkspace s3a, s3b;
    Stage4CudaWorkspace s4;
    Stage5CudaWorkspace s5;
    Stage6CudaWorkspace s6;
    initialize_stage1_cuda(imgA.width, imgA.height, imgA.channels, config, s1a, stream);
    initialize_stage1_cuda(imgB.width, imgB.height, imgB.channels, config, s1b, stream);
    initialize_stage2_cuda(imgA.width, imgA.height, config, s2a, stream);
    initialize_stage2_cuda(imgB.width, imgB.height, config, s2b, stream);
    const int capacityA = static_cast<int>(s2a.keypoints.size);
    const int capacityB = static_cast<int>(s2b.keypoints.size);
    initialize_stage3_cuda(imgA.width, imgA.height, capacityA, config, s3a, stream);
    initialize_stage3_cuda(imgB.width, imgB.height, capacityB, config, s3b, stream);
    initialize_stage4_cuda(capacityA, capacityB, s4);
    initialize_stage5_cuda(capacityA, config, s5);
    initialize_stage6_cuda(imgA, imgB, s6);
    const PinnedHostRange pinnedA(imgA.data.data(), imgA.data.size());
    const PinnedHostRange pinnedB(imgB.data.data(), imgB.data.size());
    const OwnedStream streamA, streamB;
    const OwnedEvent fork, doneA, doneB;
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    GpuTimer timer;

    // Stage 1 (as V4): A and B in their own streams, so the upload of B
    // overlaps the filtering of A; the default stream waits for both before
    // Stage 2.
    nvtxRangePushA("S1");
    timer.start(stream);
    CHECK_CUDA_ERROR(cudaEventRecord(fork.event, stream));
    CHECK_CUDA_ERROR(cudaStreamWaitEvent(streamA.stream, fork.event, 0));
    CHECK_CUDA_ERROR(cudaStreamWaitEvent(streamB.stream, fork.event, 0));
    upload_stage1_input(imgA, s1a, streamA.stream);
    preprocess_v2(s1a.image.data, config, s1a, streamA.stream);
    upload_stage1_input(imgB, s1b, streamB.stream);
    preprocess_v2(s1b.image.data, config, s1b, streamB.stream);
    CHECK_CUDA_ERROR(cudaEventRecord(doneA.event, streamA.stream));
    CHECK_CUDA_ERROR(cudaEventRecord(doneB.event, streamB.stream));
    CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, doneA.event, 0));
    CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, doneB.event, 0));
    timer.stop(stream);
    timings.preprocess_ms = timer.elapsed_ms();
    nvtxRangePop();

    // Stage 2 (as V4): fused Harris map + maximum, then block-per-cell Top-K and packing.
    nvtxRangePushA("S2");
    timer.start(stream);
    detect_keypoints_v4(s1a.gray.data, config, s2a, stream);
    detect_keypoints_v4(s1b.gray.data, config, s2b, stream);
    timer.stop(stream);
    timings.detect_ms = timer.elapsed_ms();
    nvtxRangePop();

    // Stage 3 (as V4): ORB descriptors, one warp per keypoint.
    nvtxRangePushA("S3");
    timer.start(stream);
    compute_descriptors_v4(s1a.gray.data, s2a.keypoints.data, s2a.count.data, config, s3a, stream);
    compute_descriptors_v4(s1b.gray.data, s2b.keypoints.data, s2b.count.data, config, s3b, stream);
    timer.stop(stream);
    timings.describe_ms = timer.elapsed_ms();
    nvtxRangePop();

    // Stage 4 (as V2): brute-force Hamming matching with shared-memory train tiles.
    nvtxRangePushA("S4");
    timer.start(stream);
    match_descriptors_cuda_v2(s3a.descriptors.data, s2a.keypoints.data, s2a.count.data,
                              s3b.descriptors.data, s2b.keypoints.data, s2b.count.data, config, s4, stream);
    timer.stop(stream);
    timings.match_ms = timer.elapsed_ms();
    nvtxRangePop();

    // Stage 5 (as V1-V4): parallel RANSAC.
    nvtxRangePushA("S5");
    timer.start(stream);
    Homography H;
    int num_matches = 0;
    const RansacResult ransac = estimate_homography_cuda_v1(s4.points.data, s4.count.data, config, s5, H,
                                                            num_matches, stream);
    timer.stop(stream);
    timings.homography_ms = timer.elapsed_ms();
    nvtxRangePop();
    if (verbose) {
        int countA = 0, countB = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&countA, s2a.count.data, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR(cudaMemcpy(&countB, s2b.count.data, sizeof(int), cudaMemcpyDeviceToHost));
        std::cout << "  Stage 2 (Harris)   : " << countA << " keypoints in A, " << countB << " in B\n";
        std::cout << "  Stage 4 (matching) : " << num_matches << " matches after ratio test"
                  << (config.match_cross_check ? " + cross-check" : "") << "\n";
        std::cout << "  Stage 5 (RANSAC)   : " << ransac.num_inliers << " inliers / " << num_matches
                  << " matches, " << ransac.iterations << " hypotheses\n";
    }
    if (!ransac.success) {
        std::cerr << "[V5 Error] Homography estimation failed (" << num_matches
                  << " matches, at least 4 consistent ones are needed).\n";
        return false;
    }
    if (verbose) {
        std::cout << "  H (B -> A)         : [";
        for (int i = 0; i < 9; ++i) std::cout << H.m[i] << (i == 8 ? "]\n" : (i % 3 == 2 ? "; " : " "));
    }

    // Stage 6 (as V4): warp + blend with the crop rectangle found on the device.
    nvtxRangePushA("S6");
    timer.start(stream);
    const bool warped = warp_and_blend_cuda_v4(imgA, imgB, s1a.image.data, s1b.image.data, H, output,
                                               config.crop_to_covered, s6, stream);
    timer.stop(stream);
    timings.warp_blend_ms = timer.elapsed_ms();
    nvtxRangePop();
    if (!warped) {
        std::cerr << "[V5 Error] Warping failed: invalid homography or canvas.\n";
        return false;
    }
    if (verbose) std::cout << "  Stage 6 (warp)     : panorama " << output.width << "x" << output.height << "\n";
    return true;
}
