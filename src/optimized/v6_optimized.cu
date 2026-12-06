// ============================================================================
// v6_optimized.cu - V6 CUDA pipeline: V5 + Stage 6 crop search and output copy
//
// Stages 1-5 are V5's (the fastest measured version of each). Stage 6 keeps
// V4's kernels for the coverage mask and the warp + blend; what changes is
// what the V5 profile (T4, medium Outdoor pair 3) showed as its cost:
//   row_rect_kernel  3.5 ms, about 40% of the GPU time of the pipeline: one
//       thread per canvas row, so about one warp per SM; at each column the
//       32 lanes read addresses `width` ints apart, and every stack comparison
//       re-reads heights[st[...]] after reading the stack (two dependent
//       global loads).
//     -> column runs and stack stored transposed (the lanes of a warp read
//        consecutive ints), written through a 32 x 33 shared-memory tile, and
//        the stack holds (column, height) pairs.
//   panorama D2H  ~1 ms from pageable memory (about 6.4 GB/s, 11.8 GB/s for
//       S1's pinned uploads), after a host allocation and zero fill of the
//       output inside the timed stage.
//     -> the output buffer is allocated and page-locked during setup
//        (initialize_stage6_cuda_v6), like V4's pinned inputs.
// The rectangle, the samples and the blend are unchanged, so the panorama is
// identical to V4/V5.
//
// Data stay on the device from the image upload to the matches. Each stage is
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

bool run_v6(const Image& imgA, const Image& imgB, Image& output,
            StageTimings& timings, const StitchConfig& config)
{
    timings = StageTimings();
    output = Image();
    if (!imgA.is_valid() || !imgB.is_valid()) {
        std::cerr << "[V6 Error] Invalid input image(s).\n";
        return false;
    }

    const bool verbose = config.verbose;
    if (verbose) {
        std::cout << "[V6 Optimized CUDA] Starting panorama stitching pipeline...\n"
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
    initialize_stage6_cuda_v6(imgA, imgB, output, s6);   // also reserves and pins the output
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
        std::cerr << "[V6 Error] Homography estimation failed (" << num_matches
                  << " matches, at least 4 consistent ones are needed).\n";
        return false;
    }
    if (verbose) {
        std::cout << "  H (B -> A)         : [";
        for (int i = 0; i < 9; ++i) std::cout << H.m[i] << (i == 8 ? "]\n" : (i % 3 == 2 ? "; " : " "));
    }

    // Stage 6 (V6): V4's warp + blend, crop search on the transposed layout,
    // panorama copied into the pinned buffer reserved during setup.
    nvtxRangePushA("S6");
    timer.start(stream);
    const bool warped = warp_and_blend_cuda_v6(imgA, imgB, s1a.image.data, s1b.image.data, H, output,
                                               config.crop_to_covered, s6, stream);
    timer.stop(stream);
    timings.warp_blend_ms = timer.elapsed_ms();
    nvtxRangePop();
    if (!warped) {
        std::cerr << "[V6 Error] Warping failed: invalid homography or canvas.\n";
        return false;
    }
    if (verbose) std::cout << "  Stage 6 (warp)     : panorama " << output.width << "x" << output.height << "\n";
    return true;
}
