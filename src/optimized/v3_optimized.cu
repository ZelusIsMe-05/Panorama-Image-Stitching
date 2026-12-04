// ============================================================================
// v3_optimized.cu - V3 CUDA pipeline: V2 + parallel grid Top-K (midterm plan 7.4)
//
// Same pipeline as V2; only Stage 2's keypoint selection changes:
//   Stage 2  one block per cell selects the Top-K of the cell (block reduction
//            with the keypoint_better ranking) and a prefix sum over the cell
//            counts packs the keypoints (V1/V2 pack them with one thread).
// Stages 1 and 4 keep V2's shared-memory tiling and Stage 3 V2's
// constant-memory pattern; Stages 5 and 6 run the V1 kernels, as in V2.
//
// Data stay on the device from the image upload to the matches. The host only
// reads what V0's host code needs (the matches for the RANSAC normalization
// and refinement, the coverage mask for the crop) and the final panorama.
// Buffers are allocated before the timed stages; each stage is timed with
// CUDA events (transfers are counted in the stage that issues them).
// NVTX ranges S1..S6 mark the stages for Nsight Systems (per-stage kernel
// and copy times); they cost nothing when no profiler is attached.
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

bool run_v3(const Image& imgA, const Image& imgB, Image& output,
            StageTimings& timings, const StitchConfig& config)
{
    timings = StageTimings();
    output = Image();
    if (!imgA.is_valid() || !imgB.is_valid()) {
        std::cerr << "[V3 Error] Invalid input image(s).\n";
        return false;
    }

    const bool verbose = config.verbose;
    if (verbose) {
        std::cout << "[V3 Optimized CUDA] Starting panorama stitching pipeline...\n"
                  << "  Input A: " << imgA.width << "x" << imgA.height << " (" << imgA.channels << " channels)\n"
                  << "  Input B: " << imgB.width << "x" << imgB.height << " (" << imgB.channels << " channels)\n";
    }

    // Setup (not timed): device buffers and constant tables of every stage.
    const cudaStream_t stream = 0;
    Stage1CudaWorkspace s1a, s1b;
    Stage2CudaWorkspace s2a, s2b;
    Stage3CudaWorkspace s3a, s3b;
    Stage4CudaWorkspace s4;
    Stage5CudaWorkspace s5;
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
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    GpuTimer timer;

    // Stage 1 (as V2): upload both images, then grayscale + tiled separable Gaussian.
    nvtxRangePushA("S1");
    timer.start(stream);
    upload_stage1_input(imgA, s1a, stream);
    upload_stage1_input(imgB, s1b, stream);
    preprocess_v3(s1a.image.data, config, s1a, stream);
    preprocess_v3(s1b.image.data, config, s1b, stream);
    timer.stop(stream);
    timings.preprocess_ms = timer.elapsed_ms();
    nvtxRangePop();

    // Stage 2: V2 Harris map, then block-per-cell Top-K and prefix-sum packing.
    nvtxRangePushA("S2");
    timer.start(stream);
    detect_keypoints_v3(s1a.gray.data, config, s2a, stream);
    detect_keypoints_v3(s1b.gray.data, config, s2b, stream);
    timer.stop(stream);
    timings.detect_ms = timer.elapsed_ms();
    nvtxRangePop();

    // Stage 3 (as V2): ORB descriptors on the device keypoints, pattern in constant memory.
    nvtxRangePushA("S3");
    timer.start(stream);
    compute_descriptors_v3(s1a.gray.data, s2a.keypoints.data, s2a.count.data, config, s3a, stream);
    compute_descriptors_v3(s1b.gray.data, s2b.keypoints.data, s2b.count.data, config, s3b, stream);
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

    // Stage 5 (as V2): V1 parallel RANSAC.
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
        std::cerr << "[V3 Error] Homography estimation failed (" << num_matches
                  << " matches, at least 4 consistent ones are needed).\n";
        return false;
    }
    if (verbose) {
        std::cout << "  H (B -> A)         : [";
        for (int i = 0; i < 9; ++i) std::cout << H.m[i] << (i == 8 ? "]\n" : (i % 3 == 2 ? "; " : " "));
    }

    // Stage 6 (as V2): V1 warp + blend from the images already on the device.
    nvtxRangePushA("S6");
    timer.start(stream);
    const bool warped = warp_and_blend_cuda_v1(imgA, imgB, s1a.image.data, s1b.image.data, H, output,
                                               config.crop_to_covered, stream);
    timer.stop(stream);
    timings.warp_blend_ms = timer.elapsed_ms();
    nvtxRangePop();
    if (!warped) {
        std::cerr << "[V3 Error] Warping failed: invalid homography or canvas.\n";
        return false;
    }
    if (verbose) std::cout << "  Stage 6 (warp)     : panorama " << output.width << "x" << output.height << "\n";
    return true;
}
