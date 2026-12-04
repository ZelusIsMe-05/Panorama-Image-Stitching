// ============================================================================
// v2_optimized.cu - V2 optimized CUDA pipeline
// ============================================================================
#include "versions.h"

#include "stage1_preprocess.cuh"
#include "stage2_keypoints.cuh"
#include "stage3_orb.cuh"
#include "stage4_matching.cuh"
#include "stage5_homography.cuh"
#include "stage6_warp_blend.cuh"
#include "v0_sequential/stage4_matching.h"

#include <iostream>
#include <vector>

bool run_v2(const Image& imgA, const Image& imgB, Image& output,
            StageTimings& timings, const StitchConfig& config)
{
    timings = StageTimings();
    output = Image();
    if (!imgA.is_valid() || !imgB.is_valid()) {
        std::cerr << "[V2 Error] Invalid input image(s).\n";
        return false;
    }

    const bool verbose = config.verbose;
    if (verbose) {
        std::cout << "[V2 Optimized CUDA] Starting panorama stitching pipeline...\n"
                  << "  Input A: " << imgA.width << "x" << imgA.height << " (" << imgA.channels << " channels)\n"
                  << "  Input B: " << imgB.width << "x" << imgB.height << " (" << imgB.channels << " channels)\n";
    }

    const cudaStream_t stream = 0;
    CpuTimer timer;
    Stage1CudaWorkspace s1a, s1b;
    Stage2CudaWorkspace s2a, s2b;
    Stage3CudaWorkspace s3a, s3b;

    // Stage 1: keep the measured V1 path; the tiled V2 candidate was slower
    // on GT1/medium, so V2 isolates the Stage 4 optimization.
    initialize_stage1_cuda(imgA.width, imgA.height, imgA.channels, config, s1a, stream);
    initialize_stage1_cuda(imgB.width, imgB.height, imgB.channels, config, s1b, stream);
    timer.start();
    upload_stage1_input(imgA, s1a, stream);
    upload_stage1_input(imgB, s1b, stream);
    preprocess_v1(s1a.image.data, config, s1a, stream);
    preprocess_v1(s1b.image.data, config, s1b, stream);
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    timings.preprocess_ms = timer.elapsed_ms();

    // Stage 2: keep V1 until profiling justifies its tiled alternative.
    initialize_stage2_cuda(imgA.width, imgA.height, config, s2a, stream);
    initialize_stage2_cuda(imgB.width, imgB.height, config, s2b, stream);
    timer.start();
    detect_keypoints_v1(s1a.gray.data, config, s2a, stream);
    detect_keypoints_v1(s1b.gray.data, config, s2b, stream);
    int countA = 0, countB = 0;
    CHECK_CUDA_ERROR(cudaMemcpyAsync(&countA, s2a.count.data, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(&countB, s2b.count.data, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    timings.detect_ms = timer.elapsed_ms();

    // Stage 3: keep V1; constant-memory pattern access was slower in the GT1 measurement.
    initialize_stage3_cuda(imgA.width, imgA.height, static_cast<int>(s2a.keypoints.size), config, s3a, stream);
    initialize_stage3_cuda(imgB.width, imgB.height, static_cast<int>(s2b.keypoints.size), config, s3b, stream);
    std::vector<Keypoint> kpsA(static_cast<size_t>(countA)), kpsB(static_cast<size_t>(countB));
    std::vector<Descriptor> descA(static_cast<size_t>(countA)), descB(static_cast<size_t>(countB));
    timer.start();
    compute_descriptors_v1(s1a.gray.data, s2a.keypoints.data, s2a.count.data, config, s3a, stream);
    compute_descriptors_v1(s1b.gray.data, s2b.keypoints.data, s2b.count.data, config, s3b, stream);
    if (countA > 0) {
        CHECK_CUDA_ERROR(cudaMemcpyAsync(kpsA.data(), s2a.keypoints.data, countA * sizeof(Keypoint), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_ERROR(cudaMemcpyAsync(descA.data(), s3a.descriptors.data, countA * sizeof(Descriptor), cudaMemcpyDeviceToHost, stream));
    }
    if (countB > 0) {
        CHECK_CUDA_ERROR(cudaMemcpyAsync(kpsB.data(), s2b.keypoints.data, countB * sizeof(Keypoint), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_ERROR(cudaMemcpyAsync(descB.data(), s3b.descriptors.data, countB * sizeof(Descriptor), cudaMemcpyDeviceToHost, stream));
    }
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    timings.describe_ms = timer.elapsed_ms();

    // Stage 4: V2 tiled CUDA descriptor search; point-coordinate assembly is host-side.
    timer.start();
    std::vector<Match> matches;
    match_descriptors_cuda_v2(descA, descB, config, matches, stream);
    std::vector<PointMatch> points;
    matches_to_points(kpsA, kpsB, matches, points);
    timings.match_ms = timer.elapsed_ms();

    // Stage 5: shared CUDA RANSAC and V0 least-squares refinement on host.
    timer.start();
    Homography H;
    const RansacResult ransac = estimate_homography_cuda_v1(points, config, H, nullptr, stream);
    timings.homography_ms = timer.elapsed_ms();
    if (verbose) {
        std::cout << "  Stage 2 (Harris)   : " << countA << " keypoints in A, " << countB << " in B\n";
        std::cout << "  Stage 4 (matching) : " << matches.size() << " matches after ratio test"
                  << (config.match_cross_check ? " + cross-check" : "") << "\n";
        std::cout << "  Stage 5 (RANSAC)   : " << ransac.num_inliers << " inliers / " << points.size()
                  << " matches, " << ransac.iterations << " hypotheses\n";
    }
    if (!ransac.success) {
        std::cerr << "[V2 Error] Homography estimation failed (" << points.size()
                  << " matches, at least 4 consistent ones are needed).\n";
        return false;
    }
    if (verbose) {
        std::cout << "  H (B -> A)         : [";
        for (int i = 0; i < 9; ++i) std::cout << H.m[i] << (i == 8 ? "]\n" : (i % 3 == 2 ? "; " : " "));
    }

    timer.start();
    const bool warped = warp_and_blend_cuda_v1(imgA, imgB, H, output, config.crop_to_covered, stream);
    timings.warp_blend_ms = timer.elapsed_ms();
    if (!warped) {
        std::cerr << "[V2 Error] Warping failed: invalid homography or canvas.\n";
        return false;
    }
    if (verbose) std::cout << "  Stage 6 (shared V1 warp)     : panorama " << output.width << "x" << output.height << "\n";
    return true;
}
