// ============================================================================
// stage5_homography.cuh - CUDA RANSAC interface (V1)
//
// The matches come from Stage 4 on the device. Hypotheses are generated and
// scored in parallel (one block per hypothesis, inliers counted by a block
// reduction) and the hypothesis is selected on the device with V0's rules
// (midterm plan 7.1/7.2). The point normalization and the least-squares
// refinement are V0's host code, so the result stays consistent with V0.
// ============================================================================
#ifndef STAGE5_HOMOGRAPHY_CUH
#define STAGE5_HOMOGRAPHY_CUH

#include "cuda_utils.cuh"
#include "v0_sequential/stage5_homography.h"

/** Device buffers of Stage 5, allocated once outside the timed stages. */
struct Stage5CudaWorkspace
{
    int capacity = 0;                       // max matches (Stage 4 capacity)
    int iterations = 0;                     // max(ransac_iterations, 1)
    DeviceBuffer<PointMatch> normalized;    // Hartley-normalized copy of the matches
    DeviceBuffer<float> transforms;         // T_A (9 floats) then T_B (9 floats)
    DeviceBuffer<float> hypotheses;         // iterations x 9, denormalized
    DeviceBuffer<int> counts;               // inliers per hypothesis, -1 = no valid sample
    DeviceBuffer<int> best;                 // selected index, its inliers, hypotheses evaluated
    DeviceBuffer<float> best_h;             // selected hypothesis
};

void initialize_stage5_cuda(int capacity, const StitchConfig& cfg, Stage5CudaWorkspace& work);

/**
 * RANSAC on the device matches[0 .. *count) (Stage 4 output). Synchronizes
 * the stream: it reads the match count, the matches (for the host-side
 * normalization and refinement) and the selected hypothesis. num_matches
 * receives the number of matches used.
 */
RansacResult estimate_homography_cuda_v1(const PointMatch* matches, const int* count,
                                         const StitchConfig& cfg, Stage5CudaWorkspace& work,
                                         Homography& h, int& num_matches, cudaStream_t stream = 0);

#endif // STAGE5_HOMOGRAPHY_CUH
