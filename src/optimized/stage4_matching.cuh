// ============================================================================
// stage4_matching.cuh - CUDA descriptor matching interfaces (V1/V2/V4)
//
// Inputs and outputs stay on the device (midterm plan, section 7.1): the
// descriptors, keypoints and keypoint counts come straight from Stages 2-3,
// and the result is the compacted list of point correspondences that Stage 5
// reads on the device.
// ============================================================================
#ifndef STAGE4_MATCHING_CUH
#define STAGE4_MATCHING_CUH

#include "common.h"
#include "cuda_utils.cuh"

/** Device buffers of Stage 4, allocated once outside the timed stages. */
struct Stage4CudaWorkspace
{
    int capacity_a = 0, capacity_b = 0;       // keypoint capacities of A and B (Stage 2)
    DeviceBuffer<int> best_b, d1_b, d2_b;     // per A descriptor: nearest in B, d1, d2
    DeviceBuffer<int> best_a, d1_a, d2_a;     // per B descriptor: nearest in A (cross-check)
    DeviceBuffer<PointMatch> points;          // output: point pairs, ordered by idx_a as in V0
    DeviceBuffer<int> count;                  // output: number of matches (device int)
};

/** Allocates the buffers for at most capacity_a x capacity_b descriptors. */
void initialize_stage4_cuda(int capacity_a, int capacity_b, Stage4CudaWorkspace& work);

/**
 * Brute-force Hamming matching with ratio test and optional cross-check, then
 * matches_to_points on the device.
 *   desc_*, kps_*  device descriptors and keypoints of A and B (Stages 2-3)
 *   count_*        device ints with the number of keypoints (Stage 2), read on
 *                  the device, so no host copy or synchronization is needed
 * The output is work.points[0 .. *work.count) in V0 order (by idx_a).
 * Asynchronous: no allocation, host copy or timing inside.
 */
void match_descriptors_cuda_v1(const Descriptor* desc_a, const Keypoint* kps_a, const int* count_a,
                               const Descriptor* desc_b, const Keypoint* kps_b, const int* count_b,
                               const StitchConfig& cfg, Stage4CudaWorkspace& work,
                               cudaStream_t stream = 0);

/** V2: each block loads a tile of train descriptors into shared memory once and all its query threads reuse it. */
void match_descriptors_cuda_v2(const Descriptor* desc_a, const Keypoint* kps_a, const int* count_a,
                               const Descriptor* desc_b, const Keypoint* kps_b, const int* count_b,
                               const StitchConfig& cfg, Stage4CudaWorkspace& work,
                               cudaStream_t stream = 0);

/** V4: one warp per query descriptor (the lanes split the train set), both
 *  directions in one launch; same results as V1/V2. */
void match_descriptors_cuda_v4(const Descriptor* desc_a, const Keypoint* kps_a, const int* count_a,
                               const Descriptor* desc_b, const Keypoint* kps_b, const int* count_b,
                               const StitchConfig& cfg, Stage4CudaWorkspace& work,
                               cudaStream_t stream = 0);

#endif // STAGE4_MATCHING_CUH
