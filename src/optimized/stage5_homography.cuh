// ============================================================================
// stage5_homography.cuh - CUDA RANSAC interface (V1)
// ============================================================================
#ifndef STAGE5_HOMOGRAPHY_CUH
#define STAGE5_HOMOGRAPHY_CUH

#include "cuda_utils.cuh"
#include "v0_sequential/stage5_homography.h"

/** Evaluates RANSAC hypotheses in parallel on CUDA. Least-squares refinement
 * reuses the V0 host implementation after the best hypothesis is selected.
 */
RansacResult estimate_homography_cuda_v1(const std::vector<PointMatch>& matches,
                                         const StitchConfig& cfg,
                                         Homography& h,
                                         std::vector<uint8_t>* inlier_mask = nullptr,
                                         cudaStream_t stream = 0);

#endif // STAGE5_HOMOGRAPHY_CUH
