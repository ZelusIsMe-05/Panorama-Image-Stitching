// ============================================================================
// stage6_warp_blend.cuh - CUDA cylindrical warp/blend interface (V1)
// ============================================================================
#ifndef STAGE6_WARP_BLEND_CUH
#define STAGE6_WARP_BLEND_CUH

#include "cuda_utils.cuh"
#include "v0_sequential/stage6_warp_blend.h"

/** Builds the V0-compatible canvas/crop on the host and performs coverage and
 * panorama pixel generation on CUDA. Returns false for invalid geometry.
 */
bool warp_and_blend_cuda_v1(const Image& a, const Image& b, const Homography& h,
                            Image& panorama, bool crop = true,
                            cudaStream_t stream = 0);

#endif // STAGE6_WARP_BLEND_CUH
