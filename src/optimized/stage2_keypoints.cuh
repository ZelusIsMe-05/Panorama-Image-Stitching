// ============================================================================
// stage2_keypoints.cuh - GPU interface for V1-V4
//
// Author  : Tran Nguyen Tri Thanh (23120356)
// Update  : CUDA interface layout with Codex assistance.
// Sources : existing project algorithm contract; see stitch_helpers.h.
// ============================================================================
#ifndef STAGE2_KEYPOINTS_CUH
#define STAGE2_KEYPOINTS_CUH

#include "common.h"
#include "stitch_helpers.h"

#include "cuda_utils.cuh"

struct Stage2CudaWorkspace
{
    int width = 0, height = 0, num_pixels = 0;
    int cells_x = 0, num_cells = 0, points_per_cell = 0;
    StitchConfig config;
    DeviceBuffer<float> tensor[3];
    DeviceBuffer<float> scratch, response, gaussian;
    DeviceBuffer<float> reduce_a, reduce_b;
    DeviceBuffer<uint8_t> nms_mask;
    DeviceBuffer<Keypoint> cell_points, keypoints;
    DeviceBuffer<int> cell_counts, scan_a, scan_b, count;
    // Non-owning alias to the last reduction result; valid after selection.
    const float* max_response = nullptr;
};

void initialize_stage2_cuda(int width, int height, const StitchConfig& cfg,
                           Stage2CudaWorkspace& work, cudaStream_t stream = 0);

void harris_response_map_v1(const float* gray, const StitchConfig& cfg,
                            Stage2CudaWorkspace& work, cudaStream_t stream = 0);

void select_keypoints_v1(const float* response, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream = 0);

void detect_keypoints_v1(const float* gray, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream = 0);

/** V2: tiled Sobel and tiled structure-tensor smoothing (shared-memory tiles with halo). */
void harris_response_map_v2(const float* gray, const StitchConfig& cfg,
                            Stage2CudaWorkspace& work, cudaStream_t stream = 0);

void detect_keypoints_v2(const float* gray, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream = 0);

/** V3: V2's tiled Harris map, one block per cell for the grid Top-K and
 *  parallel prefix-sum packing of the per-cell Top-K points. */
void select_keypoints_v3(const float* response, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream = 0);

void detect_keypoints_v3(const float* gray, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream = 0);

/** V4: Sobel, tensor smoothing, response and its maximum fused in one kernel
 *  (falls back to V3 for very tall images or very wide tensor windows), then
 *  V3's selection. */
void detect_keypoints_v4(const float* gray, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream = 0);

#endif // STAGE2_KEYPOINTS_CUH
