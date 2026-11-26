// ============================================================================
// stage2_keypoints.cuh - GPU interface for V1/V2/V3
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

// ----------------------------------------------------------------------------
// CUDA V1: device-resident workspace, reusable for repeated calls on one stream
// ----------------------------------------------------------------------------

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
    DeviceBuffer<int> cell_counts, count;
    // Non-owning alias to the last reduction result; valid after selection.
    const float* max_response = nullptr;
};

/**
 * Allocates scratch/output and uploads the same Gaussian weights as V0.
 * Setup synchronizes stream to keep host weight storage alive until upload ends.
 * Call outside compute timing. Before reinitializing/destroying a workspace,
 * synchronize all its users; use one workspace per concurrent image/stream and
 * keep the allocating CUDA device current. Positive dimensions and shared valid
 * config are required. Invalid shape/config throws std::invalid_argument.
 */
void initialize_stage2_cuda(int width, int height, const StitchConfig& cfg,
                           Stage2CudaWorkspace& work, cudaStream_t stream = 0);

/**
 * Asynchronous V1 steps. Input pointers reference width*height device floats;
 * grayscale values must be finite intensities in [0,255]. Shape and allocation-
 * related config must match initialization. No allocation, host copy or timing
 * inside these calls. All kernels use the supplied stream; callers use events
 * or synchronize before reading outputs or reusing storage on another stream.
 */
void harris_response_map_v1(const float* gray, const StitchConfig& cfg,
                            Stage2CudaWorkspace& work, cudaStream_t stream = 0);

/** Also usable with a fixed finite response map to test selection independently. */
void select_keypoints_v1(const float* response, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream = 0);

/**
 * Full Stage 2; output work.keypoints.data[0..*work.count.data) stays on device.
 * Ordered by cell row-major, then keypoint_better; empty output has count = 0.
 * GPU errors follow CHECK_CUDA_ERROR/CHECK_LAST_CUDA_ERROR in cuda_utils.cuh.
 * V2/V3 are intentionally deferred until profiling supports an optimization.
 */
void detect_keypoints_v1(const float* gray, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream = 0);

#endif // STAGE2_KEYPOINTS_CUH
