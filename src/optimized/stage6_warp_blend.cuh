// ============================================================================
// stage6_warp_blend.cuh - CUDA cylindrical warp/blend interface (V1/V4)
// ============================================================================
#ifndef STAGE6_WARP_BLEND_CUH
#define STAGE6_WARP_BLEND_CUH

#include "cuda_utils.cuh"
#include "v0_sequential/stage6_warp_blend.h"

/** Builds the V0-compatible canvas/crop on the host and performs coverage and
 * panorama pixel generation on CUDA. dev_a/dev_b are the device copies of a
 * and b uploaded for Stage 1 (Stage1CudaWorkspace::image), so the images are
 * not transferred again; a and b give the shapes. Returns false for invalid
 * geometry.
 */
bool warp_and_blend_cuda_v1(const Image& a, const Image& b, const uint8_t* dev_a, const uint8_t* dev_b,
                            const Homography& h, Image& panorama, bool crop = true,
                            cudaStream_t stream = 0);

/** Device buffers of the V4 Stage 6 (canvas mask, crop search, panorama). */
struct Stage6CudaWorkspace
{
    DeviceBuffer<uint8_t> mask;     // coverage of the canvas
    DeviceBuffer<int> heights;      // per pixel: covered pixels ending there in its column
    DeviceBuffer<int> stack;        // crop search: one stack of column indices per row
    DeviceBuffer<int> row_best;     // per row: area, x0, y0, width, height
    DeviceBuffer<int> rect;         // selected rectangle, same 5 ints
    DeviceBuffer<uint8_t> output;   // RGB panorama
};

/** Allocates the V4 buffers for a canvas of up to twice the input area;
 *  call outside the timed stages. */
void initialize_stage6_cuda(const Image& a, const Image& b, Stage6CudaWorkspace& work);

/**
 * Device version of V0's largest_covered_rect on a width x height device
 * mask: same rectangle, including V0's choice among equal areas. Returns
 * false if no pixel is covered. Synchronizes the stream (the host needs the
 * size of the panorama).
 */
bool largest_covered_rect_cuda(const uint8_t* dmask, int width, int height, Stage6CudaWorkspace& work,
                               int& x0, int& y0, int& rect_width, int& rect_height,
                               cudaStream_t stream = 0);

/** V4: as V1, but the crop rectangle is found on the GPU, H^-1 is passed as a
 *  kernel parameter and the buffers come from `work`. Same output as V1. */
bool warp_and_blend_cuda_v4(const Image& a, const Image& b, const uint8_t* dev_a, const uint8_t* dev_b,
                            const Homography& h, Image& panorama, bool crop, Stage6CudaWorkspace& work,
                            cudaStream_t stream = 0);

#endif // STAGE6_WARP_BLEND_CUH
