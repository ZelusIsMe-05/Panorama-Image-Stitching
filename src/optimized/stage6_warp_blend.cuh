// ============================================================================
// stage6_warp_blend.cuh - CUDA cylindrical warp/blend interface (V1/V4/V6)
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

    // V6 only
    DeviceBuffer<int2> stack2;      // crop search: (column, height) stack, transposed layout
    void* pinned_host = nullptr;    // page-locked host output buffer (initialize_stage6_cuda_v6)

    Stage6CudaWorkspace() = default;
    Stage6CudaWorkspace(const Stage6CudaWorkspace&) = delete;
    Stage6CudaWorkspace& operator=(const Stage6CudaWorkspace&) = delete;
    ~Stage6CudaWorkspace();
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

/**
 * V6 setup (not timed): the V4 buffers, the (column, height) stack, and the
 * host output: panorama.data is sized to the capacity of work.output and
 * page-locked, so Stage 6 neither allocates nor zero-fills the output while
 * timed and its device-to-host copy is a direct DMA transfer. The buffer stays
 * registered until the workspace is destroyed, so panorama must outlive the
 * workspace. If the driver refuses, the buffer stays pageable (still
 * preallocated).
 */
void initialize_stage6_cuda_v6(const Image& a, const Image& b, Image& panorama, Stage6CudaWorkspace& work);

/** V6 crop search: same rectangle as largest_covered_rect_cuda (V0's rule),
 *  with the column runs and the stack stored transposed (one row per lane, so
 *  a warp's reads at one column are consecutive) and the bar height kept on
 *  the stack next to its column. */
bool largest_covered_rect_cuda_v6(const uint8_t* dmask, int width, int height, Stage6CudaWorkspace& work,
                                  int& x0, int& y0, int& rect_width, int& rect_height,
                                  cudaStream_t stream = 0);

/** V6: as V4 with the V6 crop search, and the panorama copied straight into
 *  the buffer prepared by initialize_stage6_cuda_v6 (pageable fallback if the
 *  panorama is larger). Same output as V4. */
bool warp_and_blend_cuda_v6(const Image& a, const Image& b, const uint8_t* dev_a, const uint8_t* dev_b,
                            const Homography& h, Image& panorama, bool crop, Stage6CudaWorkspace& work,
                            cudaStream_t stream = 0);

#endif // STAGE6_WARP_BLEND_CUH
