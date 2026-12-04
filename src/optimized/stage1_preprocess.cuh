// ============================================================================
// stage1_preprocess.cuh - Stage 1 (CUDA V1/V2/V3): grayscale + separable Gaussian
//
// Author  : Dang Le Duc Thinh (23120360)
// Sources : existing project algorithm contract; see stitch_helpers.h.
//           V2 tiling idea (shared-memory tile with an apron/halo) from
//           V. Podlozhnyuk, "Image Convolution with CUDA", NVIDIA, 2007;
//           no code copied.
//
// Versions (midterm GPU plan, sections 7.2-7.4):
//   V1  one thread per pixel; grayscale, row pass and column pass are three
//       separate kernels reading global memory through the V0 helpers.
//   V2  same grayscale kernel; each filter pass loads a tile plus its halo
//       into shared memory once, then all 2r + 1 taps read shared memory.
//   V3  no new Stage 1 idea in the plan, so V3 runs the V2 kernels.
// All versions keep the V0 taps, replicated borders and pass order, so the
// output equals V0 up to the GPU's fused multiply-add rounding (bit-exact
// when built with nvcc -fmad=false).
// ============================================================================
#ifndef STAGE1_PREPROCESS_CUH
#define STAGE1_PREPROCESS_CUH

#include "common.h"
#include "stitch_helpers.h"

#include "cuda_utils.cuh"

// ----------------------------------------------------------------------------
// Device-resident workspace for one image, reusable for repeated runs
// ----------------------------------------------------------------------------

struct Stage1CudaWorkspace
{
    int width = 0, height = 0, channels = 0, num_pixels = 0;
    int radius = 0;                  // r = ceil(3 * blur_sigma); 0 = no blur, as in V0
    float sigma = 0.0f;              // blur_sigma the taps were built from
    DeviceBuffer<uint8_t> image;     // interleaved 8-bit input (upload target)
    DeviceBuffer<float> gaussian;    // 2r + 1 taps, same values as V0
    DeviceBuffer<float> scratch;     // row-pass result
    DeviceBuffer<float> gray;        // Stage 1 output: blurred grayscale for Stages 2-3
};

/**
 * Allocates the input, scratch and output buffers and uploads the same
 * Gaussian taps as V0 (make_gaussian_weights with r = ceil(3 * sigma)).
 * Synchronizes the stream so the host taps outlive the copy; call outside
 * compute timing. Use one workspace per concurrent image/stream. Invalid
 * shape or a non-finite/too large blur_sigma throws std::invalid_argument.
 */
void initialize_stage1_cuda(int width, int height, int channels, const StitchConfig& cfg,
                            Stage1CudaWorkspace& work, cudaStream_t stream = 0);

/**
 * Host -> device copy of img into work.image (the V1/V2 pipelines time it as
 * part of Stage 1, and Stage 6 reuses work.image). img must match the
 * workspace shape and stay alive until the stream has executed the copy.
 */
void upload_stage1_input(const Image& img, Stage1CudaWorkspace& work, cudaStream_t stream = 0);

// ----------------------------------------------------------------------------
// Stage 1 entry points. image points to width*height*channels device bytes
// (usually work.image.data); the result is work.gray.data, which stays on the
// device for Stages 2 and 3. Asynchronous: no allocation, host copy or timing
// inside; callers use events or synchronize before reading the output.
// ----------------------------------------------------------------------------

void preprocess_v1(const uint8_t* image, const StitchConfig& cfg,
                   Stage1CudaWorkspace& work, cudaStream_t stream = 0);

/** V2 requires (8 + 2r) * 32 floats of shared memory per block, i.e. r <= 188. */
void preprocess_v2(const uint8_t* image, const StitchConfig& cfg,
                   Stage1CudaWorkspace& work, cudaStream_t stream = 0);

/** V3 keeps the V2 Stage 1 unchanged (no Stage 1 optimization planned for V3). */
inline void preprocess_v3(const uint8_t* image, const StitchConfig& cfg,
                          Stage1CudaWorkspace& work, cudaStream_t stream = 0)
{
    preprocess_v2(image, cfg, work, stream);
}

// ----------------------------------------------------------------------------
// The separable filter alone (row pass src -> tmp, column pass tmp -> dst),
// for any float image and any device taps; Stage 2 smooths its structure
// tensor with the same operation. tmp must differ from src and dst; dst may
// alias src because the column pass reads only tmp.
// ----------------------------------------------------------------------------

void separable_filter_cuda_v1(const float* src, float* tmp, float* dst, int width, int height,
                              const float* taps, int radius, cudaStream_t stream = 0);

void separable_filter_cuda_v2(const float* src, float* tmp, float* dst, int width, int height,
                              const float* taps, int radius, cudaStream_t stream = 0);

#endif // STAGE1_PREPROCESS_CUH
