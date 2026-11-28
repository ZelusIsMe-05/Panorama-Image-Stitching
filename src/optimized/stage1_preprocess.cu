// ============================================================================
// stage1_preprocess.cu - Stage 1 (CUDA V1/V2): grayscale + separable Gaussian
//
// Author  : Dang Le Duc Thinh (23120360)
// Sources : see stage1_preprocess.cuh. Per-pixel arithmetic comes from the
//           shared V0 helpers in stitch_helpers.h; no external code.
//
// V1 maps one thread to one pixel in 1D blocks and reads every tap from
// global memory (the caches do whatever reuse they can). V2 changes only where
// the neighbours are read from: a 32 x 8 tile and its halo are loaded into
// shared memory once per block. Grayscale is a pure per-pixel map with no
// reuse, so V2 keeps the V1 grayscale kernel.
// ============================================================================
#include "stage1_preprocess.cuh"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace
{
const int kBlockSize = 256;      // V1: 1D blocks, one thread per pixel
const int kTileX = 32;           // V2: one warp per tile row -> coalesced loads,
const int kTileY = 8;            //     consecutive shared addresses (no bank conflicts)
const int kMaxRadius = 65536;    // keeps x + i and the tile sizes far from int overflow
const size_t kMaxSharedBytes = 48 * 1024;   // per-block limit without opt-in

int block_count(int n)
{
    return (n - 1) / kBlockSize + 1;
}

// Same rule as gaussian_radius() in v0_sequential/stage1_preprocess.cpp,
// restated here so the GPU code does not depend on the V0 stage interface.
int blur_radius(float sigma)
{
    if (!std::isfinite(sigma)) throw std::invalid_argument("blur_sigma must be finite");
    if (sigma > 0.0f && 3.0f * sigma > static_cast<float>(kMaxRadius))
        throw std::invalid_argument("blur_sigma is too large for Stage 1 CUDA");
    return sigma > 0.0f ? static_cast<int>(std::ceil(3.0f * sigma)) : 0;
}

size_t row_tile_bytes(int radius)
{
    return static_cast<size_t>(kTileY) * (kTileX + 2 * radius) * sizeof(float);
}

size_t col_tile_bytes(int radius)
{
    return static_cast<size_t>(kTileY + 2 * radius) * kTileX * sizeof(float);
}

void validate_filter(const float* src, const float* tmp, const float* dst, int width, int height,
                     const float* taps, int radius)
{
    if (src == nullptr || tmp == nullptr || dst == nullptr || taps == nullptr)
        throw std::invalid_argument("Null separable filter buffer");
    if (tmp == src || tmp == dst)
        throw std::invalid_argument("Separable filter scratch must not alias src or dst");
    if (width <= 0 || height <= 0 || static_cast<size_t>(width) * height > INT_MAX)
        throw std::invalid_argument("Separable filter requires 0 < width*height <= INT_MAX");
    if (radius < 0 || radius > kMaxRadius)
        throw std::invalid_argument("Separable filter radius out of range");
}

void validate_tile_radius(int radius)
{
    if (col_tile_bytes(radius) > kMaxSharedBytes || row_tile_bytes(radius) > kMaxSharedBytes)
        throw std::invalid_argument("Separable filter radius too large for the V2 shared-memory tile");
}

void validate_workspace(const uint8_t* image, const StitchConfig& cfg, const Stage1CudaWorkspace& work)
{
    if (work.num_pixels <= 0 || work.gray.data == nullptr)
        throw std::invalid_argument("Stage 1 CUDA workspace is not initialized");
    if (cfg.blur_sigma != work.sigma)
        throw std::invalid_argument("Reinitialize Stage 1 CUDA workspace after blur_sigma changes");
    if (image == nullptr) throw std::invalid_argument("Null Stage 1 CUDA input image");
}

// ----------------------------------------------------------------------------
// V1 kernels: one thread per pixel, global memory only
// ----------------------------------------------------------------------------

// BT.601 through the V0 helper; 1- and 2-channel images copy channel 0 as V0 does.
__global__ void gray_kernel_v1(const uint8_t* image, int channels, int n, float* gray)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const uint8_t* px = image + static_cast<size_t>(i) * channels;
        gray[i] = channels >= 3 ? rgb_to_gray(px[0], px[1], px[2]) : static_cast<float>(px[0]);
    }
}

// Each tap is a global read; neighbouring threads re-read the same pixels.
__global__ void blur_row_kernel_v1(const float* in, int width, int n,
                                   const float* taps, int radius, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = convolve_row_at(in, width, i % width, i / width, taps, radius);
}

__global__ void blur_col_kernel_v1(const float* in, int width, int height, int n,
                                   const float* taps, int radius, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = convolve_col_at(in, width, height, i % width, i / width, taps, radius);
}

// ----------------------------------------------------------------------------
// V2 kernels: shared-memory tile + halo. Block = blockDim.x x blockDim.y
// output pixels. Halo pixels are loaded with the same clamp_index as V0, and
// the taps are summed in the same order as convolve_row_at/convolve_col_at,
// so each output is the same sum of the same products as in V1.
// ----------------------------------------------------------------------------

// Tile row ty holds pixels x0 - r .. x0 + blockDim.x + r - 1 of image row y,
// loaded and read only by the warp of row ty. Threads outside the image skip
// the work but still reach the barrier.
__global__ void blur_row_tiled_kernel_v2(const float* in, int width, int height,
                                         const float* taps, int radius, float* out)
{
    extern __shared__ float tile[];
    const int tile_w = blockDim.x + 2 * radius;
    const int x0 = blockIdx.x * blockDim.x;
    const int x = x0 + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    float* row_tile = tile + threadIdx.y * tile_w;
    if (y < height)
    {
        const float* row = in + static_cast<size_t>(y) * width;
        for (int c = threadIdx.x; c < tile_w; c += blockDim.x)
            row_tile[c] = row[clamp_index(x0 - radius + c, width)];
    }
    __syncthreads();
    if (x < width && y < height)
    {
        float sum = 0.0f;
        for (int i = -radius; i <= radius; ++i)
            sum += taps[i + radius] * row_tile[threadIdx.x + radius + i];
        out[static_cast<size_t>(y) * width + x] = sum;
    }
}

// Tile column tx holds rows y0 - r .. y0 + blockDim.y + r - 1 of image
// column x. Each load step is one warp reading 32 consecutive floats of a row.
__global__ void blur_col_tiled_kernel_v2(const float* in, int width, int height,
                                         const float* taps, int radius, float* out)
{
    extern __shared__ float tile[];
    const int tile_h = blockDim.y + 2 * radius;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y0 = blockIdx.y * blockDim.y;
    const int y = y0 + threadIdx.y;
    if (x < width)
    {
        for (int r = threadIdx.y; r < tile_h; r += blockDim.y)
            tile[r * blockDim.x + threadIdx.x] =
                in[static_cast<size_t>(clamp_index(y0 - radius + r, height)) * width + x];
    }
    __syncthreads();
    if (x < width && y < height)
    {
        float sum = 0.0f;
        for (int i = -radius; i <= radius; ++i)
            sum += taps[i + radius] * tile[(threadIdx.y + radius + i) * blockDim.x + threadIdx.x];
        out[static_cast<size_t>(y) * width + x] = sum;
    }
}

void launch_gray(const uint8_t* image, const Stage1CudaWorkspace& work, cudaStream_t stream)
{
    gray_kernel_v1<<<block_count(work.num_pixels), kBlockSize, 0, stream>>>(
        image, work.channels, work.num_pixels, work.gray.data);
    CHECK_LAST_CUDA_ERROR();
}
} // namespace

// ----------------------------------------------------------------------------
// Host setup: allocate once, copy taps once; not part of kernel timing.
// ----------------------------------------------------------------------------
void initialize_stage1_cuda(int width, int height, int channels, const StitchConfig& cfg,
                            Stage1CudaWorkspace& work, cudaStream_t stream)
{
    if (width <= 0 || height <= 0 || static_cast<size_t>(width) * height > INT_MAX)
        throw std::invalid_argument("Stage 1 CUDA requires 0 < width*height <= INT_MAX");
    if (channels <= 0) throw std::invalid_argument("Stage 1 CUDA requires at least one channel");
    const int radius = blur_radius(cfg.blur_sigma);
    const std::vector<float> taps = make_gaussian_weights(cfg.blur_sigma, radius);
    const size_t n = static_cast<size_t>(width) * height;

    work.image.allocate(n * channels);
    work.gray.allocate(n);
    work.scratch.allocate(radius > 0 ? n : 0);
    work.gaussian.allocate(taps.size());
    CHECK_CUDA_ERROR(cudaMemcpyAsync(work.gaussian.data, taps.data(), taps.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    work.width = width;
    work.height = height;
    work.channels = channels;
    work.num_pixels = static_cast<int>(n);
    work.radius = radius;
    work.sigma = cfg.blur_sigma;
}

void upload_stage1_input(const Image& img, Stage1CudaWorkspace& work, cudaStream_t stream)
{
    if (!img.is_valid() || img.width != work.width || img.height != work.height ||
        img.channels != work.channels || work.image.data == nullptr)
        throw std::invalid_argument("Image shape does not match the Stage 1 CUDA workspace");
    CHECK_CUDA_ERROR(cudaMemcpyAsync(work.image.data, img.data.data(), img.data.size(),
                                     cudaMemcpyHostToDevice, stream));
}

// ----------------------------------------------------------------------------
// Separable filter: same stream orders the row pass before the column pass.
// ----------------------------------------------------------------------------
void separable_filter_cuda_v1(const float* src, float* tmp, float* dst, int width, int height,
                              const float* taps, int radius, cudaStream_t stream)
{
    validate_filter(src, tmp, dst, width, height, taps, radius);
    const int n = width * height;
    blur_row_kernel_v1<<<block_count(n), kBlockSize, 0, stream>>>(src, width, n, taps, radius, tmp);
    CHECK_LAST_CUDA_ERROR();
    blur_col_kernel_v1<<<block_count(n), kBlockSize, 0, stream>>>(tmp, width, height, n, taps, radius, dst);
    CHECK_LAST_CUDA_ERROR();
}

void separable_filter_cuda_v2(const float* src, float* tmp, float* dst, int width, int height,
                              const float* taps, int radius, cudaStream_t stream)
{
    validate_filter(src, tmp, dst, width, height, taps, radius);
    validate_tile_radius(radius);
    const dim3 block(kTileX, kTileY);
    const dim3 grid((width - 1) / kTileX + 1, (height - 1) / kTileY + 1);
    blur_row_tiled_kernel_v2<<<grid, block, row_tile_bytes(radius), stream>>>(
        src, width, height, taps, radius, tmp);
    CHECK_LAST_CUDA_ERROR();
    blur_col_tiled_kernel_v2<<<grid, block, col_tile_bytes(radius), stream>>>(
        tmp, width, height, taps, radius, dst);
    CHECK_LAST_CUDA_ERROR();
}

// ----------------------------------------------------------------------------
// Stage 1: grayscale into work.gray, then blur in place (gray -> scratch -> gray).
// ----------------------------------------------------------------------------
void preprocess_v1(const uint8_t* image, const StitchConfig& cfg,
                   Stage1CudaWorkspace& work, cudaStream_t stream)
{
    validate_workspace(image, cfg, work);
    launch_gray(image, work, stream);
    if (work.radius > 0)
        separable_filter_cuda_v1(work.gray.data, work.scratch.data, work.gray.data, work.width,
                                 work.height, work.gaussian.data, work.radius, stream);
}

void preprocess_v2(const uint8_t* image, const StitchConfig& cfg,
                   Stage1CudaWorkspace& work, cudaStream_t stream)
{
    validate_workspace(image, cfg, work);
    if (work.radius > 0) validate_tile_radius(work.radius);   // throw before any launch
    launch_gray(image, work, stream);
    if (work.radius > 0)
        separable_filter_cuda_v2(work.gray.data, work.scratch.data, work.gray.data, work.width,
                                 work.height, work.gaussian.data, work.radius, stream);
}
