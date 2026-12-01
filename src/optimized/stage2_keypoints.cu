// ============================================================================
// stage2_keypoints.cu - Stage 2 (CUDA V1/V2): Harris + NMS + Grid Top-K
//
// Author  : Tran Nguyen Tri Thanh (23120356)
// Sources : Harris & Stephens 1988 (see stitch_helpers.h).
//           Ref/Demo/02-MatAdd.cu: indexing, guards, host/device separation;
//           Ref/Demo/05-MemoryDemo.cu: global-memory convolution baseline;
//           Ref/Slides/CSC14120-Lecture04-CUDAParallelExecution(P2).pdf:
//           block reduction, followed here by additional kernel passes.
//           Project helpers/comparator reused; developed with Codex assistance.
//
// ============================================================================
#include "stage2_keypoints.cuh"

#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>

namespace
{
const int kBlockSize = 256; // Power of two: required by the reduction below.
constexpr int kSobelTileX = 32;
constexpr int kSobelTileY = 8;

int block_count(int n)
{
    return (n - 1) / kBlockSize + 1;
}

void validate_workspace(const StitchConfig& cfg, const Stage2CudaWorkspace& work)
{
    std::string error;
    if (!validate_stitch_config(cfg, error)) throw std::invalid_argument(error);
    if (work.width <= 0 || work.height <= 0 || work.count.data == nullptr)
        throw std::invalid_argument("Stage 2 CUDA workspace is not initialized");
    const StitchConfig& init = work.config;
    if (cfg.harris_window != init.harris_window || cfg.harris_sigma != init.harris_sigma ||
        cfg.grid_cell_size != init.grid_cell_size || cfg.grid_top_k != init.grid_top_k)
        throw std::invalid_argument("Reinitialize Stage 2 CUDA workspace after shape/config changes");
    // Shared helpers form x+radius / y+radius with signed integer arithmetic.
    const int radius = std::max(cfg.harris_nms_radius, cfg.harris_window / 2);
    if (radius > INT_MAX - std::max(work.width, work.height))
        throw std::invalid_argument("Stage 2 CUDA neighborhood index overflow");
}

__global__ void sobel_products_kernel_v1(const float* gray, int width, int height,
                                        int n, float* xx, float* yy, float* xy)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float gx, gy;
        sobel_at(gray, width, height, i % width, i / width, gx, gy);
        xx[i] = gx * gx;
        yy[i] = gy * gy;
        xy[i] = gx * gy;
    }
}

__global__ void sobel_products_kernel_v2(const float* gray, int width, int height,
                                        float* xx, float* yy, float* xy)
{
    constexpr int pitch = kSobelTileX + 2;
    constexpr int rows = kSobelTileY + 2;
    __shared__ float tile[pitch * rows];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * kSobelTileX + tx;
    const int x0 = blockIdx.x * kSobelTileX;
    const int y0 = blockIdx.y * kSobelTileY;
    for (int j = tid; j < pitch * rows; j += kSobelTileX * kSobelTileY)
    {
        // Widen before adding halo offsets, even for very large valid images.
        const long long sx = static_cast<long long>(x0) + j % pitch - 1;
        const long long sy = static_cast<long long>(y0) + j / pitch - 1;
        const int x = sx < 0 ? 0 : (sx >= width ? width - 1 : static_cast<int>(sx));
        const int y = sy < 0 ? 0 : (sy >= height ? height - 1 : static_cast<int>(sy));
        tile[j] = gray[static_cast<size_t>(y) * width + x];
    }
    __syncthreads();
    if (tx < width - x0 && ty < height - y0)
    {
        float gx, gy;
        sobel_at(tile, pitch, rows, tx + 1, ty + 1, gx, gy);
        const size_t i = static_cast<size_t>(y0 + ty) * width + x0 + tx;
        xx[i] = gx * gx;
        yy[i] = gy * gy;
        xy[i] = gx * gy;
    }
}

__global__ void tensor_row_kernel_v1(const float* in, int width, int n,
                                     const float* kernel, int radius, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = convolve_row_at(in, width, i % width, i / width, kernel, radius);
}

__global__ void tensor_col_kernel_v1(const float* in, int width, int height, int n,
                                     const float* kernel, int radius, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = convolve_col_at(in, width, height, i % width, i / width, kernel, radius);
}

__global__ void harris_response_kernel_v1(const float* xx, const float* yy,
                                          const float* xy, int n, float k, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = harris_response(xx[i], yy[i], xy[i], k);
}

__global__ void max_response_kernel_v1(const float* in, int n, int width,
                                       int height, int border, bool first_pass,
                                       float* block_max)
{
    __shared__ float values[kBlockSize];
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;
    float value = 0.0f;
    if (i < n)
    {
        const int x = i % width, y = i / width;
        if (!first_pass || (x >= border && x < width - border &&
                            y >= border && y < height - border))
            value = fmaxf(0.0f, in[i]);
    }
    values[tid] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride) values[tid] = fmaxf(values[tid], values[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) block_max[blockIdx.x] = values[0];
}

__global__ void nms_kernel_v1(const float* response, int width, int height, int n,
                              int border, int radius, float alpha,
                              const float* maximum, uint8_t* mask)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const int x = i % width, y = i / width;
        const bool valid = x >= border && x < width - border &&
                           y >= border && y < height - border;
        mask[i] = valid && *maximum > 0.0f && response[i] > alpha * *maximum &&
                  is_local_max(response, width, height, x, y, radius);
    }
}

__global__ void grid_top_k_kernel_v1(const float* response, const uint8_t* mask,
                                     int width, int height, int cells_x, int cells,
                                     int cell_size, int k, Keypoint* points, int* counts)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cells) return;
    const int x0 = (c % cells_x) * cell_size;
    const int y0 = (c / cells_x) * cell_size;
    const int x1 = x0 + min(cell_size, width - x0);
    const int y1 = y0 + min(cell_size, height - y0);
    Keypoint* best = points + static_cast<size_t>(c) * k;
    int count = 0;
    for (int y = y0; y < y1; ++y)
    {
        for (int x = x0; x < x1; ++x)
        {
            const size_t i = static_cast<size_t>(y) * width + x;
            if (!mask[i]) continue;
            const Keypoint kp = {static_cast<float>(x), static_cast<float>(y), response[i], 0.0f};
            if (count == k && !keypoint_better(kp, best[count - 1])) continue;
            int pos = min(count, k - 1);
            while (pos > 0 && keypoint_better(kp, best[pos - 1]))
            {
                best[pos] = best[pos - 1];
                --pos;
            }
            best[pos] = kp;
            if (count < k) ++count;
        }
    }
    counts[c] = count;
}

__global__ void pack_keypoints_kernel_v1(const Keypoint* cells, const int* counts,
                                        int num_cells, int k, Keypoint* out, int* total)
{
    int count = 0;
    for (int c = 0; c < num_cells; ++c)
        for (int j = 0; j < counts[c]; ++j)
            out[count++] = cells[static_cast<size_t>(c) * k + j];
    *total = count;
}

// Hillis-Steele scan pass. Each launch reads only the previous buffer, so
// there are no inter-thread dependencies within a pass.
__global__ void inclusive_scan_pass_v3(const int* in, int* out, int n, int offset)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = in[i] + (i >= offset ? in[i - offset] : 0);
}

// One thread per cell copies its already-ranked Top-K points to the prefix
// offset. Cell order and within-cell keypoint_better order are preserved.
__global__ void pack_keypoints_v3(const Keypoint* cells, const int* counts,
                                  const int* inclusive_offsets, int num_cells, int k,
                                  Keypoint* out, int* total)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < num_cells)
    {
        const int start = inclusive_offsets[c] - counts[c];
        for (int j = 0; j < counts[c]; ++j)
            out[start + j] = cells[static_cast<size_t>(c) * k + j];
    }
    if (c == num_cells - 1) *total = inclusive_offsets[c];
}
} // namespace

// ----------------------------------------------------------------------------
// ============================= HOST SETUP ===================================
// ----------------------------------------------------------------------------

void initialize_stage2_cuda(int width, int height, const StitchConfig& cfg,
                           Stage2CudaWorkspace& work, cudaStream_t stream)
{
    std::string error;
    if (!validate_stitch_config(cfg, error)) throw std::invalid_argument(error);
    if (width <= 0 || height <= 0 || static_cast<size_t>(width) * height > INT_MAX)
        throw std::invalid_argument("Stage 2 CUDA requires 0 < width*height <= INT_MAX");
    const int radius = std::max(cfg.harris_nms_radius, cfg.harris_window / 2);
    if (radius > INT_MAX - std::max(width, height))
        throw std::invalid_argument("Stage 2 CUDA neighborhood index overflow");
    const int cells_x = (width - 1) / cfg.grid_cell_size + 1;
    const int cells_y = (height - 1) / cfg.grid_cell_size + 1;
    const int n = width * height;
    const int cells = cells_x * cells_y; // Each cell has >= 1 pixel, so <= n.
    const size_t cell_area = static_cast<size_t>(std::min(width, cfg.grid_cell_size)) *
                             std::min(height, cfg.grid_cell_size);
    const int k = static_cast<int>(std::min(static_cast<size_t>(cfg.grid_top_k), cell_area));
    if (static_cast<size_t>(cells) > std::numeric_limits<size_t>::max() / k)
        throw std::overflow_error("Stage 2 CUDA cell capacity overflow");
    const size_t capacity = static_cast<size_t>(cells) * k;
    const std::vector<float> kernel = make_gaussian_weights(cfg.harris_sigma, cfg.harris_window / 2);

    for (int t = 0; t < 3; ++t) work.tensor[t].allocate(n);
    work.scratch.allocate(n);
    work.response.allocate(n);
    work.nms_mask.allocate(n);
    work.gaussian.allocate(kernel.size());
    work.reduce_a.allocate(block_count(n));
    work.reduce_b.allocate(block_count(n));
    work.cell_points.allocate(capacity);
    work.keypoints.allocate(std::min(capacity, static_cast<size_t>(n)));
    work.cell_counts.allocate(cells);
    work.scan_a.allocate(cells);
    work.scan_b.allocate(cells);
    work.count.allocate(1);
    CHECK_CUDA_ERROR(cudaMemcpyAsync(work.gaussian.data, kernel.data(), kernel.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemsetAsync(work.count.data, 0, sizeof(int), stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    work.width = width;
    work.height = height;
    work.num_pixels = n;
    work.cells_x = cells_x;
    work.num_cells = cells;
    work.points_per_cell = k;
    work.config = cfg;
    work.max_response = nullptr;
}

static void harris_response_map_impl(const float* gray, const StitchConfig& cfg,
                                     Stage2CudaWorkspace& work, cudaStream_t stream,
                                     bool tiled_sobel)
{
    validate_workspace(cfg, work);
    if (gray == nullptr) throw std::invalid_argument("Null Stage 2 CUDA grayscale input");
    const int n = work.num_pixels, width = work.width, height = work.height;
    const int blocks = block_count(n);
    if (tiled_sobel)
    {
        // Very tall images retain the valid V1 path instead of an invalid launch.
        const int tiles_y = (height - 1) / kSobelTileY + 1;
        if (tiles_y <= 65535)
        {
            const dim3 threads(kSobelTileX, kSobelTileY);
            const dim3 grid((width - 1) / kSobelTileX + 1, tiles_y);
            sobel_products_kernel_v2<<<grid, threads, 0, stream>>>(
                gray, width, height, work.tensor[0].data, work.tensor[1].data, work.tensor[2].data);
        }
        else
            sobel_products_kernel_v1<<<blocks, kBlockSize, 0, stream>>>(
                gray, width, height, n, work.tensor[0].data, work.tensor[1].data, work.tensor[2].data);
    }
    else
        sobel_products_kernel_v1<<<blocks, kBlockSize, 0, stream>>>(
            gray, width, height, n, work.tensor[0].data, work.tensor[1].data, work.tensor[2].data);
    CHECK_LAST_CUDA_ERROR();
    const int radius = static_cast<int>(work.gaussian.size / 2);
    if (radius > 0)
    {
        for (int t = 0; t < 3; ++t)
        {
            tensor_row_kernel_v1<<<blocks, kBlockSize, 0, stream>>>(
                work.tensor[t].data, width, n, work.gaussian.data, radius, work.scratch.data);
            CHECK_LAST_CUDA_ERROR();
            tensor_col_kernel_v1<<<blocks, kBlockSize, 0, stream>>>(
                work.scratch.data, width, height, n, work.gaussian.data, radius, work.tensor[t].data);
            CHECK_LAST_CUDA_ERROR();
        }
    }
    harris_response_kernel_v1<<<blocks, kBlockSize, 0, stream>>>(
        work.tensor[0].data, work.tensor[1].data, work.tensor[2].data, n, cfg.harris_k, work.response.data);
    CHECK_LAST_CUDA_ERROR();
}

// ----------------------------------------------------------------------------
// ============================== V1 ==========================================
// ----------------------------------------------------------------------------

void harris_response_map_v1(const float* gray, const StitchConfig& cfg,
                            Stage2CudaWorkspace& work, cudaStream_t stream)
{
    harris_response_map_impl(gray, cfg, work, stream, false);
}

void select_keypoints_v1(const float* response, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream)
{
    validate_workspace(cfg, work);
    if (response == nullptr) throw std::invalid_argument("Null Stage 2 CUDA response input");
    const int radius = cfg.harris_nms_radius;
    const int border = std::max(cfg.keypoint_border, radius);
    const float* input = response;
    float* output = work.reduce_a.data;
    int count = work.num_pixels;
    bool first_pass = true;
    do
    {
        const int blocks = block_count(count);
        max_response_kernel_v1<<<blocks, kBlockSize, 0, stream>>>(
            input, count, work.width, work.height, border, first_pass, output);
        CHECK_LAST_CUDA_ERROR();
        count = blocks;
        input = output;
        output = output == work.reduce_a.data ? work.reduce_b.data : work.reduce_a.data;
        first_pass = false;
    } while (count > 1);
    work.max_response = input;
    nms_kernel_v1<<<block_count(work.num_pixels), kBlockSize, 0, stream>>>(
        response, work.width, work.height, work.num_pixels, border, radius,
        cfg.harris_threshold_ratio, work.max_response, work.nms_mask.data);
    CHECK_LAST_CUDA_ERROR();
    grid_top_k_kernel_v1<<<block_count(work.num_cells), kBlockSize, 0, stream>>>(
        response, work.nms_mask.data, work.width, work.height, work.cells_x,
        work.num_cells, cfg.grid_cell_size, work.points_per_cell,
        work.cell_points.data, work.cell_counts.data);
    CHECK_LAST_CUDA_ERROR();
    pack_keypoints_kernel_v1<<<1, 1, 0, stream>>>(
        work.cell_points.data, work.cell_counts.data, work.num_cells,
        work.points_per_cell, work.keypoints.data, work.count.data);
    CHECK_LAST_CUDA_ERROR();
}

void detect_keypoints_v1(const float* gray, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream)
{
    harris_response_map_v1(gray, cfg, work, stream);
    select_keypoints_v1(work.response.data, cfg, work, stream);
}

// ----------------------------------------------------------------------------
// ============================== V2 ==========================================
// ----------------------------------------------------------------------------

void harris_response_map_v2(const float* gray, const StitchConfig& cfg,
                            Stage2CudaWorkspace& work, cudaStream_t stream)
{
    harris_response_map_impl(gray, cfg, work, stream, true);
}

void detect_keypoints_v2(const float* gray, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream)
{
    harris_response_map_v2(gray, cfg, work, stream);
    select_keypoints_v1(work.response.data, cfg, work, stream);
}

// ----------------------------------------------------------------------------
// ============================ V3 ==========================================
// ----------------------------------------------------------------------------

void select_keypoints_v3(const float* response, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream)
{
    validate_workspace(cfg, work);
    if (response == nullptr) throw std::invalid_argument("Null Stage 2 CUDA response input");

    const int radius = cfg.harris_nms_radius;
    const int border = std::max(cfg.keypoint_border, radius);
    const float* input = response;
    float* output = work.reduce_a.data;
    int count = work.num_pixels;
    bool first_pass = true;
    do
    {
        const int blocks = block_count(count);
        max_response_kernel_v1<<<blocks, kBlockSize, 0, stream>>>(
            input, count, work.width, work.height, border, first_pass, output);
        CHECK_LAST_CUDA_ERROR();
        count = blocks;
        input = output;
        output = output == work.reduce_a.data ? work.reduce_b.data : work.reduce_a.data;
        first_pass = false;
    } while (count > 1);
    work.max_response = input;

    nms_kernel_v1<<<block_count(work.num_pixels), kBlockSize, 0, stream>>>(
        response, work.width, work.height, work.num_pixels, border, radius,
        cfg.harris_threshold_ratio, work.max_response, work.nms_mask.data);
    CHECK_LAST_CUDA_ERROR();
    grid_top_k_kernel_v1<<<block_count(work.num_cells), kBlockSize, 0, stream>>>(
        response, work.nms_mask.data, work.width, work.height, work.cells_x,
        work.num_cells, cfg.grid_cell_size, work.points_per_cell,
        work.cell_points.data, work.cell_counts.data);
    CHECK_LAST_CUDA_ERROR();

    const int* scan_in = work.cell_counts.data;
    int* scan_out = work.scan_a.data;
    for (int offset = 1; offset < work.num_cells; offset <<= 1)
    {
        inclusive_scan_pass_v3<<<block_count(work.num_cells), kBlockSize, 0, stream>>>(
            scan_in, scan_out, work.num_cells, offset);
        CHECK_LAST_CUDA_ERROR();
        scan_in = scan_out;
        scan_out = scan_out == work.scan_a.data ? work.scan_b.data : work.scan_a.data;
    }
    pack_keypoints_v3<<<block_count(work.num_cells), kBlockSize, 0, stream>>>(
        work.cell_points.data, work.cell_counts.data, scan_in, work.num_cells,
        work.points_per_cell, work.keypoints.data, work.count.data);
    CHECK_LAST_CUDA_ERROR();
}

void detect_keypoints_v3(const float* gray, const StitchConfig& cfg,
                         Stage2CudaWorkspace& work, cudaStream_t stream)
{
    harris_response_map_v2(gray, cfg, work, stream);
    select_keypoints_v3(work.response.data, cfg, work, stream);
}
