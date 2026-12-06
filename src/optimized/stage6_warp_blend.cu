// ============================================================================
// stage6_warp_blend.cu - CUDA V1/V4/V6: cylindrical inverse warp + blend
//
// V1: coverage mask and panorama pixels on the GPU (one thread per pixel);
//     the mask is copied back and V0's largest_covered_rect runs on the host.
// V4: the crop rectangle is found on the GPU (column run lengths, one V0
//     stack scan per row, then a selection with V0's tie rule), so only five
//     ints come back instead of the mask, and the host scan, which took most
//     of Stage 6, is gone. H^-1 is a kernel parameter and every buffer comes
//     from a workspace allocated before the timed stages.
// V6: V4 with the crop search on a transposed layout (coalesced reads across
//     the rows of a warp, written through a shared-memory transpose), the bar
//     height kept on the stack (no dependent re-read), and the panorama copied
//     into a host buffer that was allocated and page-locked during setup.
// ============================================================================
#include "stage6_warp_blend.cuh"

#include <algorithm>
#include <climits>
#include <limits>
#include <vector>

namespace {
constexpr int kThreads = 256;
int blocks_for(size_t n) { return static_cast<int>((n + kThreads - 1) / kThreads); }

__global__ void coverage_kernel(const float* h_inv, CylinderView view,
                                int wa, int ha, int wb, int hb,
                                int width, int height, uint8_t* mask)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(width) * height;
    if (i >= n) return;
    const int x = static_cast<int>(i % width), y = static_cast<int>(i / width);
    mask[i] = is_covered(view, h_inv, x, y, wa, ha, wb, hb) ? 1 : 0;
}

__global__ void warp_blend_kernel(const uint8_t* a, int wa, int ha, int ca,
                                  const uint8_t* b, int wb, int hb, int cb,
                                  const float* h_inv, CylinderView view,
                                  int width, int height, uint8_t* output)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(width) * height;
    if (i >= n) return;
    const int x = static_cast<int>(i % width), y = static_cast<int>(i / width);
    warp_blend_pixel(a, wa, ha, ca, b, wb, hb, cb, h_inv, view,
                     x, y, output + i * 3);
}

// ---------------------------------------------------------------------------
// V4 kernels
// ---------------------------------------------------------------------------
constexpr int kRunThreads = 64;     // columns: about 2-8 thousand, small blocks reach more SMs
constexpr int kRowThreads = 32;     // rows: under a thousand, one warp per block
constexpr int kPickThreads = 1024;  // one block, power of two for the reduction

// H^-1 by value: kernel parameters are read from constant memory, so no device
// buffer and no host-to-device copy are needed.
__global__ void coverage_kernel_v4(Homography h_inv, CylinderView view,
                                   int wa, int ha, int wb, int hb,
                                   int width, int height, uint8_t* mask)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(width) * height;
    if (i >= n) return;
    const int x = static_cast<int>(i % width), y = static_cast<int>(i / width);
    mask[i] = is_covered(view, h_inv.m, x, y, wa, ha, wb, hb) ? 1 : 0;
}

__global__ void warp_blend_kernel_v4(const uint8_t* a, int wa, int ha, int ca,
                                     const uint8_t* b, int wb, int hb, int cb,
                                     Homography h_inv, CylinderView view,
                                     int width, int height, uint8_t* output)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(width) * height;
    if (i >= n) return;
    const int x = static_cast<int>(i % width), y = static_cast<int>(i / width);
    warp_blend_pixel(a, wa, ha, ca, b, wb, hb, cb, h_inv.m, view,
                     x, y, output + i * 3);
}

// Crop step 1, one thread per column: heights[y][x] = covered pixels ending at
// row y in column x, i.e. V0's run[x] after row y. Each row step reads and
// writes consecutive addresses across the threads.
__global__ void column_runs_kernel(const uint8_t* mask, int width, int height, int* heights)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    int run = 0;
    for (int y = 0; y < height; ++y) {
        const size_t i = static_cast<size_t>(y) * width + x;
        run = mask[i] ? run + 1 : 0;
        heights[i] = run;
    }
}

// Crop step 2, one thread per row: V0's stack scan over heights[y][.] with the
// same pops and the same strict '>', so each row keeps V0's first rectangle of
// largest area among those ending at that row. The stack lives in global
// memory (one row's worth of ints per thread).
__global__ void row_rect_kernel(const int* heights, int width, int height, int* stack, int* row_best)
{
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    const int* run = heights + static_cast<size_t>(y) * width;
    int* st = stack + static_cast<size_t>(y) * width;
    int depth = 0;
    long long best = 0;
    int bx = 0, by = 0, bw = 0, bh = 0;
    for (int x = 0; x <= width; ++x) {
        const int cur = x < width ? run[x] : 0;
        while (depth > 0 && run[st[depth - 1]] >= cur) {
            const int bar = run[st[--depth]];
            const int left = depth == 0 ? 0 : st[depth - 1] + 1;
            const long long area = static_cast<long long>(bar) * (x - left);
            if (area > best) {
                best = area;
                bx = left;
                bw = x - left;
                by = y - bar + 1;
                bh = bar;
            }
        }
        if (x < width) st[depth++] = x;
    }
    int* out = row_best + static_cast<size_t>(y) * 5;
    out[0] = static_cast<int>(best);   // <= width * height <= INT_MAX
    out[1] = bx;
    out[2] = by;
    out[3] = bw;
    out[4] = bh;
}

// Crop step 3: V0 visits the rows in order and replaces its rectangle only by
// a strictly larger one, so the result is the largest area with ties going to
// the lowest row. Writes area, x0, y0, width, height (area 0: nothing covered).
__global__ void pick_rect_kernel(const int* row_best, int height, int* rect)
{
    __shared__ int area[kPickThreads];
    __shared__ int row[kPickThreads];
    const int tid = threadIdx.x;
    int a = 0, r = -1;
    for (int y = tid; y < height; y += blockDim.x) {
        const int v = row_best[static_cast<size_t>(y) * 5];
        if (v > a) {
            a = v;
            r = y;
        }
    }
    area[tid] = a;
    row[tid] = r;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            const int oa = area[tid + stride], orow = row[tid + stride];
            if (oa > area[tid] || (oa == area[tid] && orow >= 0 && (row[tid] < 0 || orow < row[tid]))) {
                area[tid] = oa;
                row[tid] = orow;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int y = row[0];
        rect[0] = area[0];
        for (int c = 1; c < 5; ++c) rect[c] = y >= 0 ? row_best[static_cast<size_t>(y) * 5 + c] : 0;
    }
}

// ---------------------------------------------------------------------------
// V6 kernels: the crop search of V4 with a transposed layout. In V4 lane y of
// row_rect_kernel reads heights[y * width + x], so the 32 lanes of a warp read
// 32 addresses `width` ints apart at every step; here heights_t[x * height + y]
// puts them next to each other (one transaction).
// ---------------------------------------------------------------------------
constexpr int kTile = 32;           // columns per block and rows per chunk (one warp)

// Crop step 1 (V6), one thread per column as in V4, one warp per block. The
// run lengths of a 32-row chunk go to a shared tile (padded to 33 columns, no
// bank conflicts), then the warp writes the tile transposed: lane r stores
// row y0 + r of each column, so every store is 32 consecutive ints (the
// shared-memory transpose of Lecture 06). The mask reads stay coalesced.
__global__ void column_runs_transposed_kernel(const uint8_t* mask, int width, int height, int* heights_t)
{
    __shared__ int tile[kTile][kTile + 1];   // tile[row in chunk][column in block]
    const int lane = threadIdx.x;
    const int x0 = blockIdx.x * kTile;
    const int x = x0 + lane;
    int run = 0;
    for (int y0 = 0; y0 < height; y0 += kTile) {
        for (int r = 0; r < kTile; ++r) {
            const int y = y0 + r;
            if (x < width && y < height) run = mask[static_cast<size_t>(y) * width + x] ? run + 1 : 0;
            tile[r][lane] = run;
        }
        __syncthreads();
        const int y = y0 + lane;
        for (int c = 0; c < kTile; ++c) {
            const int col = x0 + c;
            if (col < width && y < height) heights_t[static_cast<size_t>(col) * height + y] = tile[lane][c];
        }
        __syncthreads();   // the next chunk overwrites the tile
    }
}

// Crop step 2 (V6): V4's row_rect_kernel on the transposed layout. The stack
// keeps (column, height) pairs, so a comparison or a pop reads the bar height
// from the stack entry instead of a second, dependent global load
// heights[st[...]]. Same pushes, pops and strict '>' as V0/V4, so each row
// gets the same rectangle. Stack entry d of row y is at stack_t[d * height + y].
__global__ void row_rect_transposed_kernel(const int* heights_t, int width, int height, int2* stack_t,
                                           int* row_best)
{
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    const size_t stride = static_cast<size_t>(height);
    int depth = 0;
    long long best = 0;
    int bx = 0, by = 0, bw = 0, bh = 0;
    for (int x = 0; x <= width; ++x) {
        const int cur = x < width ? heights_t[static_cast<size_t>(x) * stride + y] : 0;
        while (depth > 0 && stack_t[(depth - 1) * stride + y].y >= cur) {
            const int bar = stack_t[--depth * stride + y].y;
            const int left = depth == 0 ? 0 : stack_t[(depth - 1) * stride + y].x + 1;
            const long long area = static_cast<long long>(bar) * (x - left);
            if (area > best) {
                best = area;
                bx = left;
                bw = x - left;
                by = y - bar + 1;
                bh = bar;
            }
        }
        if (x < width) stack_t[depth++ * stride + y] = make_int2(x, cur);
    }
    int* out = row_best + static_cast<size_t>(y) * 5;
    out[0] = static_cast<int>(best);   // <= width * height <= INT_MAX
    out[1] = bx;
    out[2] = by;
    out[3] = bw;
    out[4] = bh;
}

template <typename T>
void ensure_size(DeviceBuffer<T>& buffer, size_t count)
{
    if (buffer.size < count) buffer.allocate(count);
}

int blocks_of(size_t n, int threads) { return static_cast<int>((n + threads - 1) / threads); }

// Host geometry shared by V1 and V4 (same as V0's warp_and_blend).
bool canvas_geometry(const Image& a, const Image& b, const Homography& h, Homography& h_inv,
                     CylinderView& view, int& width, int& height)
{
    if (!invert_homography(h, h_inv)) return false;
    view.focal = estimate_focal(a, b, h);
    cylinder_basis(a, b, h, view.focal, view.basis);
    if (!compute_canvas(a, b, h, view, width, height)) return false;
    const size_t canvas_pixels = static_cast<size_t>(width) * height;
    return canvas_pixels != 0 && canvas_pixels <= static_cast<size_t>(INT_MAX) &&
           canvas_pixels <= std::numeric_limits<size_t>::max() / 3;
}
} // namespace

bool warp_and_blend_cuda_v1(const Image& a, const Image& b, const uint8_t* dev_a, const uint8_t* dev_b,
                            const Homography& h, Image& panorama, bool crop, cudaStream_t stream)
{
    if (!a.is_valid() || !b.is_valid() || dev_a == nullptr || dev_b == nullptr) return false;
    Homography h_inv;
    CylinderView view;
    int width = 0, height = 0;
    if (!canvas_geometry(a, b, h, h_inv, view, width, height)) return false;
    const size_t canvas_pixels = static_cast<size_t>(width) * height;

    DeviceBuffer<uint8_t> dmask;
    DeviceBuffer<float> dh_inv;
    dh_inv.allocate(9);
    CHECK_CUDA_ERROR(cudaMemcpyAsync(dh_inv.data, h_inv.m, 9 * sizeof(float), cudaMemcpyHostToDevice, stream));

    int x0 = 0, y0 = 0, out_width = width, out_height = height;
    if (crop) {
        dmask.allocate(canvas_pixels);
        coverage_kernel<<<blocks_for(canvas_pixels), kThreads, 0, stream>>>(
            dh_inv.data, view, a.width, a.height, b.width, b.height, width, height, dmask.data);
        CHECK_LAST_CUDA_ERROR();
        std::vector<uint8_t> mask(canvas_pixels);
        CHECK_CUDA_ERROR(cudaMemcpyAsync(mask.data(), dmask.data, canvas_pixels, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
        if (!largest_covered_rect(mask.data(), width, height, x0, y0, out_width, out_height)) return false;
        view.origin_x += static_cast<float>(x0);
        view.origin_y += static_cast<float>(y0);
    }

    panorama = Image(out_width, out_height, 3);
    DeviceBuffer<uint8_t> dout;
    const size_t out_pixels = static_cast<size_t>(out_width) * out_height;
    dout.allocate(out_pixels * 3);
    warp_blend_kernel<<<blocks_for(out_pixels), kThreads, 0, stream>>>(
        dev_a, a.width, a.height, a.channels, dev_b, b.width, b.height, b.channels,
        dh_inv.data, view, out_width, out_height, dout.data);
    CHECK_LAST_CUDA_ERROR();
    CHECK_CUDA_ERROR(cudaMemcpyAsync(panorama.data.data(), dout.data, out_pixels * 3,
                                     cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    return true;
}

// ---------------------------------------------------------------------------
// V4
// ---------------------------------------------------------------------------
void initialize_stage6_cuda(const Image& a, const Image& b, Stage6CudaWorkspace& work)
{
    // Canvases of two overlapping photos are smaller than the two inputs
    // together; twice that is reserved so the timed stage normally allocates
    // nothing (a larger canvas grows the buffers inside Stage 6).
    const size_t input = static_cast<size_t>(a.width) * a.height + static_cast<size_t>(b.width) * b.height;
    const size_t pixels = std::min<size_t>(2 * input, INT_MAX);
    const size_t rows = std::min<size_t>(2 * (static_cast<size_t>(a.height) + b.height), pixels);
    ensure_size(work.mask, pixels);
    ensure_size(work.heights, pixels);
    ensure_size(work.stack, pixels);
    ensure_size(work.row_best, 5 * rows);
    ensure_size(work.rect, 5);
    ensure_size(work.output, 3 * pixels);
}

bool largest_covered_rect_cuda(const uint8_t* dmask, int width, int height, Stage6CudaWorkspace& work,
                               int& x0, int& y0, int& rect_width, int& rect_height, cudaStream_t stream)
{
    if (dmask == nullptr || width <= 0 || height <= 0) return false;
    const size_t n = static_cast<size_t>(width) * height;
    ensure_size(work.heights, n);
    ensure_size(work.stack, n);
    ensure_size(work.row_best, 5 * static_cast<size_t>(height));
    ensure_size(work.rect, 5);
    column_runs_kernel<<<blocks_of(width, kRunThreads), kRunThreads, 0, stream>>>(
        dmask, width, height, work.heights.data);
    CHECK_LAST_CUDA_ERROR();
    row_rect_kernel<<<blocks_of(height, kRowThreads), kRowThreads, 0, stream>>>(
        work.heights.data, width, height, work.stack.data, work.row_best.data);
    CHECK_LAST_CUDA_ERROR();
    pick_rect_kernel<<<1, kPickThreads, 0, stream>>>(work.row_best.data, height, work.rect.data);
    CHECK_LAST_CUDA_ERROR();
    int rect[5];
    CHECK_CUDA_ERROR(cudaMemcpyAsync(rect, work.rect.data, sizeof(rect), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    if (rect[0] <= 0) return false;
    x0 = rect[1];
    y0 = rect[2];
    rect_width = rect[3];
    rect_height = rect[4];
    return true;
}

bool warp_and_blend_cuda_v4(const Image& a, const Image& b, const uint8_t* dev_a, const uint8_t* dev_b,
                            const Homography& h, Image& panorama, bool crop, Stage6CudaWorkspace& work,
                            cudaStream_t stream)
{
    if (!a.is_valid() || !b.is_valid() || dev_a == nullptr || dev_b == nullptr) return false;
    Homography h_inv;
    CylinderView view;
    int width = 0, height = 0;
    if (!canvas_geometry(a, b, h, h_inv, view, width, height)) return false;
    const size_t canvas_pixels = static_cast<size_t>(width) * height;

    int out_width = width, out_height = height;
    if (crop) {
        ensure_size(work.mask, canvas_pixels);
        coverage_kernel_v4<<<blocks_for(canvas_pixels), kThreads, 0, stream>>>(
            h_inv, view, a.width, a.height, b.width, b.height, width, height, work.mask.data);
        CHECK_LAST_CUDA_ERROR();
        int x0 = 0, y0 = 0;
        if (!largest_covered_rect_cuda(work.mask.data, width, height, work, x0, y0, out_width, out_height, stream))
            return false;
        view.origin_x += static_cast<float>(x0);
        view.origin_y += static_cast<float>(y0);
    }

    panorama = Image(out_width, out_height, 3);
    const size_t out_pixels = static_cast<size_t>(out_width) * out_height;
    ensure_size(work.output, out_pixels * 3);
    warp_blend_kernel_v4<<<blocks_for(out_pixels), kThreads, 0, stream>>>(
        dev_a, a.width, a.height, a.channels, dev_b, b.width, b.height, b.channels,
        h_inv, view, out_width, out_height, work.output.data);
    CHECK_LAST_CUDA_ERROR();
    CHECK_CUDA_ERROR(cudaMemcpyAsync(panorama.data.data(), work.output.data, out_pixels * 3,
                                     cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    return true;
}

// ---------------------------------------------------------------------------
// V6
// ---------------------------------------------------------------------------
namespace {
void release_pinned_output(Stage6CudaWorkspace& work)
{
    if (work.pinned_host != nullptr) cudaHostUnregister(work.pinned_host);
    work.pinned_host = nullptr;
}
} // namespace

Stage6CudaWorkspace::~Stage6CudaWorkspace()
{
    release_pinned_output(*this);
}

void initialize_stage6_cuda_v6(const Image& a, const Image& b, Image& panorama, Stage6CudaWorkspace& work)
{
    initialize_stage6_cuda(a, b, work);
    ensure_size(work.stack2, work.mask.size);   // depth <= width per row: width * height entries
    release_pinned_output(work);
    panorama = Image();
    panorama.data.resize(work.output.size);     // zero-filled here, outside the timed stages
    if (cudaHostRegister(panorama.data.data(), panorama.data.size(), cudaHostRegisterDefault) == cudaSuccess)
        work.pinned_host = panorama.data.data();
    else
        cudaGetLastError();   // clear the error of a refused registration; copies stay pageable
}

bool largest_covered_rect_cuda_v6(const uint8_t* dmask, int width, int height, Stage6CudaWorkspace& work,
                                  int& x0, int& y0, int& rect_width, int& rect_height, cudaStream_t stream)
{
    if (dmask == nullptr || width <= 0 || height <= 0) return false;
    const size_t n = static_cast<size_t>(width) * height;
    ensure_size(work.heights, n);
    ensure_size(work.stack2, n);
    ensure_size(work.row_best, 5 * static_cast<size_t>(height));
    ensure_size(work.rect, 5);
    column_runs_transposed_kernel<<<blocks_of(width, kTile), kTile, 0, stream>>>(
        dmask, width, height, work.heights.data);
    CHECK_LAST_CUDA_ERROR();
    row_rect_transposed_kernel<<<blocks_of(height, kRowThreads), kRowThreads, 0, stream>>>(
        work.heights.data, width, height, work.stack2.data, work.row_best.data);
    CHECK_LAST_CUDA_ERROR();
    pick_rect_kernel<<<1, kPickThreads, 0, stream>>>(work.row_best.data, height, work.rect.data);
    CHECK_LAST_CUDA_ERROR();
    int rect[5];
    CHECK_CUDA_ERROR(cudaMemcpyAsync(rect, work.rect.data, sizeof(rect), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    if (rect[0] <= 0) return false;
    x0 = rect[1];
    y0 = rect[2];
    rect_width = rect[3];
    rect_height = rect[4];
    return true;
}

bool warp_and_blend_cuda_v6(const Image& a, const Image& b, const uint8_t* dev_a, const uint8_t* dev_b,
                            const Homography& h, Image& panorama, bool crop, Stage6CudaWorkspace& work,
                            cudaStream_t stream)
{
    if (!a.is_valid() || !b.is_valid() || dev_a == nullptr || dev_b == nullptr) return false;
    Homography h_inv;
    CylinderView view;
    int width = 0, height = 0;
    if (!canvas_geometry(a, b, h, h_inv, view, width, height)) return false;
    const size_t canvas_pixels = static_cast<size_t>(width) * height;

    int out_width = width, out_height = height;
    if (crop) {
        ensure_size(work.mask, canvas_pixels);
        coverage_kernel_v4<<<blocks_for(canvas_pixels), kThreads, 0, stream>>>(
            h_inv, view, a.width, a.height, b.width, b.height, width, height, work.mask.data);
        CHECK_LAST_CUDA_ERROR();
        int x0 = 0, y0 = 0;
        if (!largest_covered_rect_cuda_v6(work.mask.data, width, height, work, x0, y0, out_width, out_height,
                                          stream))
            return false;
        view.origin_x += static_cast<float>(x0);
        view.origin_y += static_cast<float>(y0);
    }

    const size_t out_pixels = static_cast<size_t>(out_width) * out_height;
    const size_t out_bytes = out_pixels * 3;
    if (out_bytes > panorama.data.size()) {
        // Larger than the reserved buffer: unpin it before the vector reallocates
        // (pageable copy, as in V4).
        release_pinned_output(work);
        panorama.data.resize(out_bytes);
    }
    ensure_size(work.output, out_bytes);
    warp_blend_kernel_v4<<<blocks_for(out_pixels), kThreads, 0, stream>>>(
        dev_a, a.width, a.height, a.channels, dev_b, b.width, b.height, b.channels,
        h_inv, view, out_width, out_height, work.output.data);
    CHECK_LAST_CUDA_ERROR();
    CHECK_CUDA_ERROR(cudaMemcpyAsync(panorama.data.data(), work.output.data, out_bytes,
                                     cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    // Shrinking a vector keeps its storage, so the buffer stays the registered one.
    panorama.data.resize(out_bytes);
    panorama.width = out_width;
    panorama.height = out_height;
    panorama.channels = 3;
    return true;
}
