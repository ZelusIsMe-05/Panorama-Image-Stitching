// ============================================================================
// stage6_warp_blend.cu - CUDA V1: cylindrical inverse warp + blend
// ============================================================================
#include "stage6_warp_blend.cuh"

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
} // namespace

bool warp_and_blend_cuda_v1(const Image& a, const Image& b, const Homography& h,
                            Image& panorama, bool crop, cudaStream_t stream)
{
    if (!a.is_valid() || !b.is_valid()) return false;
    Homography h_inv;
    if (!invert_homography(h, h_inv)) return false;

    CylinderView view;
    view.focal = estimate_focal(a, b, h);
    cylinder_basis(a, b, h, view.focal, view.basis);
    int width = 0, height = 0;
    if (!compute_canvas(a, b, h, view, width, height)) return false;
    const size_t canvas_pixels = static_cast<size_t>(width) * height;
    if (canvas_pixels == 0 || canvas_pixels > static_cast<size_t>(INT_MAX) ||
        canvas_pixels > std::numeric_limits<size_t>::max() / 3) return false;

    DeviceBuffer<uint8_t> da, db, dmask;
    DeviceBuffer<float> dh_inv;
    da.allocate(a.data.size()); db.allocate(b.data.size()); dh_inv.allocate(9);
    CHECK_CUDA_ERROR(cudaMemcpyAsync(da.data, a.data.data(), a.data.size(), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(db.data, b.data.data(), b.data.size(), cudaMemcpyHostToDevice, stream));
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
        da.data, a.width, a.height, a.channels, db.data, b.width, b.height, b.channels,
        dh_inv.data, view, out_width, out_height, dout.data);
    CHECK_LAST_CUDA_ERROR();
    CHECK_CUDA_ERROR(cudaMemcpyAsync(panorama.data.data(), dout.data, out_pixels * 3,
                                     cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    return true;
}
