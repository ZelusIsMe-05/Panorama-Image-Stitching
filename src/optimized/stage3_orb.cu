// ============================================================================
// stage3_orb.cu - Stage 3 (CUDA V1/V2/V4): ORB descriptor (rotated BRIEF, 256 bits)
//
// Author  : Dang Le Duc Thinh (23120360)
// Sources : see stage3_orb.cuh. Orientation, angle bin and the V1 binary tests
//           come from the shared V0 helpers in stitch_helpers.h; the pattern
//           itself is built by the V0 host function make_orb_pattern (setup
//           only, outside timing). No external code.
//
// V1 maps one thread to one keypoint (midterm section 7.2): the thread sums
// the intensity-centroid moments over the disc in V0 order, picks the
// rotation bin, then runs the 256 tests of that rotation.
//
// V2 changes only where the pattern is read from (midterm section 3.3): the
// 30 rotations x 256 pairs (30 KB) are uploaded once to constant memory and
// each pair (x1, y1, x2, y2) is a single 32-bit constant read. The constant
// cache broadcasts a read only when all lanes of a warp use the same address,
// i.e. the same pair of the same rotation; lanes whose keypoints fall in
// different angle bins are served one address at a time. How much V2 gains
// over V1 therefore depends on how many bins a warp touches, which is what
// the V1/V2 Stage 3 times show. V3 runs the V2 kernel.
//
// V4 maps one warp to one keypoint. With one thread per keypoint a medium
// image gives only a few thousand threads, so most warp slots of the GPU stay
// empty (Nsight Compute on a T4: about 12% achieved occupancy, 7% SM
// throughput); 32 threads per keypoint give 32 times more warps to hide the
// memory latency. Its pattern stays in global memory: the 32 lanes read 32
// consecutive pairs of one rotation (128 contiguous bytes, one coalesced
// load), whereas constant memory would serve 32 different addresses one at a
// time.
// ============================================================================
#include "stage3_orb.cuh"

#include "v0_sequential/stage3_orb.h"   // make_orb_pattern: same test pattern as V0

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
// Few keypoints per image (about 1-20 thousand): small blocks spread them
// over more SMs than 256-thread blocks would. Nothing is shared in a block.
const int kBlockSize = 64;
const int kMaxConstantBins = 60;      // 60 x 256 x 4 B = 60 KB <= 64 KB constant bank
const int kMaxCentroidRadius = 46340; // keeps radius * radius in ic_angle within int
const int kWarpsPerBlockV4 = 4;       // V4: 4 keypoints (one warp each) per 128-thread block

// V2/V3: all rotations of the test pattern, pair i of bin b at index
// b * 256 + i; same byte layout as the V0 table (x1, y1, x2, y2 as int8).
__constant__ char4 c_orb_pairs[kMaxConstantBins * kOrbBits];

// Which pattern currently sits in c_orb_pairs (it is one table per program,
// shared by every workspace). make_orb_pattern depends only on these fields.
struct ConstantPattern
{
    bool valid = false;
    int patch_size = 0, angle_bins = 0;
    uint32_t seed = 0;

    bool holds(const StitchConfig& cfg) const
    {
        return valid && patch_size == cfg.orb_patch_size && angle_bins == cfg.orb_angle_bins &&
               seed == cfg.orb_pattern_seed;
    }
};
ConstantPattern g_constant_pattern;

int block_count(int n)
{
    return (n - 1) / kBlockSize + 1;
}

bool same_stage3_config(const StitchConfig& a, const StitchConfig& b)
{
    return a.orb_patch_size == b.orb_patch_size && a.orb_centroid_radius == b.orb_centroid_radius &&
           a.orb_angle_bins == b.orb_angle_bins && a.orb_pattern_seed == b.orb_pattern_seed;
}

void validate_launch(const float* gray, const Keypoint* kps, const int* count, const StitchConfig& cfg,
                     const Stage3CudaWorkspace& work)
{
    if (work.width <= 0 || work.height <= 0 || work.pattern.data == nullptr)
        throw std::invalid_argument("Stage 3 CUDA workspace is not initialized");
    if (!same_stage3_config(cfg, work.config))
        throw std::invalid_argument("Reinitialize Stage 3 CUDA workspace after ORB config changes");
    // A zero-capacity workspace launches nothing, so its (empty) buffers may be null.
    if (work.capacity > 0 && (gray == nullptr || kps == nullptr || count == nullptr))
        throw std::invalid_argument("Null Stage 3 CUDA input");
}

// ----------------------------------------------------------------------------
// V1: one thread per keypoint, pattern in global memory, V0 helpers
// ----------------------------------------------------------------------------

// Threads past the device-side count do nothing, so descriptors beyond it are
// left untouched (V0 produces exactly `count` descriptors).
__global__ void orb_kernel_v1(const float* gray, int width, int height, Keypoint* kps,
                              const int* count, int capacity, const int8_t* pattern,
                              int bins, int radius, Descriptor* desc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= min(*count, capacity)) return;
    const int cx = static_cast<int>(lroundf(kps[i].x));
    const int cy = static_cast<int>(lroundf(kps[i].y));
    const float theta = ic_angle(gray, width, height, cx, cy, radius);
    kps[i].angle = theta;
    const int8_t* rotated = pattern + static_cast<size_t>(angle_bin(theta, bins)) * kOrbBits * 4;
    orb_descriptor_at(gray, width, height, cx, cy, rotated, desc[i]);
}

// ----------------------------------------------------------------------------
// V2 (also V3): same mapping as V1, pattern in constant memory
// ----------------------------------------------------------------------------

// Same loop, bit order and comparisons as orb_descriptor_at in
// stitch_helpers.h; c_orb_pairs is indexed directly (not through a pointer)
// so the compiler emits constant-memory loads.
__global__ void orb_kernel_v2(const float* gray, int width, int height, Keypoint* kps,
                              const int* count, int capacity, int bins, int radius, Descriptor* desc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= min(*count, capacity)) return;
    const int cx = static_cast<int>(lroundf(kps[i].x));
    const int cy = static_cast<int>(lroundf(kps[i].y));
    const float theta = ic_angle(gray, width, height, cx, cy, radius);
    kps[i].angle = theta;
    const int base = angle_bin(theta, bins) * kOrbBits;
    for (int word = 0; word < kOrbBits / 32; ++word)
    {
        uint32_t bits = 0;
        for (int b = 0; b < 32; ++b)
        {
            const char4 p = c_orb_pairs[base + word * 32 + b];
            const float i1 = gray_at(gray, width, height, cx + p.x, cy + p.y);
            const float i2 = gray_at(gray, width, height, cx + p.z, cy + p.w);
            bits |= (i1 < i2 ? 1u : 0u) << b;
        }
        desc[i].bits[word] = bits;
    }
}

// ----------------------------------------------------------------------------
// V4: one warp per keypoint, same pattern table and tests as V1
// ----------------------------------------------------------------------------

// Orientation: lane l sums the disc pixels of columns dx = -r + l, -r + l + 32,
// ... over all rows, then a fixed shuffle tree adds the 32 partial moments.
// This adds in another order than V0's raster loop, so theta can differ in
// the last bits (as with the GPU's FMA and atan2f); only a keypoint whose
// angle lies exactly on a bin boundary could change bin.
// Tests: in round w, lane l runs test 32 w + l and __ballot_sync packs the 32
// results into word w (bit l = test 32 w + l, the bit order of
// orb_descriptor_at). The 32 lanes read 32 consecutive pairs of one rotation,
// i.e. 128 contiguous bytes of the pattern table.
__global__ void orb_kernel_v4(const float* gray, int width, int height, Keypoint* kps,
                              const int* count, int capacity, const int8_t* pattern,
                              int bins, int radius, Descriptor* desc)
{
    const unsigned full = 0xffffffffu;
    const int lane = threadIdx.x % 32;
    const int i = blockIdx.x * kWarpsPerBlockV4 + threadIdx.x / 32;
    if (i >= min(*count, capacity)) return;   // same i in the whole warp
    const int cx = static_cast<int>(lroundf(kps[i].x));
    const int cy = static_cast<int>(lroundf(kps[i].y));
    float m10 = 0.0f, m01 = 0.0f;
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius + lane; dx <= radius; dx += 32)
        {
            if (dx * dx + dy * dy > radius * radius) continue;
            const float v = gray_at(gray, width, height, cx + dx, cy + dy);
            m10 += static_cast<float>(dx) * v;
            m01 += static_cast<float>(dy) * v;
        }
    for (int offset = 16; offset > 0; offset /= 2)
    {
        m10 += __shfl_down_sync(full, m10, offset);
        m01 += __shfl_down_sync(full, m01, offset);
    }
    const float theta = __shfl_sync(full, atan2f(m01, m10), 0);   // lane 0 holds the totals
    if (lane == 0) kps[i].angle = theta;
    const int8_t* rotated = pattern + static_cast<size_t>(angle_bin(theta, bins)) * kOrbBits * 4;
    for (int word = 0; word < kOrbBits / 32; ++word)
    {
        const int8_t* p = rotated + 4 * (word * 32 + lane);
        const float i1 = gray_at(gray, width, height, cx + p[0], cy + p[1]);
        const float i2 = gray_at(gray, width, height, cx + p[2], cy + p[3]);
        const unsigned bits = __ballot_sync(full, i1 < i2);
        if (lane == 0) desc[i].bits[word] = bits;
    }
}
} // namespace

// ----------------------------------------------------------------------------
// Host setup: build and upload the pattern once; not part of kernel timing.
// ----------------------------------------------------------------------------
void initialize_stage3_cuda(int width, int height, int capacity, const StitchConfig& cfg,
                            Stage3CudaWorkspace& work, cudaStream_t stream)
{
    std::string error;
    if (!validate_stitch_config(cfg, error)) throw std::invalid_argument(error);
    if (width <= 0 || height <= 0 || static_cast<size_t>(width) * height > INT_MAX)
        throw std::invalid_argument("Stage 3 CUDA requires 0 < width*height <= INT_MAX");
    if (capacity < 0) throw std::invalid_argument("Stage 3 CUDA capacity must be non-negative");
    if (cfg.orb_centroid_radius > kMaxCentroidRadius ||
        cfg.orb_centroid_radius > INT_MAX - std::max(width, height))
        throw std::invalid_argument("orb_centroid_radius is too large for Stage 3 CUDA");

    const std::vector<int8_t> pattern = make_orb_pattern(cfg);
    const int bins = std::max(cfg.orb_angle_bins, 1);
    work.pattern.allocate(pattern.size());
    work.descriptors.allocate(static_cast<size_t>(capacity));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(work.pattern.data, pattern.data(), pattern.size(),
                                     cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    // V2 table: skipped when it already holds this pattern or cannot fit it
    // (V1 and V4 still work; V2 then throws at launch).
    if (bins <= kMaxConstantBins && !g_constant_pattern.holds(cfg))
    {
        g_constant_pattern.valid = false;
        CHECK_CUDA_ERROR(cudaMemcpyToSymbol(c_orb_pairs, pattern.data(), pattern.size()));
        g_constant_pattern.valid = true;
        g_constant_pattern.patch_size = cfg.orb_patch_size;
        g_constant_pattern.angle_bins = cfg.orb_angle_bins;
        g_constant_pattern.seed = cfg.orb_pattern_seed;
    }
    work.width = width;
    work.height = height;
    work.capacity = capacity;
    work.bins = bins;
    work.config = cfg;
}

// ----------------------------------------------------------------------------
// Launches: the grid covers the capacity; the device count trims it.
// ----------------------------------------------------------------------------
void compute_descriptors_v1(const float* gray, Keypoint* kps, const int* count, const StitchConfig& cfg,
                            Stage3CudaWorkspace& work, cudaStream_t stream)
{
    validate_launch(gray, kps, count, cfg, work);
    if (work.capacity == 0) return;
    orb_kernel_v1<<<block_count(work.capacity), kBlockSize, 0, stream>>>(
        gray, work.width, work.height, kps, count, work.capacity, work.pattern.data, work.bins,
        cfg.orb_centroid_radius, work.descriptors.data);
    CHECK_LAST_CUDA_ERROR();
}

void compute_descriptors_v2(const float* gray, Keypoint* kps, const int* count, const StitchConfig& cfg,
                            Stage3CudaWorkspace& work, cudaStream_t stream)
{
    validate_launch(gray, kps, count, cfg, work);
    if (work.bins > kMaxConstantBins)
        throw std::invalid_argument("orb_angle_bins exceeds the V2 constant-memory pattern table");
    if (!g_constant_pattern.holds(cfg))
        throw std::invalid_argument("Constant-memory ORB pattern belongs to another config; "
                                    "reinitialize the Stage 3 CUDA workspace");
    if (work.capacity == 0) return;
    orb_kernel_v2<<<block_count(work.capacity), kBlockSize, 0, stream>>>(
        gray, work.width, work.height, kps, count, work.capacity, work.bins,
        cfg.orb_centroid_radius, work.descriptors.data);
    CHECK_LAST_CUDA_ERROR();
}

void compute_descriptors_v4(const float* gray, Keypoint* kps, const int* count, const StitchConfig& cfg,
                            Stage3CudaWorkspace& work, cudaStream_t stream)
{
    validate_launch(gray, kps, count, cfg, work);
    if (work.capacity == 0) return;
    const int blocks = (work.capacity - 1) / kWarpsPerBlockV4 + 1;
    orb_kernel_v4<<<blocks, kWarpsPerBlockV4 * 32, 0, stream>>>(
        gray, work.width, work.height, kps, count, work.capacity, work.pattern.data, work.bins,
        cfg.orb_centroid_radius, work.descriptors.data);
    CHECK_LAST_CUDA_ERROR();
}
