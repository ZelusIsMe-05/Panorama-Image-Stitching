// ============================================================================
// stage4_matching.cu - CUDA V1/V2/V4: Hamming + ratio test + cross-check
//
// V1: one thread per query descriptor reads every train descriptor from
//     global memory (midterm plan 7.2); a reverse pass serves the cross-check.
// V2: same mapping, but each block first loads a tile of train descriptors
//     into shared memory and all its query threads reuse it (plan 7.3).
// V4: one warp per query descriptor; the 32 lanes split the train set and a
//     shuffle tree merges their two nearest neighbours. Both directions run
//     in one launch. One thread per query left most of the GPU idle (Nsight
//     Compute on a T4: about 13% achieved occupancy for V2).
// All versions end with the same compaction, which keeps the matches in
// idx_a order (as V0) and builds the point pairs for Stage 5 on the device.
// ============================================================================
#include "stage4_matching.cuh"
#include "stitch_helpers.h"

#include <climits>
#include <stdexcept>

namespace {
constexpr int kThreads = 128;
constexpr int kTrainTile = 32;
constexpr int kCompactThreads = 1024;   // one block, power of two for the scan
constexpr int kWarpsPerBlockV4 = 4;     // V4: 4 queries (one warp each) per 128-thread block
int blocks_for(int n) { return n > 0 ? (n - 1) / kThreads + 1 : 0; }

// Keypoint count written by Stage 2, clamped to the buffer capacity.
__device__ inline int device_count(const int* count, int capacity)
{
    const int n = *count;
    return n < capacity ? n : capacity;
}

__global__ void nearest_two_kernel(const Descriptor* query, const int* query_count, int query_capacity,
                                   const Descriptor* train, const int* train_count, int train_capacity,
                                   int* best_index, int* best_distance, int* second_distance)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= device_count(query_count, query_capacity)) return;
    int best = -1, d1 = kNoDistance, d2 = kNoDistance;
    nearest_two(query[i], train, device_count(train_count, train_capacity), best, d1, d2);
    best_index[i] = best;
    best_distance[i] = d1;
    second_distance[i] = d2;
}

// V2: each block cooperatively loads a train tile once. Its query threads then
// reuse the shared descriptors, reducing repeated global-memory traffic.
// Train descriptors are visited in index order, so ties resolve as in V0.
__global__ void nearest_two_tiled_kernel(const Descriptor* query, const int* query_count, int query_capacity,
                                         const Descriptor* train, const int* train_count, int train_capacity,
                                         int* best_index, int* best_distance, int* second_distance)
{
    __shared__ Descriptor train_tile[kTrainTile];
    const int nq = device_count(query_count, query_capacity);
    if (static_cast<int>(blockIdx.x * blockDim.x) >= nq) return;   // whole block past the last query (uniform exit)
    const int nt = device_count(train_count, train_capacity);
    const int tid = threadIdx.x;
    const int query_index = blockIdx.x * blockDim.x + tid;
    const bool active = query_index < nq;
    Descriptor q{};
    if (active) q = query[query_index];
    int best = -1, d1 = kNoDistance, d2 = kNoDistance;

    for (int base = 0; base < nt; base += kTrainTile) {
        const int remaining = nt - base;
        const int tile_count = remaining < kTrainTile ? remaining : kTrainTile;
        if (tid < tile_count) train_tile[tid] = train[base + tid];
        __syncthreads();

        if (active) {
            for (int k = 0; k < tile_count; ++k) {
                const int d = hamming_distance(q, train_tile[k]);
                if (d < d1) {
                    d2 = d1;
                    d1 = d;
                    best = base + k;
                } else if (d < d2) {
                    d2 = d;
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        best_index[query_index] = best;
        best_distance[query_index] = d1;
        second_distance[query_index] = d2;
    }
}

// Adds another lane's (best, d1, d2) over its part of the train set: the
// nearest is the smaller (distance, index) pair, the second distance the
// smaller of the loser's d1 and the winner's d2. This depends only on the
// union of the parts, so it equals nearest_two's sequential result (lowest
// index on ties, d2 counting equal distances twice).
__device__ inline void merge_nearest(int& best, int& d1, int& d2, int o_best, int o_d1, int o_d2)
{
    if (o_d1 < d1 || (o_d1 == d1 && o_best < best)) {
        d2 = min(o_d2, d1);
        d1 = o_d1;
        best = o_best;
    } else {
        d2 = min(d2, o_d1);
    }
}

// V4: warp w < cap_a matches A[w] against B; warp cap_a + i matches B[i]
// against A for the cross-check. Lane l visits train j = l, l + 32, ... in
// increasing order (consecutive lanes read consecutive descriptors), then the
// shuffle tree leaves the merged result in lane 0.
__global__ void nearest_two_warp_kernel_v4(const Descriptor* desc_a, const int* count_a, int cap_a,
                                           const Descriptor* desc_b, const int* count_b, int cap_b,
                                           int total_warps,
                                           int* best_b, int* d1_b, int* d2_b,
                                           int* best_a, int* d1_a, int* d2_a)
{
    const unsigned full = 0xffffffffu;
    const int lane = threadIdx.x % 32;
    const int w = blockIdx.x * kWarpsPerBlockV4 + threadIdx.x / 32;
    if (w >= total_warps) return;   // the whole warp leaves together
    const bool forward = w < cap_a;
    const int q = forward ? w : w - cap_a;
    const int nq = forward ? device_count(count_a, cap_a) : device_count(count_b, cap_b);
    if (q >= nq) return;
    const int nt = forward ? device_count(count_b, cap_b) : device_count(count_a, cap_a);
    const Descriptor* train = forward ? desc_b : desc_a;
    const Descriptor query = forward ? desc_a[q] : desc_b[q];

    int best = -1, d1 = kNoDistance, d2 = kNoDistance;
    for (int j = lane; j < nt; j += 32) {
        const int d = hamming_distance(query, train[j]);
        if (d < d1) {
            d2 = d1;
            d1 = d;
            best = j;
        } else if (d < d2) {
            d2 = d;
        }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        const int o_best = __shfl_down_sync(full, best, offset);
        const int o_d1 = __shfl_down_sync(full, d1, offset);
        const int o_d2 = __shfl_down_sync(full, d2, offset);
        if (lane + offset < 32) merge_nearest(best, d1, d2, o_best, o_d1, o_d2);
    }
    if (lane == 0) {
        int* out_best = forward ? best_b : best_a;
        int* out_d1 = forward ? d1_b : d1_a;
        int* out_d2 = forward ? d2_b : d2_a;
        out_best[q] = best;
        out_d1[q] = d1;
        out_d2[q] = d2;
    }
}

// Same test as V0's match_descriptors: ratio test, then mutual nearest neighbour.
__device__ inline bool is_kept(int i, const int* best_b, const int* d1, const int* d2,
                               const int* best_a, int nb, float ratio, bool cross_check)
{
    const int j = best_b[i];
    return j >= 0 && j < nb && passes_ratio_test(d1[i], d2[i], ratio) &&
           (!cross_check || best_a[j] == i);
}

// One block. Thread t owns a contiguous chunk of A descriptors and counts its
// kept matches; an exclusive prefix sum (Hillis-Steele in shared memory) of
// those counts gives each thread its output offset, so the matches keep V0's
// idx_a order. Each kept match is written as its point pair (matches_to_points).
__global__ void compact_matches_kernel(const int* best_b, const int* d1, const int* d2, const int* best_a,
                                       const int* count_a, int capacity_a, const int* count_b, int capacity_b,
                                       float ratio, bool cross_check,
                                       const Keypoint* kps_a, const Keypoint* kps_b,
                                       PointMatch* points, int* count)
{
    __shared__ int scan[kCompactThreads];
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    const int na = device_count(count_a, capacity_a);
    const int nb = device_count(count_b, capacity_b);
    const int chunk = (na + threads - 1) / threads;
    const int begin = min(tid * chunk, na);
    const int end = min(begin + chunk, na);

    int local = 0;
    for (int i = begin; i < end; ++i)
        local += is_kept(i, best_b, d1, d2, best_a, nb, ratio, cross_check) ? 1 : 0;
    scan[tid] = local;
    __syncthreads();
    for (int offset = 1; offset < threads; offset <<= 1) {
        const int add = tid >= offset ? scan[tid - offset] : 0;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }

    int out = scan[tid] - local;
    for (int i = begin; i < end; ++i) {
        if (!is_kept(i, best_b, d1, d2, best_a, nb, ratio, cross_check)) continue;
        const Keypoint a = kps_a[i];
        const Keypoint b = kps_b[best_b[i]];
        points[out++] = PointMatch{a.x, a.y, b.x, b.y};
    }
    if (tid == threads - 1) *count = scan[tid];
}

void match_descriptors_cuda_impl(const Descriptor* desc_a, const Keypoint* kps_a, const int* count_a,
                                 const Descriptor* desc_b, const Keypoint* kps_b, const int* count_b,
                                 const StitchConfig& cfg, Stage4CudaWorkspace& work,
                                 cudaStream_t stream, int version)
{
    if (work.count.data == nullptr) throw std::invalid_argument("Stage 4 CUDA workspace is not initialized");
    if (!desc_a || !kps_a || !count_a || !desc_b || !kps_b || !count_b)
        throw std::invalid_argument("Null Stage 4 CUDA input");
    CHECK_CUDA_ERROR(cudaMemsetAsync(work.count.data, 0, sizeof(int), stream));
    const int cap_a = work.capacity_a, cap_b = work.capacity_b;
    if (cap_a == 0 || cap_b == 0) return;

    auto nearest = [&](const Descriptor* query, const int* query_count, int query_capacity,
                       const Descriptor* train, const int* train_count, int train_capacity,
                       int* best, int* d1, int* d2) {
        if (version == 2)
            nearest_two_tiled_kernel<<<blocks_for(query_capacity), kThreads, 0, stream>>>(
                query, query_count, query_capacity, train, train_count, train_capacity, best, d1, d2);
        else
            nearest_two_kernel<<<blocks_for(query_capacity), kThreads, 0, stream>>>(
                query, query_count, query_capacity, train, train_count, train_capacity, best, d1, d2);
        CHECK_LAST_CUDA_ERROR();
    };
    if (version == 4) {
        const long long warps = cap_a + (cfg.match_cross_check ? static_cast<long long>(cap_b) : 0);
        if (warps > INT_MAX) throw std::invalid_argument("Too many descriptors for Stage 4 CUDA V4");
        const int total = static_cast<int>(warps);
        nearest_two_warp_kernel_v4<<<(total - 1) / kWarpsPerBlockV4 + 1, kWarpsPerBlockV4 * 32, 0, stream>>>(
            desc_a, count_a, cap_a, desc_b, count_b, cap_b, total,
            work.best_b.data, work.d1_b.data, work.d2_b.data, work.best_a.data, work.d1_a.data, work.d2_a.data);
        CHECK_LAST_CUDA_ERROR();
    } else {
        if (cfg.match_cross_check)
            nearest(desc_b, count_b, cap_b, desc_a, count_a, cap_a, work.best_a.data, work.d1_a.data, work.d2_a.data);
        nearest(desc_a, count_a, cap_a, desc_b, count_b, cap_b, work.best_b.data, work.d1_b.data, work.d2_b.data);
    }
    compact_matches_kernel<<<1, kCompactThreads, 0, stream>>>(
        work.best_b.data, work.d1_b.data, work.d2_b.data, work.best_a.data, count_a, cap_a, count_b, cap_b,
        cfg.match_ratio, cfg.match_cross_check, kps_a, kps_b, work.points.data, work.count.data);
    CHECK_LAST_CUDA_ERROR();
}
} // namespace

void initialize_stage4_cuda(int capacity_a, int capacity_b, Stage4CudaWorkspace& work)
{
    if (capacity_a < 0 || capacity_b < 0) throw std::invalid_argument("Negative Stage 4 CUDA capacity");
    work.best_b.allocate(capacity_a);
    work.d1_b.allocate(capacity_a);
    work.d2_b.allocate(capacity_a);
    work.best_a.allocate(capacity_b);
    work.d1_a.allocate(capacity_b);
    work.d2_a.allocate(capacity_b);
    work.points.allocate(capacity_a);
    work.count.allocate(1);
    work.capacity_a = capacity_a;
    work.capacity_b = capacity_b;
}

void match_descriptors_cuda_v1(const Descriptor* desc_a, const Keypoint* kps_a, const int* count_a,
                               const Descriptor* desc_b, const Keypoint* kps_b, const int* count_b,
                               const StitchConfig& cfg, Stage4CudaWorkspace& work, cudaStream_t stream)
{
    match_descriptors_cuda_impl(desc_a, kps_a, count_a, desc_b, kps_b, count_b, cfg, work, stream, 1);
}

void match_descriptors_cuda_v2(const Descriptor* desc_a, const Keypoint* kps_a, const int* count_a,
                               const Descriptor* desc_b, const Keypoint* kps_b, const int* count_b,
                               const StitchConfig& cfg, Stage4CudaWorkspace& work, cudaStream_t stream)
{
    match_descriptors_cuda_impl(desc_a, kps_a, count_a, desc_b, kps_b, count_b, cfg, work, stream, 2);
}

void match_descriptors_cuda_v4(const Descriptor* desc_a, const Keypoint* kps_a, const int* count_a,
                               const Descriptor* desc_b, const Keypoint* kps_b, const int* count_b,
                               const StitchConfig& cfg, Stage4CudaWorkspace& work, cudaStream_t stream)
{
    match_descriptors_cuda_impl(desc_a, kps_a, count_a, desc_b, kps_b, count_b, cfg, work, stream, 4);
}
