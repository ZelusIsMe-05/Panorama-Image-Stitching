// ============================================================================
// stage4_matching.cu - CUDA V1/V2: Hamming + ratio test + cross-check
// ============================================================================
#include "stage4_matching.cuh"
#include "stitch_helpers.h"

#include <climits>
#include <stdexcept>

namespace {
constexpr int kThreads = 128;
constexpr int kTrainTile = 32;
int blocks_for(int n) { return n > 0 ? (n - 1) / kThreads + 1 : 0; }

__global__ void nearest_two_kernel(const Descriptor* query, int query_count,
                                   const Descriptor* train, int train_count,
                                   int* best_index, int* best_distance,
                                   int* second_distance)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= query_count) return;
    int best = -1, d1 = kNoDistance, d2 = kNoDistance;
    nearest_two(query[i], train, train_count, best, d1, d2);
    best_index[i] = best;
    best_distance[i] = d1;
    second_distance[i] = d2;
}

// V2: each block cooperatively loads a train tile once. Its query threads then
// reuse the shared descriptors, reducing repeated global-memory traffic.
__global__ void nearest_two_tiled_kernel(const Descriptor* query, int query_count,
                                         const Descriptor* train, int train_count,
                                         int* best_index, int* best_distance,
                                         int* second_distance)
{
    __shared__ Descriptor train_tile[kTrainTile];
    const int tid = threadIdx.x;
    const int query_index = blockIdx.x * blockDim.x + tid;
    const bool active = query_index < query_count;
    Descriptor q{};
    if (active) q = query[query_index];
    int best = -1, d1 = kNoDistance, d2 = kNoDistance;

    for (int base = 0; base < train_count; base += kTrainTile) {
        const int remaining = train_count - base;
        const int tile_count = remaining < kTrainTile ? remaining : kTrainTile;
        if (tid < tile_count) train_tile[tid] = train[base + tid];
        __syncthreads();

        if (active) {
            for (int k = 0; k < tile_count; ++k) {
                const int j = base + k;
                const int d = hamming_distance(q, train_tile[k]);
                if (d < d1) {
                    d2 = d1;
                    d1 = d;
                    best = j;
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

__global__ void filter_matches_kernel(const int* best_b, const int* d1,
                                      const int* d2, const int* nearest_a,
                                      int na, int nb, float ratio, bool cross_check,
                                      Match* candidates, uint8_t* keep)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= na) return;
    const int j = best_b[i];
    const bool valid = j >= 0 && j < nb && passes_ratio_test(d1[i], d2[i], ratio) &&
                       (!cross_check || nearest_a[j] == i);
    keep[i] = valid ? 1 : 0;
    candidates[i] = Match{i, j, d1[i]};
}
} // namespace

namespace {
void match_descriptors_cuda_impl(const std::vector<Descriptor>& desc_a,
                                 const std::vector<Descriptor>& desc_b,
                                 const StitchConfig& cfg,
                                 std::vector<Match>& matches,
                                 cudaStream_t stream,
                                 bool tiled)
{
    matches.clear();
    if (desc_a.size() > static_cast<size_t>(INT_MAX) || desc_b.size() > static_cast<size_t>(INT_MAX))
        throw std::length_error("Too many descriptors for CUDA matching");
    const int na = static_cast<int>(desc_a.size());
    const int nb = static_cast<int>(desc_b.size());
    if (na == 0 || nb == 0) return;

    DeviceBuffer<Descriptor> da, db;
    DeviceBuffer<int> best_b, d1_b, d2_b, nearest_a, d1_a, d2_a;
    DeviceBuffer<Match> candidates;
    DeviceBuffer<uint8_t> keep;
    da.allocate(na); db.allocate(nb);
    best_b.allocate(na); d1_b.allocate(na); d2_b.allocate(na);
    candidates.allocate(na); keep.allocate(na);
    if (cfg.match_cross_check) { nearest_a.allocate(nb); d1_a.allocate(nb); d2_a.allocate(nb); }
    CHECK_CUDA_ERROR(cudaMemcpyAsync(da.data, desc_a.data(), desc_a.size() * sizeof(Descriptor), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(db.data, desc_b.data(), desc_b.size() * sizeof(Descriptor), cudaMemcpyHostToDevice, stream));

    if (cfg.match_cross_check) {
        if (tiled)
            nearest_two_tiled_kernel<<<blocks_for(nb), kThreads, 0, stream>>>(db.data, nb, da.data, na,
                nearest_a.data, d1_a.data, d2_a.data);
        else
            nearest_two_kernel<<<blocks_for(nb), kThreads, 0, stream>>>(db.data, nb, da.data, na,
                nearest_a.data, d1_a.data, d2_a.data);
        CHECK_LAST_CUDA_ERROR();
    }
    if (tiled)
        nearest_two_tiled_kernel<<<blocks_for(na), kThreads, 0, stream>>>(da.data, na, db.data, nb,
            best_b.data, d1_b.data, d2_b.data);
    else
        nearest_two_kernel<<<blocks_for(na), kThreads, 0, stream>>>(da.data, na, db.data, nb,
            best_b.data, d1_b.data, d2_b.data);
    CHECK_LAST_CUDA_ERROR();
    filter_matches_kernel<<<blocks_for(na), kThreads, 0, stream>>>(best_b.data, d1_b.data,
        d2_b.data, cfg.match_cross_check ? nearest_a.data : nullptr,
        na, nb, cfg.match_ratio, cfg.match_cross_check, candidates.data, keep.data);
    CHECK_LAST_CUDA_ERROR();

    std::vector<Match> host_candidates(static_cast<size_t>(na));
    std::vector<uint8_t> host_keep(static_cast<size_t>(na));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(host_candidates.data(), candidates.data, na * sizeof(Match), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(host_keep.data(), keep.data, na * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    for (int i = 0; i < na; ++i) if (host_keep[i]) matches.push_back(host_candidates[i]);
}
} // namespace

void match_descriptors_cuda_v1(const std::vector<Descriptor>& desc_a,
                               const std::vector<Descriptor>& desc_b,
                               const StitchConfig& cfg,
                               std::vector<Match>& matches,
                               cudaStream_t stream)
{
    match_descriptors_cuda_impl(desc_a, desc_b, cfg, matches, stream, false);
}

void match_descriptors_cuda_v2(const std::vector<Descriptor>& desc_a,
                               const std::vector<Descriptor>& desc_b,
                               const StitchConfig& cfg,
                               std::vector<Match>& matches,
                               cudaStream_t stream)
{
    match_descriptors_cuda_impl(desc_a, desc_b, cfg, matches, stream, true);
}
