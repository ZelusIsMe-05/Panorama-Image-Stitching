// ============================================================================
// stage5_homography.cu - CUDA V1: parallel RANSAC + 4-point DLT
//
// One block per hypothesis: thread 0 draws the sample and solves the 4-point
// DLT, then all threads of the block count inliers over a strided part of the
// matches and a shared-memory tree reduction sums them. A one-block kernel
// then selects the hypothesis with V0's rules (first one reaching the stop
// count, else most inliers with the lowest index). Only the normalization
// transform and the least-squares refinement run on the host (V0 code).
// ============================================================================
#include "stage5_homography.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
constexpr int kThreads = 128;
constexpr int kHypothesisThreads = 128;   // threads counting inliers of one hypothesis (power of two)
constexpr int kSelectThreads = 1024;      // one block selects among all hypotheses (power of two)
constexpr int kMaxSampleAttempts = 8;     // same as V0
constexpr float kCollinearEps = 1e-3f;    // same as V0
int blocks_for(int n) { return n > 0 ? (n - 1) / kThreads + 1 : 0; }

__device__ void denormalize_h(const float* hn, const float* ta, const float* tb, float* h)
{
    const float s = ta[0];
    const float ta_inv[9] = {1.0f / s, 0, -ta[2] / s, 0, 1.0f / s, -ta[5] / s, 0, 0, 1};
    float tmp[9];
    mat3_mul(hn, tb, tmp);
    mat3_mul(ta_inv, tmp, h);
    if (fabsf(h[8]) > 1e-12f) {
        const float inv = 1.0f / h[8];
        for (int i = 0; i < 9; ++i) h[i] *= inv;
    }
}

// x' = s x + t with V0's float operations (a multiply, then an add; no fused multiply-add).
__global__ void normalize_points_kernel(const PointMatch* in, int n, const float* transforms, PointMatch* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* ta = transforms;
    const float* tb = transforms + 9;
    const PointMatch p = in[i];
    out[i] = PointMatch{__fadd_rn(__fmul_rn(ta[0], p.ax), ta[2]), __fadd_rn(__fmul_rn(ta[4], p.ay), ta[5]),
                        __fadd_rn(__fmul_rn(tb[0], p.bx), tb[2]), __fadd_rn(__fmul_rn(tb[4], p.by), tb[5])};
}

__global__ void evaluate_hypotheses_kernel(const PointMatch* normalized, const PointMatch* original, int n,
                                           const float* transforms, uint32_t seed, float threshold_sq,
                                           float* hypotheses, int* counts)
{
    __shared__ float h[9];
    __shared__ int solved;
    __shared__ int partial[kHypothesisThreads];
    const int it = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid == 0) {
        float best_h[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        bool ok = false;
        for (int attempt = 0; attempt < kMaxSampleAttempts && !ok; ++attempt) {
            int idx[4];
            ransac_sample(seed, it, attempt, n, idx);
            float bx[4], by[4], ax[4], ay[4];
            for (int k = 0; k < 4; ++k) {
                bx[k] = normalized[idx[k]].bx; by[k] = normalized[idx[k]].by;
                ax[k] = normalized[idx[k]].ax; ay[k] = normalized[idx[k]].ay;
            }
            float hn[9];
            ok = non_degenerate4(bx, by, kCollinearEps) && non_degenerate4(ax, ay, kCollinearEps) &&
                 homography_from_4(bx, by, ax, ay, hn);
            if (ok) denormalize_h(hn, transforms, transforms + 9, best_h);
        }
        for (int j = 0; j < 9; ++j) h[j] = best_h[j];
        solved = ok ? 1 : 0;
    }
    __syncthreads();

    int local = 0;
    if (solved)
        for (int j = tid; j < n; j += blockDim.x) local += is_inlier(h, original[j], threshold_sq) ? 1 : 0;
    partial[tid] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        for (int j = 0; j < 9; ++j) hypotheses[static_cast<size_t>(it) * 9 + j] = h[j];
        counts[it] = solved ? partial[0] : -1;
    }
}

// V0 scans the hypotheses in order, keeps a strictly larger count and stops at
// the first one with count >= stop_count. Equivalently: that first index if it
// exists (every earlier count is below it), else the largest count with the
// lowest index. Both are reductions over the hypotheses.
__global__ void select_hypothesis_kernel(const int* counts, int iterations, int stop_count,
                                         const float* hypotheses, int* best, float* best_h)
{
    __shared__ int first_stop[kSelectThreads];
    __shared__ int top_count[kSelectThreads];
    __shared__ int top_index[kSelectThreads];
    const int tid = threadIdx.x;
    int stop = INT_MAX, bc = -1, bi = -1;
    for (int it = tid; it < iterations; it += blockDim.x) {
        const int c = counts[it];
        if (c < 0) continue;                     // no valid sample: V0 skips it
        if (c >= stop_count && it < stop) stop = it;
        if (c > bc) { bc = c; bi = it; }         // it increases, so ties keep the lowest index
    }
    first_stop[tid] = stop;
    top_count[tid] = bc;
    top_index[tid] = bi;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            first_stop[tid] = min(first_stop[tid], first_stop[tid + stride]);
            const int oc = top_count[tid + stride], oi = top_index[tid + stride];
            if (oc > top_count[tid] || (oc == top_count[tid] && oi < top_index[tid])) {
                top_count[tid] = oc;
                top_index[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int index = top_index[0], count = top_count[0], evaluated = iterations;
        if (first_stop[0] != INT_MAX) {
            index = first_stop[0];
            count = counts[index];
            evaluated = index + 1;
        }
        best[0] = index;
        best[1] = count;
        best[2] = evaluated;
        for (int j = 0; j < 9; ++j)
            best_h[j] = index >= 0 ? hypotheses[static_cast<size_t>(index) * 9 + j] : (j % 4 == 0 ? 1.0f : 0.0f);
    }
}
} // namespace

void initialize_stage5_cuda(int capacity, const StitchConfig& cfg, Stage5CudaWorkspace& work)
{
    if (capacity < 0) throw std::invalid_argument("Negative Stage 5 CUDA capacity");
    const int iterations = std::max(cfg.ransac_iterations, 1);
    work.normalized.allocate(capacity);
    work.transforms.allocate(18);
    work.hypotheses.allocate(static_cast<size_t>(iterations) * 9);
    work.counts.allocate(iterations);
    work.best.allocate(3);
    work.best_h.allocate(9);
    work.capacity = capacity;
    work.iterations = iterations;
}

RansacResult estimate_homography_cuda_v1(const PointMatch* matches, const int* count,
                                         const StitchConfig& cfg, Stage5CudaWorkspace& work,
                                         Homography& h, int& num_matches, cudaStream_t stream)
{
    RansacResult result;
    h = Homography{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    num_matches = 0;
    if (work.best.data == nullptr) throw std::invalid_argument("Stage 5 CUDA workspace is not initialized");
    if (work.iterations != std::max(cfg.ransac_iterations, 1))
        throw std::invalid_argument("Reinitialize Stage 5 CUDA workspace after ransac_iterations changes");
    if (matches == nullptr || count == nullptr) throw std::invalid_argument("Null Stage 5 CUDA input");

    int n = 0;
    CHECK_CUDA_ERROR(cudaMemcpyAsync(&n, count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    n = std::min(n, work.capacity);
    num_matches = n;
    if (n < 4) return result;

    // The matches are also needed on the host for V0's normalization and refinement.
    std::vector<PointMatch> host_matches(static_cast<size_t>(n));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(host_matches.data(), matches, n * sizeof(PointMatch),
                                     cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    std::vector<float> ax(n), ay(n), bx(n), by(n);
    for (int i = 0; i < n; ++i) {
        ax[i] = host_matches[i].ax; ay[i] = host_matches[i].ay;
        bx[i] = host_matches[i].bx; by[i] = host_matches[i].by;
    }
    float transforms[18];
    normalization_transform(ax, ay, transforms);
    normalization_transform(bx, by, transforms + 9);

    const float tau_sq = cfg.ransac_threshold * cfg.ransac_threshold;
    const int stop_count = cfg.ransac_stop_ratio > 0.0f
        ? static_cast<int>(std::ceil(cfg.ransac_stop_ratio * static_cast<float>(n))) : n + 1;
    CHECK_CUDA_ERROR(cudaMemcpyAsync(work.transforms.data, transforms, sizeof(transforms),
                                     cudaMemcpyHostToDevice, stream));
    normalize_points_kernel<<<blocks_for(n), kThreads, 0, stream>>>(matches, n, work.transforms.data,
                                                                     work.normalized.data);
    CHECK_LAST_CUDA_ERROR();
    evaluate_hypotheses_kernel<<<work.iterations, kHypothesisThreads, 0, stream>>>(
        work.normalized.data, matches, n, work.transforms.data, cfg.ransac_seed, tau_sq,
        work.hypotheses.data, work.counts.data);
    CHECK_LAST_CUDA_ERROR();
    select_hypothesis_kernel<<<1, kSelectThreads, 0, stream>>>(
        work.counts.data, work.iterations, stop_count, work.hypotheses.data, work.best.data, work.best_h.data);
    CHECK_LAST_CUDA_ERROR();

    int best[3];
    Homography best_h;
    CHECK_CUDA_ERROR(cudaMemcpyAsync(best, work.best.data, sizeof(best), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(best_h.m, work.best_h.data, sizeof(best_h.m), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    result.iterations = best[2];
    const int best_count = best[1];
    if (best_count < 4) return result;

    // Least-squares refinement on the inliers, as in V0.
    std::vector<PointMatch> inliers;
    for (const PointMatch& p : host_matches)
        if (is_inlier(best_h.m, p, tau_sq)) inliers.push_back(p);
    h = best_h;
    int final_count = best_count;
    Homography refined;
    if (fit_homography_least_squares(inliers, refined)) {
        const int refined_count = count_inliers(refined.m, host_matches, cfg.ransac_threshold);
        if (refined_count >= best_count) { h = refined; final_count = refined_count; }
    }
    result.success = true;
    result.num_inliers = final_count;
    return result;
}
