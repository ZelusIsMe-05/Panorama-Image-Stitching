// ============================================================================
// stage5_homography.cu - CUDA V1: parallel RANSAC + 4-point DLT
// ============================================================================
#include "stage5_homography.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

namespace {
constexpr int kThreads = 128;
constexpr int kMaxSampleAttempts = 8;
constexpr float kCollinearEps = 1e-3f;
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

__global__ void evaluate_hypotheses_kernel(const PointMatch* normalized,
                                           const PointMatch* original, int n,
                                           const float* ta, const float* tb,
                                           uint32_t seed, float threshold_sq,
                                           int iterations, float* hypotheses,
                                           int* counts, uint8_t* valid_flags)
{
    const int it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= iterations) return;
    bool solved = false;
    float best_h[9] = {1,0,0,0,1,0,0,0,1};
    for (int attempt = 0; attempt < kMaxSampleAttempts && !solved; ++attempt) {
        int idx[4];
        ransac_sample(seed, it, attempt, n, idx);
        float bx[4], by[4], ax[4], ay[4];
        for (int k = 0; k < 4; ++k) {
            bx[k] = normalized[idx[k]].bx; by[k] = normalized[idx[k]].by;
            ax[k] = normalized[idx[k]].ax; ay[k] = normalized[idx[k]].ay;
        }
        float hn[9];
        solved = non_degenerate4(bx, by, kCollinearEps) &&
                 non_degenerate4(ax, ay, kCollinearEps) &&
                 homography_from_4(bx, by, ax, ay, hn);
        if (solved) denormalize_h(hn, ta, tb, best_h);
    }
    const int slot = it * 9;
    for (int j = 0; j < 9; ++j) hypotheses[slot + j] = best_h[j];
    valid_flags[it] = solved ? 1 : 0;
    int inliers = 0;
    if (solved)
        for (int j = 0; j < n; ++j) inliers += is_inlier(best_h, original[j], threshold_sq) ? 1 : 0;
    counts[it] = inliers;
}

} // namespace

RansacResult estimate_homography_cuda_v1(const std::vector<PointMatch>& matches,
                                         const StitchConfig& cfg,
                                         Homography& h,
                                         std::vector<uint8_t>* inlier_mask,
                                         cudaStream_t stream)
{
    RansacResult result;
    h = Homography{{1,0,0,0,1,0,0,0,1}};
    if (matches.size() > static_cast<size_t>(INT_MAX))
        throw std::length_error("Too many matches for CUDA RANSAC");
    const int n = static_cast<int>(matches.size());
    if (inlier_mask) inlier_mask->assign(matches.size(), 0);
    if (n < 4) return result;
    const int iterations = std::max(cfg.ransac_iterations, 1);

    std::vector<float> ax(n), ay(n), bx(n), by(n), ta(9), tb(9);
    for (int i = 0; i < n; ++i) {
        ax[i] = matches[i].ax; ay[i] = matches[i].ay;
        bx[i] = matches[i].bx; by[i] = matches[i].by;
    }
    normalization_transform(ax, ay, ta.data());
    normalization_transform(bx, by, tb.data());
    std::vector<PointMatch> normalized(matches);
    for (int i = 0; i < n; ++i) {
        normalized[i].ax = ta[0] * matches[i].ax + ta[2];
        normalized[i].ay = ta[4] * matches[i].ay + ta[5];
        normalized[i].bx = tb[0] * matches[i].bx + tb[2];
        normalized[i].by = tb[4] * matches[i].by + tb[5];
    }

    DeviceBuffer<PointMatch> d_normalized, d_original;
    DeviceBuffer<float> d_ta, d_tb, d_hypotheses;
    DeviceBuffer<int> d_counts;
    DeviceBuffer<uint8_t> d_valid;
    d_normalized.allocate(n); d_original.allocate(n); d_ta.allocate(9); d_tb.allocate(9);
    d_hypotheses.allocate(static_cast<size_t>(iterations) * 9);
    d_counts.allocate(iterations); d_valid.allocate(iterations);
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_normalized.data, normalized.data(), n * sizeof(PointMatch), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_original.data, matches.data(), n * sizeof(PointMatch), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_ta.data, ta.data(), 9 * sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_tb.data, tb.data(), 9 * sizeof(float), cudaMemcpyHostToDevice, stream));
    evaluate_hypotheses_kernel<<<blocks_for(iterations), kThreads, 0, stream>>>(
        d_normalized.data, d_original.data, n, d_ta.data, d_tb.data, cfg.ransac_seed,
        cfg.ransac_threshold * cfg.ransac_threshold, iterations,
        d_hypotheses.data, d_counts.data, d_valid.data);
    CHECK_LAST_CUDA_ERROR();

    std::vector<float> hypotheses(static_cast<size_t>(iterations) * 9);
    std::vector<int> counts(iterations);
    std::vector<uint8_t> valid(iterations);
    CHECK_CUDA_ERROR(cudaMemcpyAsync(hypotheses.data(), d_hypotheses.data, hypotheses.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(counts.data(), d_counts.data, counts.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(valid.data(), d_valid.data, valid.size(), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));

    const int stop_count = cfg.ransac_stop_ratio > 0.0f
        ? static_cast<int>(std::ceil(cfg.ransac_stop_ratio * static_cast<float>(n))) : n + 1;
    int best_count = -1;
    Homography best{{1,0,0,0,1,0,0,0,1}};
    for (int it = 0; it < iterations; ++it) {
        result.iterations = it + 1;
        if (valid[it] && counts[it] > best_count) {
            best_count = counts[it];
            for (int j = 0; j < 9; ++j) best.m[j] = hypotheses[static_cast<size_t>(it) * 9 + j];
        }
        if (valid[it] && counts[it] >= stop_count) break;
    }
    if (best_count < 4) return result;

    std::vector<PointMatch> inliers;
    for (const PointMatch& p : matches) if (is_inlier(best.m, p, cfg.ransac_threshold * cfg.ransac_threshold)) inliers.push_back(p);
    h = best;
    int final_count = best_count;
    Homography refined;
    if (fit_homography_least_squares(inliers, refined)) {
        const int refined_count = count_inliers(refined.m, matches, cfg.ransac_threshold);
        if (refined_count >= best_count) { h = refined; final_count = refined_count; }
    }
    if (inlier_mask)
        for (int i = 0; i < n; ++i)
            (*inlier_mask)[i] = is_inlier(h.m, matches[i], cfg.ransac_threshold * cfg.ransac_threshold) ? 1 : 0;
    result.success = true;
    result.num_inliers = final_count;
    return result;
}
