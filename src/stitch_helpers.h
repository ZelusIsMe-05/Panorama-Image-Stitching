// ============================================================================
// stitch_helpers.h - Shared CPU/CUDA mathematics, without stage entry points
//
// Authors : Dang Le Duc Thinh (23120360), Tran Nguyen Tri Thanh (23120356),
//           Truong Thanh Thuan (23120366), Nguyen Dang Pha (23120315).
// Update  : helpers extracted without arithmetic changes, with Codex assistance.
// Sources : original project stage headers and Gaussian-weight implementation;
//           algorithm references retained beside each stage below.
// ============================================================================
#ifndef STITCH_HELPERS_H
#define STITCH_HELPERS_H

#include "common.h"

// ============================================================================
// stage1_preprocess
// Author  : Dang Le Duc Thinh (23120360)
// Sources : BT.601 luma weights and separable Gaussian filter (standard
//           formulas). No external code.

// ============================================================================
// ----------------------------------------------------------------------------
// Per-pixel building blocks (shared with the CUDA kernels)
// ----------------------------------------------------------------------------

/** BT.601 luma: Gray = 0.299 R + 0.587 G + 0.114 B, in [0, 255]. */
HOST_DEVICE inline float rgb_to_gray(uint8_t r, uint8_t g, uint8_t b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

/**
 * Horizontal pass at (x, y): sum over i in [-r, r] of kernel[i + r] * src(x + i, y),
 * with replicated borders. kernel has 2r + 1 taps.
 */
HOST_DEVICE inline float convolve_row_at(const float* src, int width, int x, int y,
                                         const float* kernel, int radius) {
    const float* row = src + static_cast<size_t>(y) * width;
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i)
        sum += kernel[i + radius] * row[clamp_index(x + i, width)];
    return sum;
}

/** Vertical pass at (x, y): sum over i in [-r, r] of kernel[i + r] * src(x, y + i). */
HOST_DEVICE inline float convolve_col_at(const float* src, int width, int height, int x, int y,
                                         const float* kernel, int radius) {
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i)
        sum += kernel[i + radius] * src[static_cast<size_t>(clamp_index(y + i, height)) * width + x];
    return sum;
}

// Host-only coefficient preparation, used by CPU and CUDA host setup.
inline std::vector<float> make_gaussian_weights(float sigma, int radius) {
    if (sigma <= 0.0f) radius = 0;
    radius = std::max(radius, 0);
    std::vector<float> kernel(2 * radius + 1, 1.0f);
    if (radius == 0) return kernel;

    // Weights in double, normalized to sum 1 so the blur preserves brightness.
    std::vector<double> weights(kernel.size());
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        weights[i + radius] = std::exp(-static_cast<double>(i) * i / (2.0 * sigma * sigma));
        sum += weights[i + radius];
    }
    for (size_t i = 0; i < kernel.size(); ++i)
        kernel[i] = static_cast<float>(weights[i] / sum);
    return kernel;
}

// ============================================================================
// stage2_keypoints
// Author  : Tran Nguyen Tri Thanh (23120356)
// Sources : algorithm of C. Harris, M. Stephens, "A combined corner and edge
//           detector", Alvey Vision Conference 1988, implemented from scratch
//           (no external code).

// ============================================================================
// ----------------------------------------------------------------------------
// Per-pixel / per-keypoint building blocks (shared with the CUDA kernels)
// ----------------------------------------------------------------------------

/** 3x3 Sobel gradients at (x, y) with replicated borders, scaled by 1/8 (intensity per pixel). */
HOST_DEVICE inline void sobel_at(const float* img, int width, int height, int x, int y,
                                 float& gx, float& gy) {
    const int xl = clamp_index(x - 1, width), xr = clamp_index(x + 1, width);
    const float* up = img + static_cast<size_t>(clamp_index(y - 1, height)) * width;
    const float* mid = img + static_cast<size_t>(y) * width;
    const float* down = img + static_cast<size_t>(clamp_index(y + 1, height)) * width;
    gx = 0.125f * ((up[xr] + 2.0f * mid[xr] + down[xr]) - (up[xl] + 2.0f * mid[xl] + down[xl]));
    gy = 0.125f * ((down[xl] + 2.0f * down[x] + down[xr]) - (up[xl] + 2.0f * up[x] + up[xr]));
}

/** Harris response R = det(M) - k * trace(M)^2 of the tensor M = [[sxx, sxy], [sxy, syy]]. */
HOST_DEVICE inline float harris_response(float sxx, float syy, float sxy, float k) {
    const float det = sxx * syy - sxy * sxy;
    const float trace = sxx + syy;
    return det - k * trace * trace;
}

/**
 * Non-maximum suppression test: true if map(x, y) is the maximum of its
 * (2r+1) x (2r+1) window (r = 1 for the 3x3 NMS). Equal values are resolved by
 * raster order (the earlier pixel wins), so the result does not depend on the
 * visiting order.
 */
HOST_DEVICE inline bool is_local_max(const float* map, int width, int height, int x, int y,
                                     int radius) {
    const float v = map[static_cast<size_t>(y) * width + x];
    const int y0 = y - radius < 0 ? 0 : y - radius;
    const int y1 = y + radius >= height ? height - 1 : y + radius;
    const int x0 = x - radius < 0 ? 0 : x - radius;
    const int x1 = x + radius >= width ? width - 1 : x + radius;
    for (int yy = y0; yy <= y1; ++yy) {
        const float* row = map + static_cast<size_t>(yy) * width;
        for (int xx = x0; xx <= x1; ++xx) {
            const float u = row[xx];
            if (u > v || (u == v && (yy < y || (yy == y && xx < x)))) return false;
        }
    }
    return true;
}

/** Ranking used by the Top-K: higher score first, ties by row then column. */
HOST_DEVICE inline bool keypoint_better(const Keypoint& a, const Keypoint& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.y != b.y) return a.y < b.y;
    return a.x < b.x;
}

// ============================================================================
// stage3_orb
// Author  : Truong Thanh Thuan (23120366)
// Sources : E. Rublee, V. Rabaud, K. Konolige, G. Bradski, "ORB: An Efficient
//           Alternative to SIFT or SURF", ICCV 2011 (intensity centroid,
//           steered BRIEF), implemented from scratch (no external code).

// ============================================================================
constexpr int kOrbBits = 256;  // descriptor length (Descriptor = 8 x 32 bits)

// ----------------------------------------------------------------------------
// Per-keypoint helpers
// ----------------------------------------------------------------------------

/** Gray value at (x, y), border pixels repeated. */
HOST_DEVICE inline float gray_at(const float* img, int width, int height, int x, int y) {
    return img[static_cast<size_t>(clamp_index(y, height)) * width + clamp_index(x, width)];
}

/** Orientation theta = atan2(m01, m10), moments taken over the disc of radius r around (cx, cy). */
HOST_DEVICE inline float ic_angle(const float* img, int width, int height, int cx, int cy, int radius) {
    float m10 = 0.0f, m01 = 0.0f;
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy > radius * radius) continue;
            const float v = gray_at(img, width, height, cx + dx, cy + dy);
            m10 += static_cast<float>(dx) * v;
            m01 += static_cast<float>(dy) * v;
        }
    return atan2f(m01, m10);
}

/** Index of the pattern rotation closest to theta (radians), in [0, num_bins). */
HOST_DEVICE inline int angle_bin(float theta, int num_bins) {
    const float step = 6.28318530718f / static_cast<float>(num_bins);
    int bin = static_cast<int>(floorf(theta / step + 0.5f)) % num_bins;
    return bin < 0 ? bin + num_bins : bin;
}

/**
 * Bit i of desc is I(p1) < I(p2) for test pair i. pattern holds the 256 pairs
 * of one rotation as (x1, y1, x2, y2) offsets from (cx, cy).
 */
HOST_DEVICE inline void orb_descriptor_at(const float* img, int width, int height, int cx, int cy,
                                          const int8_t* pattern, Descriptor& desc) {
    for (int word = 0; word < kOrbBits / 32; ++word) {
        uint32_t bits = 0;
        for (int b = 0; b < 32; ++b) {
            const int8_t* p = pattern + 4 * (word * 32 + b);
            const float i1 = gray_at(img, width, height, cx + p[0], cy + p[1]);
            const float i2 = gray_at(img, width, height, cx + p[2], cy + p[3]);
            bits |= (i1 < i2 ? 1u : 0u) << b;
        }
        desc.bits[word] = bits;
    }
}

// ============================================================================
// stage4_matching
// Author  : Truong Thanh Thuan (23120366)
// Sources : ratio test of D. G. Lowe, "Distinctive Image Features from
//           Scale-Invariant Keypoints", IJCV 2004, applied to Hamming
//           distances; implemented from scratch (no external code).

// ============================================================================
// ----------------------------------------------------------------------------
// Per-descriptor helpers
// ----------------------------------------------------------------------------

/** Number of 1 bits in v (__popc on the GPU). */
HOST_DEVICE inline int popcount32(uint32_t v) {
#if defined(__CUDA_ARCH__)
    return __popc(v);
#else
    v = v - ((v >> 1) & 0x55555555u);                  // 2-bit sums
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);  // 4-bit sums
    v = (v + (v >> 4)) & 0x0F0F0F0Fu;                  // 8-bit sums
    return static_cast<int>((v * 0x01010101u) >> 24);  // add the 4 bytes
#endif
}

/** Hamming distance between two 256-bit descriptors, in [0, 256]. */
HOST_DEVICE inline int hamming_distance(const Descriptor& a, const Descriptor& b) {
    int d = 0;
    for (int w = 0; w < 8; ++w) d += popcount32(a.bits[w] ^ b.bits[w]);
    return d;
}

constexpr int kNoDistance = 257;  // above any Hamming distance

/**
 * Nearest and second nearest descriptor of query in set[0, n): best_idx is the
 * nearest (lowest index on ties, -1 if n == 0), d1 its distance, d2 the second
 * smallest distance (kNoDistance if n < 2).
 */
HOST_DEVICE inline void nearest_two(const Descriptor& query, const Descriptor* set, int n,
                                    int& best_idx, int& d1, int& d2) {
    best_idx = -1;
    d1 = kNoDistance;
    d2 = kNoDistance;
    for (int j = 0; j < n; ++j) {
        const int d = hamming_distance(query, set[j]);
        if (d < d1) {
            d2 = d1;
            d1 = d;
            best_idx = j;
        } else if (d < d2) {
            d2 = d;
        }
    }
}

/** Lowe ratio test d1 / d2 < rho without a division; always fails when d2 = 0. */
HOST_DEVICE inline bool passes_ratio_test(int d1, int d2, float rho) {
    return static_cast<float>(d1) < rho * static_cast<float>(d2);
}

// ============================================================================
// stage5_homography
// Author  : Nguyen Dang Pha (23120315)
// Sources : M. A. Fischler, R. C. Bolles, "Random Sample Consensus", CACM
//           1981; R. I. Hartley, "In Defense of the Eight-Point Algorithm",
//           TPAMI 1997 (point normalization). Implemented from scratch
//           (no external code).

// ============================================================================
// ----------------------------------------------------------------------------
// Per-hypothesis / per-match building blocks (shared with the CUDA kernels)
// ----------------------------------------------------------------------------

/**
 * Draws 4 distinct indices in [0, n) for (hypothesis, attempt), n >= 4.
 * Choice k picks among the n - k unused indices, so no rejection loop is needed.
 */
HOST_DEVICE inline void ransac_sample(uint32_t seed, int hypothesis, int attempt, int n, int idx[4]) {
    uint32_t state = pcg_hash(seed ^ pcg_hash(static_cast<uint32_t>(hypothesis) * 16u +
                                              static_cast<uint32_t>(attempt)));
    int sorted[4];
    for (int k = 0; k < 4; ++k) {
        state = pcg_hash(state);
        int c = static_cast<int>(state % static_cast<uint32_t>(n - k));
        // Skip over the indices already taken (kept sorted ascending).
        int pos = 0;
        while (pos < k && c >= sorted[pos]) {
            ++c;
            ++pos;
        }
        for (int j = k; j > pos; --j) sorted[j] = sorted[j - 1];
        sorted[pos] = c;
        idx[k] = c;
    }
}

/** Twice the signed area of triangle (p, q, r); near 0 means collinear. */
HOST_DEVICE inline float cross3(float px, float py, float qx, float qy, float rx, float ry) {
    return (qx - px) * (ry - py) - (qy - py) * (rx - px);
}

/** True if no 3 of the 4 points (x[i], y[i]) are (nearly) collinear. */
HOST_DEVICE inline bool non_degenerate4(const float* x, const float* y, float eps) {
    const int tri[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
    for (int t = 0; t < 4; ++t) {
        const float a = cross3(x[tri[t][0]], y[tri[t][0]], x[tri[t][1]], y[tri[t][1]],
                               x[tri[t][2]], y[tri[t][2]]);
        if ((a < 0 ? -a : a) < eps) return false;
    }
    return true;
}

/**
 * Solves the N x N system stored as an augmented matrix a[N][N+1] by Gaussian
 * elimination with partial pivoting. Returns false if a pivot is ~0 (singular).
 */
template <typename T, int N>
HOST_DEVICE inline bool solve_linear_system(T (&a)[N][N + 1], T (&x)[N]) {
    for (int col = 0; col < N; ++col) {
        int pivot = col;
        T best = a[col][col] < 0 ? -a[col][col] : a[col][col];
        for (int r = col + 1; r < N; ++r) {
            const T v = a[r][col] < 0 ? -a[r][col] : a[r][col];
            if (v > best) { best = v; pivot = r; }
        }
        if (best < static_cast<T>(1e-12)) return false;
        if (pivot != col)
            for (int c = col; c <= N; ++c) { const T t = a[col][c]; a[col][c] = a[pivot][c]; a[pivot][c] = t; }
        for (int r = col + 1; r < N; ++r) {
            const T f = a[r][col] / a[col][col];
            for (int c = col; c <= N; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = N - 1; r >= 0; --r) {
        T s = a[r][N];
        for (int c = r + 1; c < N; ++c) s -= a[r][c] * x[c];
        x[r] = s / a[r][r];
    }
    return true;
}

/**
 * The two DLT rows of one correspondence (x, y) -> (u, v) with h33 = 1:
 *   [x y 1 0 0 0 -ux -uy] h = u,   [0 0 0 x y 1 -vx -vy] h = v
 */
template <typename T>
HOST_DEVICE inline void dlt_rows(T x, T y, T u, T v, T r0[9], T r1[9]) {
    r0[0] = x; r0[1] = y; r0[2] = 1; r0[3] = 0; r0[4] = 0; r0[5] = 0; r0[6] = -u * x; r0[7] = -u * y; r0[8] = u;
    r1[0] = 0; r1[1] = 0; r1[2] = 0; r1[3] = x; r1[4] = y; r1[5] = 1; r1[6] = -v * x; r1[7] = -v * y; r1[8] = v;
}

/** Exact homography through 4 correspondences (x[i], y[i]) -> (u[i], v[i]); false if degenerate. */
HOST_DEVICE inline bool homography_from_4(const float* x, const float* y, const float* u, const float* v,
                                          float h[9]) {
    float a[8][9];
    for (int i = 0; i < 4; ++i) dlt_rows(x[i], y[i], u[i], v[i], a[2 * i], a[2 * i + 1]);
    float sol[8];
    if (!solve_linear_system(a, sol)) return false;
    for (int i = 0; i < 8; ++i) h[i] = sol[i];
    h[8] = 1.0f;
    return true;
}

/** c = a * b for row-major 3x3 matrices. */
HOST_DEVICE inline void mat3_mul(const float* a, const float* b, float* c) {
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col)
            c[r * 3 + col] = a[r * 3] * b[col] + a[r * 3 + 1] * b[3 + col] + a[r * 3 + 2] * b[6 + col];
}

/** Applies h to (x, y). Returns false if the point maps to infinity or behind the camera (w <= 0). */
HOST_DEVICE inline bool project_point(const float* h, float x, float y, float& u, float& v) {
    const float w = h[6] * x + h[7] * y + h[8];
    if (!(w > 1e-8f)) return false;
    u = (h[0] * x + h[1] * y + h[2]) / w;
    v = (h[3] * x + h[4] * y + h[5]) / w;
    return true;
}

/** Inlier test of one match: reprojection error |H(b) - a| < tau (compared squared). */
HOST_DEVICE inline bool is_inlier(const float* h, const PointMatch& m, float tau_sq) {
    float u, v;
    if (!project_point(h, m.bx, m.by, u, v)) return false;
    const float du = u - m.ax, dv = v - m.ay;
    return du * du + dv * dv < tau_sq;
}

// ============================================================================
// stage6_warp_blend
// Author  : Nguyen Dang Pha (23120315)
// Sources : M. Brown, D. G. Lowe, IJCV 2007 (cylindrical projection, see
//           below). Implemented from scratch (no external code).

// ============================================================================
// ----------------------------------------------------------------------------
// Per-pixel building blocks (shared with the CUDA kernels)
// ----------------------------------------------------------------------------

/** Channel c (0..2) of pixel (x, y); 1- and 2-channel images are replicated to RGB. */
HOST_DEVICE inline float fetch_channel(const uint8_t* img, int width, int channels, int x, int y, int c) {
    const int ch = channels >= 3 ? c : 0;
    return static_cast<float>(img[(static_cast<size_t>(y) * width + x) * channels + ch]);
}

/**
 * Bilinear interpolation of channel c at real coordinates (u, v), which must lie in
 * [0, width - 1] x [0, height - 1]:
 *   I = (1-du)(1-dv) I00 + du (1-dv) I10 + (1-du) dv I01 + du dv I11
 */
HOST_DEVICE inline float bilinear_sample(const uint8_t* img, int width, int height, int channels,
                                         float u, float v, int c) {
    int u0 = static_cast<int>(u), v0 = static_cast<int>(v);  // floor, since u, v >= 0
    if (u0 > width - 1) u0 = width - 1;
    if (v0 > height - 1) v0 = height - 1;
    const int u1 = u0 + 1 < width ? u0 + 1 : u0;
    const int v1 = v0 + 1 < height ? v0 + 1 : v0;
    const float du = u - static_cast<float>(u0), dv = v - static_cast<float>(v0);
    return (1.0f - du) * (1.0f - dv) * fetch_channel(img, width, channels, u0, v0, c) +
           du * (1.0f - dv) * fetch_channel(img, width, channels, u1, v0, c) +
           (1.0f - du) * dv * fetch_channel(img, width, channels, u0, v1, c) +
           du * dv * fetch_channel(img, width, channels, u1, v1, c);
}

/**
 * Feathering weight: Euclidean distance from (u, v) to the nearest border of
 * its own width x height image, whose pixels cover [-0.5, size - 0.5]. Always
 * > 0 inside the image, so a pixel covered by one image keeps its own color.
 */
HOST_DEVICE inline float border_distance(float u, float v, int width, int height) {
    float d = u + 0.5f;
    const float right = static_cast<float>(width) - 0.5f - u;
    const float top = v + 0.5f;
    const float bottom = static_cast<float>(height) - 0.5f - v;
    if (right < d) d = right;
    if (top < d) d = top;
    if (bottom < d) d = bottom;
    return d;
}

/**
 * Maps output pixel (x, y) to the cylinder and back to image A and image B.
 * Cylinder coordinates in pixels: x_cyl = f * theta, y_cyl = f * h.
 * Pixel (x, y) has x_cyl = x + origin_x, y_cyl = y + origin_y.
 */
struct CylinderView {
    float focal;     // f in pixels (same for A and B, one camera)
    float cx, cy;    // principal point of A (image center)
    float origin_x;  // cylinder coordinates of output pixel (0, 0)
    float origin_y;
    float basis[9];  // rows e_x, e_y (cylinder axis), e_z of the cylinder frame, in A's camera frame
};

/**
 * Viewing direction of output pixel (x, y): r = sin theta e_x + h e_y + cos theta e_z
 * (A's camera frame). Its point on A's image plane in homogeneous coordinates is
 * K r = (f r_x + cx r_z, f r_y + cy r_z, r_z). A sees the pixel at (xa, ya) when
 * r_z > 0; B sees it at (u, v) = H^-1 (K r). A weight is 0 when the image does
 * not cover the pixel, else its feathering weight.
 */
HOST_DEVICE inline void cylinder_sources(const CylinderView& view, const float* h_inv, int x, int y,
                                         int wa, int ha, int wb, int hb,
                                         float& xa, float& ya, float& weight_a,
                                         float& u, float& v, float& weight_b) {
    const float theta = (static_cast<float>(x) + view.origin_x) / view.focal;
    const float h = (static_cast<float>(y) + view.origin_y) / view.focal;
    const float s = sinf(theta), c = cosf(theta);
    const float* e = view.basis;
    const float rx = s * e[0] + h * e[3] + c * e[6];
    const float ry = s * e[1] + h * e[4] + c * e[7];
    const float rz = s * e[2] + h * e[5] + c * e[8];
    const float px = view.focal * rx + view.cx * rz;
    const float py = view.focal * ry + view.cy * rz;
    const float pw = rz;

    weight_a = 0.0f;
    xa = ya = 0.0f;
    if (pw > 1e-6f) {
        xa = px / pw;
        ya = py / pw;
        if (xa >= 0.0f && ya >= 0.0f && xa <= static_cast<float>(wa - 1) && ya <= static_cast<float>(ha - 1))
            weight_a = border_distance(xa, ya, wa, ha);
    }

    weight_b = 0.0f;
    u = v = 0.0f;
    const float w = h_inv[6] * px + h_inv[7] * py + h_inv[8] * pw;
    if (w > 1e-8f) {
        u = (h_inv[0] * px + h_inv[1] * py + h_inv[2] * pw) / w;
        v = (h_inv[3] * px + h_inv[4] * py + h_inv[5] * pw) / w;
        if (u >= 0.0f && v >= 0.0f && u <= static_cast<float>(wb - 1) && v <= static_cast<float>(hb - 1))
            weight_b = border_distance(u, v, wb, hb);
    }
}

/** True if A or B covers output pixel (x, y) (coverage mask used for the crop). */
HOST_DEVICE inline bool is_covered(const CylinderView& view, const float* h_inv, int x, int y,
                                   int wa, int ha, int wb, int hb) {
    float xa, ya, weight_a, u, v, weight_b;
    cylinder_sources(view, h_inv, x, y, wa, ha, wb, hb, xa, ya, weight_a, u, v, weight_b);
    return weight_a > 0.0f || weight_b > 0.0f;
}

/**
 * One output pixel (x, y): samples A at (xa, ya) and B at (u, v) (bilinear) and
 * blends them as I = (d_A I_A + d_B I_B) / (d_A + d_B); black where no image
 * covers the pixel. h_inv maps image A coordinates to image B coordinates.
 * out points to 3 bytes (RGB).
 */
HOST_DEVICE inline void warp_blend_pixel(const uint8_t* a, int wa, int ha, int ca,
                                         const uint8_t* b, int wb, int hb, int cb,
                                         const float* h_inv, const CylinderView& view,
                                         int x, int y, uint8_t* out) {
    float xa, ya, weight_a, u, v, weight_b;
    cylinder_sources(view, h_inv, x, y, wa, ha, wb, hb, xa, ya, weight_a, u, v, weight_b);

    const float total = weight_a + weight_b;
    for (int c = 0; c < 3; ++c) {
        float value = 0.0f;
        if (total > 0.0f) {
            const float color_a = weight_a > 0.0f ? bilinear_sample(a, wa, ha, ca, xa, ya, c) : 0.0f;
            const float color_b = weight_b > 0.0f ? bilinear_sample(b, wb, hb, cb, u, v, c) : 0.0f;
            value = (weight_a * color_a + weight_b * color_b) / total;
        }
        value += 0.5f;  // round to nearest
        out[c] = static_cast<uint8_t>(value < 0.0f ? 0.0f : (value > 255.0f ? 255.0f : value));
    }
}

#endif // STITCH_HELPERS_H
