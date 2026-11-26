// ============================================================================
// stage5_homography.h - Stage 5: RANSAC + 4-point DLT + inlier refinement
//
// Author  : Nguyen Dang Pha (23120315)
// Update  : header layout refactor with Codex assistance; shared math in stitch_helpers.h.
// Sources : M. A. Fischler, R. C. Bolles, "Random Sample Consensus", CACM
//           1981; R. I. Hartley, "In Defense of the Eight-Point Algorithm",
//           TPAMI 1997 (point normalization). Implemented from scratch
//           (no external code).
//
// Data flow:
//   normalize points -> for each hypothesis i (independent):
//       sample 4 matches with RNG(seed, i) -> 4-point DLT -> count inliers
//   -> best = most inliers (ties: lowest i) -> least-squares DLT on its inliers
// Hypothesis i always draws the same sample, so a GPU version that evaluates
// hypotheses in parallel (one thread / warp / block per hypothesis) and then
// reduces with the same rule returns exactly the V0 result.
// ============================================================================
#ifndef STAGE5_HOMOGRAPHY_H
#define STAGE5_HOMOGRAPHY_H

#include "common.h"
#include "stitch_helpers.h"

#include <cstdint>
#include <vector>


// ----------------------------------------------------------------------------
// Sequential implementations (V0)
// ----------------------------------------------------------------------------

/** Outcome of Stage 5. */
struct RansacResult {
    bool success = false;    // false: fewer than 4 matches or no valid hypothesis
    int num_inliers = 0;     // inliers of the final (refined) homography
    int iterations = 0;      // hypotheses evaluated (< ransac_iterations after an early stop)
};

/**
 * Hartley normalization of a point set: similarity T moving the centroid to
 * the origin with mean distance sqrt(2). t is row-major 3x3.
 */
void normalization_transform(const std::vector<float>& x, const std::vector<float>& y, float t[9]);

/** Number of matches with reprojection error < tau under h. V1: a reduction over matches. */
int count_inliers(const float* h, const std::vector<PointMatch>& matches, float tau);

/**
 * Least-squares DLT (h33 = 1) on the given matches: accumulates the 8 x 8 normal
 * equations (a reduction) in normalized coordinates and solves them in double.
 */
bool fit_homography_least_squares(const std::vector<PointMatch>& matches, Homography& h);

/**
 * Stage 5 entry point: robust homography mapping image B onto image A.
 * inlier_mask (optional) receives 1 for every inlier of the final homography.
 */
RansacResult estimate_homography(const std::vector<PointMatch>& matches, const StitchConfig& cfg,
                                 Homography& h, std::vector<uint8_t>* inlier_mask = nullptr);

#endif // STAGE5_HOMOGRAPHY_H
