// ============================================================================
// stage4_matching.h - Stage 4: brute-force Hamming matching + Lowe ratio test
//                     + cross-check (mutual nearest neighbour)
//
// Author  : Truong Thanh Thuan (23120366)
// Update  : header layout refactor with Codex assistance; shared math in stitch_helpers.h.
// Sources : ratio test of D. G. Lowe, "Distinctive Image Features from
//           Scale-Invariant Keypoints", IJCV 2004, applied to Hamming
//           distances; implemented from scratch (no external code).
//
// Data flow:
//   for each descriptor of A (independent, one thread per query on the GPU):
//       scan all of B -> nearest j*, d1, second nearest d2
//   for each descriptor of B: nearest i in A (only needed by the cross-check)
//   keep (i, j*) if d1 < rho * d2 and nearest_A(j*) == i
// Ties are broken by the lowest index, so the result is deterministic and a
// parallel reduction with the same rule reproduces it.
// ============================================================================
#ifndef STAGE4_MATCHING_H
#define STAGE4_MATCHING_H

#include "common.h"
#include "stitch_helpers.h"

#include <cstdint>
#include <vector>


// ----------------------------------------------------------------------------
// Sequential version (V0)
// ----------------------------------------------------------------------------

/** Matches every descriptor of A against all descriptors of B; output sorted by idx_a. */
void match_descriptors(const std::vector<Descriptor>& desc_a, const std::vector<Descriptor>& desc_b,
                       const StitchConfig& cfg, std::vector<Match>& matches);

/** Turns matches into (A point, B point) pairs for Stage 5. */
void matches_to_points(const std::vector<Keypoint>& kps_a, const std::vector<Keypoint>& kps_b,
                       const std::vector<Match>& matches, std::vector<PointMatch>& points);

#endif // STAGE4_MATCHING_H
