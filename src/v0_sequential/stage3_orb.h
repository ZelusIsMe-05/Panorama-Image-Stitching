// ============================================================================
// stage3_orb.h - Stage 3: ORB descriptor (rotated BRIEF, 256 bits)
//
// Author  : Truong Thanh Thuan (23120366)
// Update  : header layout refactor with Codex assistance; shared math in stitch_helpers.h.
// Sources : E. Rublee, V. Rabaud, K. Konolige, G. Bradski, "ORB: An Efficient
//           Alternative to SIFT or SURF", ICCV 2011 (intensity centroid,
//           steered BRIEF), implemented from scratch (no external code).
//
// Data flow (independent per keypoint, one thread per keypoint on the GPU):
//   intensity centroid on a disc of radius r -> theta -> angle bin
//   -> 256 binary tests I(x_i) < I(y_i) with the pattern pre-rotated for that bin
// The pattern (all bins) is a constant table built once: V1+ copies it to
// constant memory, so every thread of a warp reads the same pair at once.
// ============================================================================
#ifndef STAGE3_ORB_H
#define STAGE3_ORB_H

#include "common.h"
#include "stitch_helpers.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>


// ----------------------------------------------------------------------------
// Sequential version (V0)
// ----------------------------------------------------------------------------

/**
 * Test pairs for every rotation: 256 pairs drawn with a seeded generator
 * (about Gaussian, sigma = S / 5, inside the disc of radius S / 2), then
 * rotated in steps of 360 / num_bins degrees. Pair i of rotation b starts at
 * pattern[(b * 256 + i) * 4].
 */
std::vector<int8_t> make_orb_pattern(const StitchConfig& cfg);

/** Sets kps[i].angle and fills desc[i] for every keypoint; img is the blurred image from Stage 1. */
void compute_descriptors(const GrayImage& img, std::vector<Keypoint>& kps, const StitchConfig& cfg,
                         std::vector<Descriptor>& desc);

#endif // STAGE3_ORB_H
