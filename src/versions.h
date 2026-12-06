// ============================================================================
// versions.h - One pipeline function per version (run_v0, run_v1, ...)
//
// Author  : Dang Le Duc Thinh (23120360)
// Update  : project team, CUDA version scaffolding with Codex assistance.
// Sources : interfaces from the CSC14120 project starter notebook;
//           no other external code.
// ============================================================================
#ifndef VERSIONS_H
#define VERSIONS_H

#include "common.h"

/**
 * Version 0 (Baseline): Sequential single-threaded C++ execution on CPU.
 * 
 * @param imgA     Left/Reference input RGB image.
 * @param imgB     Right/Target input RGB image to be warped onto imgA's frame.
 * @param output   Output panorama image.
 * @param timings  Structure to record elapsed time per stage.
 * @param config   Algorithm hyper-parameters.
 * @return         True if stitching succeeded, false if matching/homography failed.
 */
bool run_v0(
    const Image& imgA,
    const Image& imgB,
    Image& output,
    StageTimings& timings,
    const StitchConfig& config = StitchConfig()
);

/**
 * Version 1: basic CUDA pipeline across all 6 stages (one thread per output
 * element, global memory); intermediate data stay on the device.
 */
bool run_v1(
    const Image& imgA,
    const Image& imgB,
    Image& output,
    StageTimings& timings,
    const StitchConfig& config = StitchConfig()
);

/** V2: V1 plus shared-memory tiling in Stage 1 (Gaussian), Stage 2 (Sobel and
 *  tensor smoothing) and Stage 4 (train descriptors), and the ORB test pattern
 *  in constant memory (Stage 3). */
bool run_v2(
    const Image& imgA,
    const Image& imgB,
    Image& output,
    StageTimings& timings,
    const StitchConfig& config = StitchConfig()
);

/** V3: V2 plus a parallel grid Top-K in Stage 2 (one block per cell) and
 *  prefix-sum packing of the keypoints. */
bool run_v3(
    const Image& imgA,
    const Image& imgB,
    Image& output,
    StageTimings& timings,
    const StitchConfig& config = StitchConfig()
);

/** V4: V3 plus the remaining measured bottlenecks: page-locked inputs and two
 *  streams (Stage 1), a fused Harris kernel (Stage 2), one warp per keypoint
 *  (Stage 3) and per query descriptor (Stage 4), and the crop search on the
 *  GPU (Stage 6). */
bool run_v4(
    const Image& imgA,
    const Image& imgB,
    Image& output,
    StageTimings& timings,
    const StitchConfig& config = StitchConfig()
);

/** V5: no new kernel; each stage runs its fastest measured version on a T4:
 *  V4 for Stages 1, 2, 3 and 6, V2's shared-memory tiles for Stage 4, and the
 *  V1 RANSAC kernels (the same in every version) for Stage 5. */
bool run_v5(
    const Image& imgA,
    const Image& imgB,
    Image& output,
    StageTimings& timings,
    const StitchConfig& config = StitchConfig()
);

/** V6: V5 plus, in Stage 6, the crop search on a transposed layout (coalesced
 *  reads, (column, height) stack) and the panorama copied into a host buffer
 *  allocated and page-locked before the timed stages. */
bool run_v6(
    const Image& imgA,
    const Image& imgB,
    Image& output,
    StageTimings& timings,
    const StitchConfig& config = StitchConfig()
);

#endif // VERSIONS_H
