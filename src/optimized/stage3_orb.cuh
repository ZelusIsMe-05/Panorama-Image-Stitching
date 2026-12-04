// ============================================================================
// stage3_orb.cuh - Stage 3 (CUDA V1-V4): ORB descriptor (rotated BRIEF, 256 bits)
//
// Author  : Dang Le Duc Thinh (23120360)
// Sources : existing project algorithm contract; see stitch_helpers.h.
//           Constant-memory broadcast rules, warp shuffle and vote functions
//           (__shfl_down_sync, __ballot_sync): NVIDIA CUDA C++ Programming
//           Guide; no code copied.
//
// Versions (midterm report, sections 3.3 and 7.2-7.4):
//   V1  one thread per keypoint (orientation + 256 tests); the rotated test
//       pattern lives in global memory and is read through the V0 helpers.
//   V2  same mapping; the rotated pattern is copied once to constant memory
//       and each test pair is one 32-bit constant read (section 3.3).
//   V3  no new Stage 3 idea in the plan, so V3 runs the V2 kernel.
//   V4  one warp per keypoint: the 32 lanes share the orientation moments
//       (shuffle reduction) and the 256 tests (__ballot_sync packs 32 tests
//       into one descriptor word), since V1 leaves most of the GPU idle. The
//       pattern is read from global memory: the lanes read 32 consecutive
//       pairs (one coalesced load), which constant memory would serialize.
// All versions use the V0 pattern, angle quantization and keypoint order, so
// descriptors equal V0 bit for bit as long as the orientation falls in the
// same 12-degree bin as the CPU's (the GPU's atan2f, FMA and, in V4, the
// order of the moment sums can change the last bits, which only matters for
// a keypoint whose angle lies on a bin boundary).
// ============================================================================
#ifndef STAGE3_ORB_CUH
#define STAGE3_ORB_CUH

#include "common.h"
#include "stitch_helpers.h"

#include "cuda_utils.cuh"

// ----------------------------------------------------------------------------
// Device-resident workspace for one image, reusable for repeated runs
// ----------------------------------------------------------------------------

struct Stage3CudaWorkspace
{
    int width = 0, height = 0;           // shape of the blurred gray image from Stage 1
    int capacity = 0;                    // max keypoints; size of the descriptor buffer
    int bins = 0;                        // max(orb_angle_bins, 1), as in V0
    StitchConfig config;                 // configuration the pattern was built from
    DeviceBuffer<int8_t> pattern;        // V1/V4: all rotations, pair i of bin b at (b * 256 + i) * 4
    DeviceBuffer<Descriptor> descriptors; // output: descriptors[i] belongs to keypoint i
};

/**
 * Builds the V0 test pattern (make_orb_pattern), uploads it to global memory
 * for V1/V4 and to the constant-memory table for V2/V3, and allocates
 * `capacity` descriptors (use Stage 2's keypoint capacity, work.keypoints.size).
 * Synchronizes the stream; call outside compute timing, after every V2
 * kernel of an earlier configuration has finished (the constant table is
 * shared by all workspaces). Invalid shape/config throws std::invalid_argument.
 */
void initialize_stage3_cuda(int width, int height, int capacity, const StitchConfig& cfg,
                            Stage3CudaWorkspace& work, cudaStream_t stream = 0);

// ----------------------------------------------------------------------------
// Stage 3 entry points, the GPU form of compute_descriptors():
//   gray   width*height device floats (Stage 1 output, work shape)
//   kps    device keypoints from Stage 2; kps[i].angle is set, x/y are read
//   count  device int holding the number of keypoints (Stage 2's work.count),
//          read on the device so no host copy or synchronization is needed;
//          keypoints beyond `capacity` are ignored
// The output is work.descriptors.data[0 .. count). Asynchronous: no
// allocation, host copy or timing inside; callers use events or synchronize
// before reading the output.
// ----------------------------------------------------------------------------

void compute_descriptors_v1(const float* gray, Keypoint* kps, const int* count, const StitchConfig& cfg,
                            Stage3CudaWorkspace& work, cudaStream_t stream = 0);

/** V2: pattern in constant memory; needs orb_angle_bins <= 60
 *  (60 x 256 pairs x 4 bytes = 60 KB of the 64 KB constant bank). */
void compute_descriptors_v2(const float* gray, Keypoint* kps, const int* count, const StitchConfig& cfg,
                            Stage3CudaWorkspace& work, cudaStream_t stream = 0);

/** V3 keeps the V2 Stage 3 unchanged (no Stage 3 optimization planned for V3). */
inline void compute_descriptors_v3(const float* gray, Keypoint* kps, const int* count, const StitchConfig& cfg,
                                   Stage3CudaWorkspace& work, cudaStream_t stream = 0)
{
    compute_descriptors_v2(gray, kps, count, cfg, work, stream);
}

/** V4: one warp (32 threads) per keypoint instead of one thread. */
void compute_descriptors_v4(const float* gray, Keypoint* kps, const int* count, const StitchConfig& cfg,
                            Stage3CudaWorkspace& work, cudaStream_t stream = 0);

#endif // STAGE3_ORB_CUH
