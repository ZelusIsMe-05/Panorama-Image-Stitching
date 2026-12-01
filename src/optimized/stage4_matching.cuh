// ============================================================================
// stage4_matching.cuh - CUDA descriptor matching interfaces (V1/V2)
// ============================================================================
#ifndef STAGE4_MATCHING_CUH
#define STAGE4_MATCHING_CUH

#include "common.h"
#include "cuda_utils.cuh"

#include <vector>

/** CUDA brute-force Hamming matching with ratio test and optional cross-check.
 * Inputs and results are host vectors; distance search and filtering kernels
 * run on the GPU. Results are ordered by idx_a, matching V0.
 */
void match_descriptors_cuda_v1(const std::vector<Descriptor>& desc_a,
                               const std::vector<Descriptor>& desc_b,
                               const StitchConfig& cfg,
                               std::vector<Match>& matches,
                               cudaStream_t stream = 0);

/** V2 reuses each shared-memory train tile across query descriptors in a block. */
void match_descriptors_cuda_v2(const std::vector<Descriptor>& desc_a,
                               const std::vector<Descriptor>& desc_b,
                               const StitchConfig& cfg,
                               std::vector<Match>& matches,
                               cudaStream_t stream = 0);

#endif // STAGE4_MATCHING_CUH
