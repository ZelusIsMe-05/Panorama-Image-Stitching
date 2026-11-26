// v1_basic.cu - Pipeline V1 scaffold; not implemented.
// Maintainer: project team (CUDA scaffolding prepared with Codex assistance).
// Sources: existing versions.h interface; no external implementation.
// Stage algorithms belong in optimized/stage*.cu, shared across GPU versions.
#include "versions.h"
#include <iostream>

bool run_v1(const Image&, const Image&, Image& output,
            StageTimings& timings, const StitchConfig&) {
    output = Image();
    timings = StageTimings();
    std::cerr << "[V1 Error] CUDA pipeline is not implemented yet.\n";
    return false;
}
