// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Every solver must throw CudaError where it cannot run: a kernel that never
// ran would leave V0 in place, which looks like a result.
//
// CMakeLists.txt runs this program in two ways: with all GPUs hidden, and, if
// HJB_TEST_OTHER_ARCH is set, with a library built for another GPU (then
// HJB_WRONG_ARCH is defined).

#include "problems.hpp"

#include <cuda_runtime.h>

using namespace test;

HJB_TEST(solves_without_a_usable_gpu_throw) {
#ifdef HJB_WRONG_ARCH
    const bool kWrongArch = true;
#else
    const bool kWrongArch = false;
#endif
    int devices = 0;
    const cudaError_t found = cudaGetDeviceCount(&devices);
    if (found != cudaSuccess) devices = 0;
    CHECK(kWrongArch == (devices > 0), "%d GPUs visible (%s)", devices, cudaGetErrorString(found));

    for (Problem p : problems()) {
        for (bool plain : {false, true}) {
            if (plain) {   // nothing to do before the first time step
                p.options.computeTTR = false;
                p.options.obstacle_sdf.clear();
                p.options.target_sdf.clear();
                p.options.initial_labels.clear();
                if (p.grid.dim == 4) p.fields.assign(2, hjb::ArrayND());   // no walls, no speed map
            }
            std::string message = "returned a result";
            bool right = false;
            try {
                p.solve();
            } catch (const hjb::CudaError& e) {
                message = e.what();
                right = kWrongArch ? e.code() == cudaErrorNoKernelImageForDevice &&
                                     message.find("CMAKE_CUDA_ARCHITECTURES") != std::string::npos
                                   : e.code() != cudaSuccess;
            }
            CHECK(right, "%s%s: %s", p.name.c_str(), plain ? ", no optional inputs" : "", message.c_str());
        }
    }
}
