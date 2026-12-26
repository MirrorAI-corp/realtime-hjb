// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include "hjb/error.hpp"

#include <cuda_runtime.h>

#include <string>

namespace hjb {
namespace gpu {

/// Throws CudaError if a CUDA call failed. `other_gpu` is the advice for code that was
/// compiled for another GPU than the one it runs on.
inline void checkCuda(cudaError_t err, const char* what,
                      const char* other_gpu = "The library was built for another GPU architecture; see "
                                              "CMAKE_CUDA_ARCHITECTURES in docs/getting-started.md") {
    if (err == cudaSuccess) return;
    // The exception reports the error. Left in place, it would also turn up in
    // the application's next cudaGetLastError().
    cudaGetLastError();
    std::string msg = std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err);
    if (err == cudaErrorNoKernelImageForDevice) msg += std::string(". ") + other_gpu;
    throw CudaError(msg, int(err));
}

} // namespace gpu
} // namespace hjb
