// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include <stdexcept>
#include <string>

namespace hjb {

/// A solve that started but could not produce a trustworthy result: a CUDA
/// error, or a value function that contains NaN or infinity. No result is
/// returned, so a failed solve cannot be mistaken for "nothing is reachable".
///
/// Every solver throws std::invalid_argument for arguments it cannot use
/// (wrong sizes, non-finite numbers, options it does not support) and
/// SolveError or CudaError for failures during the solve. The functions of
/// solver_gpu*.hpp release all device memory before the exception leaves them. A
/// Solver keeps its memory until it is destroyed. Both can be used again.
///
/// A solve clears an error that is pending in the calling thread's
/// cudaGetLastError(), so check your own CUDA launches before you call a
/// solver.
class SolveError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// A CUDA runtime call or kernel launch failed: no GPU, no device memory left, or
/// a library that was built for another GPU architecture (code 209).
class CudaError : public SolveError {
public:
    CudaError(const std::string& what, int code) : SolveError(what), code_(code) {}
    /// The cudaError_t value, for example 2 (cudaErrorMemoryAllocation).
    int code() const noexcept { return code_; }

private:
    int code_;
};

} // namespace hjb
