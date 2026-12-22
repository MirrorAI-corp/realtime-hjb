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
/// SolveError or CudaError for failures during the solve. All device memory is
/// released before the exception leaves the solver, so the caller can retry.
class SolveError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// A CUDA runtime call or kernel launch failed.
class CudaError : public SolveError {
public:
    CudaError(const std::string& what, int code) : SolveError(what), code_(code) {}
    /// The cudaError_t value, for example 2 (cudaErrorMemoryAllocation).
    int code() const noexcept { return code_; }

private:
    int code_;
};

} // namespace hjb
