// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Counts the CUDA calls of the test program and makes chosen ones fail.
//
// The linker option --wrap (see CMakeLists.txt) sends every call that the
// library or a test makes to cudaMalloc, cudaFree, cudaMemcpyAsync, cudaMemcpy,
// cudaStreamCreateWithFlags, cudaStreamDestroy, cudaStreamSynchronize or
// cudaGetLastError through cuda_calls.cpp. A solve makes no other CUDA call
// except its kernel launches, and those report failures by cudaGetLastError.

#pragma once

#include <cuda_runtime.h>

namespace test {

/// Calls made by this thread since the program started. cudaFree and
/// cudaStreamDestroy do not count: they release what other calls made.
long cudaCalls();

/// Makes the n-th call of this thread from now on fail (1: the next one).
/// Returns to normal after that call; 0 cancels it.
void failCudaCall(long n);

/// Name of the call that failCudaCall() made fail last, or "" if it has not
/// come to that call yet.
const char* failedCudaCall();

/// Allocations and streams that exist now, of all threads together.
long liveAllocations();
long liveStreams();

/// Copies that did not use a stream of their own, of all threads together.
long defaultStreamCopies();

} // namespace test
