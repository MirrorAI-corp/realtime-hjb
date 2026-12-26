// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Counts the CUDA calls of the test program and makes chosen ones fail.
//
// The linker option --wrap (see CMakeLists.txt) sends the calls that the library
// or a test makes to the functions listed there through cuda_calls.cpp. A solve
// makes no other CUDA calls.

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

/// Allocations, streams and libraries of run-time kernels that exist now, of all threads together.
long liveAllocations();
long liveStreams();
long liveLibraries();

/// Allocations and loaded libraries since the program started, of all threads together.
long allocationsEver();

/// Copies and kernel launches on the default stream, of all threads together.
long defaultStreamUses();

} // namespace test
