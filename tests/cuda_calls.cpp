// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "cuda_calls.hpp"

#include <atomic>
#include <cstddef>

namespace {

std::atomic<long> allocations{0}, streams{0}, default_stream_uses{0};
thread_local long calls = 0, fail_at = 0;
thread_local const char* failed = "";

/// Counts one call; true if it has to fail.
bool fails(const char* name) {
    if (++calls != fail_at) return false;
    failed = name;
    return true;
}

} // namespace

namespace test {
long cudaCalls() { return calls; }
void failCudaCall(long n) { fail_at = n > 0 ? calls + n : 0; failed = ""; }
const char* failedCudaCall() { return failed; }
long liveAllocations() { return allocations; }
long liveStreams() { return streams; }
long defaultStreamUses() { return default_stream_uses; }
} // namespace test

// The linker names the function behind __wrap_f __real_f.
extern "C" {

cudaError_t __real_cudaMalloc(void**, std::size_t);
cudaError_t __real_cudaFree(void*);
cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t __real_cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind);
cudaError_t __real_cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);
cudaError_t __real_cudaStreamDestroy(cudaStream_t);
cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
cudaError_t __real_cudaGetLastError();
unsigned __real___cudaPushCallConfiguration(dim3, dim3, std::size_t, cudaStream_t);

cudaError_t __wrap_cudaMalloc(void** p, std::size_t bytes) {
    // A petabyte is refused at once and takes no memory, on any GPU. Unlike an
    // error made up here, it is also what the next cudaGetLastError() returns.
    if (fails("cudaMalloc")) return __real_cudaMalloc(p, std::size_t(1) << 50);
    const cudaError_t e = __real_cudaMalloc(p, bytes);
    if (e == cudaSuccess) ++allocations;
    return e;
}

cudaError_t __wrap_cudaFree(void* p) {
    const cudaError_t e = __real_cudaFree(p);
    if (e == cudaSuccess && p) --allocations;
    return e;
}

cudaError_t __wrap_cudaMemcpyAsync(void* to, const void* from, std::size_t bytes, cudaMemcpyKind kind,
                                   cudaStream_t stream) {
    if (!stream) ++default_stream_uses;
    if (fails("cudaMemcpyAsync")) return __real_cudaMemcpyAsync(to, from, bytes, cudaMemcpyKind(77), stream);
    return __real_cudaMemcpyAsync(to, from, bytes, kind, stream);
}

cudaError_t __wrap_cudaMemcpy(void* to, const void* from, std::size_t bytes, cudaMemcpyKind kind) {
    ++default_stream_uses;
    if (fails("cudaMemcpy")) return __real_cudaMemcpy(to, from, bytes, cudaMemcpyKind(77));
    return __real_cudaMemcpy(to, from, bytes, kind);
}

cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags) {
    if (fails("cudaStreamCreateWithFlags")) return cudaErrorMemoryAllocation;
    const cudaError_t e = __real_cudaStreamCreateWithFlags(stream, flags);
    if (e == cudaSuccess) ++streams;
    return e;
}

cudaError_t __wrap_cudaStreamDestroy(cudaStream_t stream) {
    const cudaError_t e = __real_cudaStreamDestroy(stream);
    if (e == cudaSuccess) --streams;
    return e;
}

cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const cudaError_t e = __real_cudaStreamSynchronize(stream);
    return fails("cudaStreamSynchronize") ? cudaErrorIllegalAddress : e;
}

cudaError_t __wrap_cudaGetLastError() {
    const cudaError_t e = __real_cudaGetLastError();
    return fails("cudaGetLastError") ? cudaErrorNoKernelImageForDevice : e;
}

// The first half of a kernel launch in the code that nvcc generates.
unsigned __wrap___cudaPushCallConfiguration(dim3 grid, dim3 block, std::size_t shared_memory, cudaStream_t stream) {
    if (!stream) ++default_stream_uses;
    // No GPU has a gigabyte of shared memory per block, so the launch fails.
    if (fails("kernel launch")) shared_memory = std::size_t(1) << 30;
    return __real___cudaPushCallConfiguration(grid, block, shared_memory, stream);
}

} // extern "C"
