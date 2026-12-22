// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Device resources and host/device transfers of one solve.
///
/// Every solve owns a Session: one non-blocking stream and all device memory.
/// Nothing uses the default stream, so solves neither wait for nor disturb
/// other CUDA work in the process, and can run from several host threads.
/// Failures throw CudaError; the Session releases everything on the way out.

#include "hjb/error.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace hjb {
namespace gpu {

inline void checkCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    // The exception reports the error. Left in place, it would also turn up in
    // the application's next cudaGetLastError().
    cudaGetLastError();
    std::string msg = std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err);
    if (err == cudaErrorNoKernelImageForDevice)
        msg += ". The library was built for another GPU architecture; see CMAKE_CUDA_ARCHITECTURES "
               "in docs/getting-started.md";
    throw CudaError(msg, int(err));
}

/// Number of blocks of `block` threads that cover n cells.
inline int blocksFor(int n, int block) { return n / block + (n % block != 0); }

/// Applies the value constraints to V0 and initialises the time-to-reach from
/// the result, so that V, TTR and labels agree from the first step on. V0 and the
/// obstacle are cut at `height`, see detail::ObstacleHeight.
template <typename T>
__global__ void init_state_kernel(T* v, double* ttr, T* obstacle, const T* target, T height, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T x = v[i];
    if (target && target[i] < x) x = target[i];
    if (x > height) x = height;
    if (obstacle) {
        if (obstacle[i] > height) obstacle[i] = height;
        if (x < obstacle[i]) x = obstacle[i];
    }
    v[i] = x;
    if (ttr) ttr[i] = (x <= T(0)) ? 0.0 : double(INFINITY);
}

class Session {
public:
    Session() {
        // A stale error that the application caused and already handled would
        // otherwise be reported as a failure of this solve.
        cudaGetLastError();
        allocations_.reserve(16);
        checkCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    }
    ~Session() {
        cudaStreamSynchronize(stream_);   // kernels may still be running after an error
        for (void* p : allocations_) cudaFree(p);
        cudaStreamDestroy(stream_);
    }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    cudaStream_t stream() const { return stream_; }

    /// Device array of n elements, freed with the session.
    template <typename U>
    U* alloc(std::size_t n) {
        void* p = nullptr;
        allocations_.push_back(nullptr);
        checkCuda(cudaMalloc(&p, n * sizeof(U)), "cudaMalloc");
        allocations_.back() = p;
        return static_cast<U*>(p);
    }

    /// Copies n doubles to a new device array, converting to T.
    template <typename T>
    T* upload(const double* src, std::size_t n) {
        T* dst = alloc<T>(n);
        if (sizeof(T) == sizeof(double)) {
            copy(dst, src, n * sizeof(double), cudaMemcpyHostToDevice);
            return dst;
        }
        std::unique_ptr<T[]> buf(new T[std::min(n, kChunk)]);
        for (std::size_t o = 0; o < n; o += kChunk) {
            const std::size_t m = std::min(kChunk, n - o);
            for (std::size_t i = 0; i < m; ++i) buf[i] = T(src[o + i]);
            copy(dst + o, buf.get(), m * sizeof(T), cudaMemcpyHostToDevice);
        }
        return dst;
    }

    /// Optional input: an empty vector gives a null pointer.
    template <typename T>
    T* uploadOptional(const std::vector<double>& src) {
        return src.empty() ? nullptr : upload<T>(src.data(), src.size());
    }

    /// Copies raw elements to a new device array.
    template <typename U>
    U* uploadRaw(const U* src, std::size_t n) {
        U* dst = alloc<U>(n);
        copy(dst, src, n * sizeof(U), cudaMemcpyHostToDevice);
        return dst;
    }

    /// Copies n elements back, converting to double.
    template <typename T>
    void download(std::vector<double>& out, const T* src, std::size_t n) {
        out.clear();
        out.reserve(n);
        adviseHugePages(out.data(), n * sizeof(double));
        if (sizeof(T) == sizeof(double)) {
            out.resize(n);
            copy(out.data(), src, n * sizeof(double), cudaMemcpyDeviceToHost);
            return;
        }
        std::unique_ptr<T[]> buf(new T[std::min(n, kChunk)]);
        for (std::size_t o = 0; o < n; o += kChunk) {
            const std::size_t m = std::min(kChunk, n - o);
            copy(buf.get(), src + o, m * sizeof(T), cudaMemcpyDeviceToHost);
            out.insert(out.end(), buf.get(), buf.get() + m);
        }
    }

    /// download() for a value function. Throws SolveError if any value is NaN
    /// or infinite: such a cell would fail the test V <= 0 and read as safe.
    template <typename T>
    void downloadValue(std::vector<double>& out, const T* src, std::size_t n) {
        download<T>(out, src, n);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < n; ++i) bad += !(std::fabs(out[i]) <= DBL_MAX);
        if (bad)
            throw SolveError("the solve produced " + std::to_string(bad) + " non-finite values out of " +
                             std::to_string(n) + "; initial_data or the constraints may be too steep or too "
                             "large for the chosen precision (keep |grad V| near 1, or use FP64)");
    }

    template <typename U>
    void downloadRaw(U* dst, const U* src, std::size_t n) {
        copy(dst, src, n * sizeof(U), cudaMemcpyDeviceToHost);
    }

    /// Call after launching kernels. A launch that fails (for example because
    /// the library was built for another GPU) reports nothing by itself and
    /// would leave V0 in place as the "result".
    void launched(const char* what) const { checkCuda(cudaGetLastError(), what); }

    /// V0 constraints and TTR start values, see init_state_kernel.
    template <typename T>
    void initState(T* v, double* ttr, T* obstacle, const T* target, int n,
                   double height = double(INFINITY)) {
        if (!ttr && !obstacle && !target) return;
        init_state_kernel<T><<<blocksFor(n, 256), 256, 0, stream_>>>(v, ttr, obstacle, target, T(height), n);
        launched("init_state_kernel");
    }

    void synchronize() const { checkCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); }

private:
    static constexpr std::size_t kChunk = std::size_t(1) << 18;

    // An async copy on our stream followed by a wait: a plain cudaMemcpy would
    // use the default stream, which is not ordered against ours, and pageable
    // host memory must stay untouched until the copy has finished.
    void copy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind) {
        checkCuda(cudaMemcpyAsync(dst, src, bytes, kind, stream_), "cudaMemcpyAsync");
        synchronize();
    }

    // Large results spend most of their return time in page faults. Advice
    // only, so failure is harmless.
    static void adviseHugePages(void* p, std::size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (bytes < (std::size_t(4) << 20)) return;
        const std::uintptr_t begin = (reinterpret_cast<std::uintptr_t>(p) + 4095) & ~std::uintptr_t(4095);
        const std::uintptr_t end = (reinterpret_cast<std::uintptr_t>(p) + bytes) & ~std::uintptr_t(4095);
        if (end > begin) madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
#else
        (void)p; (void)bytes;
#endif
    }

    cudaStream_t stream_ = nullptr;
    std::vector<void*> allocations_;
};

/// Runs step(t, dt) from 0 to tMax with steps of at most dt_max, checking the
/// kernel launches of every step. Returns tMax, not the sum of the steps, which
/// can differ from it in the last digits.
template <typename Step>
double integrate(const Session& session, double tMax, double dt_max, const char* what, Step&& step) {
    double t = 0.0;
    while (t < tMax - 1e-12 * tMax) {
        const double dt = std::min(dt_max, tMax - t);
        step(t, dt);
        session.launched(what);
        t += dt;
    }
    return tMax;
}

} // namespace gpu
} // namespace hjb
