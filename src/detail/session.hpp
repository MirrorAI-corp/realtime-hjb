// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Device resources and host/device transfers of one solve.
///
/// Every solve owns a Session: one non-blocking stream and all device memory.
/// Nothing uses the default stream, so solves neither wait for nor disturb
/// other CUDA work in the process, and can run from several host threads.
/// Failures throw CudaError; the Session releases everything on the way out.

#include "detail/cuda_error.hpp"
#include "hjb/error.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace hjb {
namespace gpu {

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
        write(dst, src, n);
        return dst;
    }

    /// The same to an array that exists.
    template <typename T>
    void write(T* dst, const double* src, std::size_t n) {
        if (sizeof(T) == sizeof(double)) return copy(dst, src, n * sizeof(double), cudaMemcpyHostToDevice);
        std::unique_ptr<T[]> buf(new T[std::min(n, kChunk)]);
        for (std::size_t o = 0; o < n; o += kChunk) {
            const std::size_t m = std::min(kChunk, n - o);
            for (std::size_t i = 0; i < m; ++i) buf[i] = T(src[o + i]);
            copy(dst + o, buf.get(), m * sizeof(T), cudaMemcpyHostToDevice);
        }
    }

    /// Optional input: an empty vector gives a null pointer.
    template <typename T>
    T* uploadOptional(const std::vector<double>& src) {
        return src.empty() ? nullptr : upload<T>(src.data(), src.size());
    }

    /// Copies raw elements to a new device array, or to one that exists.
    template <typename U>
    U* uploadRaw(const U* src, std::size_t n) {
        U* dst = alloc<U>(n);
        uploadRaw(dst, src, n);
        return dst;
    }
    template <typename U>
    void uploadRaw(U* dst, const U* src, std::size_t n) {
        copy(dst, src, n * sizeof(U), cudaMemcpyHostToDevice);
    }

    /// Copies n elements back, converting to double. Returns how many of them are NaN or infinite. If none is,
    /// `largest` gets the largest size.
    template <typename T>
    std::size_t download(std::vector<double>& out, const T* src, std::size_t n, double* largest = nullptr) {
        T most = T(0);
        out.clear();
        out.reserve(n);
        adviseHugePages(out.data(), n * sizeof(double));
        if constexpr (sizeof(T) == sizeof(double)) {
            out.resize(n);
            copy(out.data(), src, n * sizeof(double), cudaMemcpyDeviceToHost);
            const std::size_t bad = countNotFinite(out.data(), n, most);
            if (largest) *largest = double(most);
            return bad;
        }
        std::unique_ptr<T[]> buf(new T[std::min(n, kChunk)]);
        std::size_t bad = 0;
        for (std::size_t o = 0; o < n; o += kChunk) {
            const std::size_t m = std::min(kChunk, n - o);
            copy(buf.get(), src + o, m * sizeof(T), cudaMemcpyDeviceToHost);
            bad += countNotFinite(buf.get(), m, most);   // here, where the numbers are in the cache
            out.insert(out.end(), buf.get(), buf.get() + m);
        }
        if (largest) *largest = double(most);
        return bad;
    }

    /// download() for a value function. Throws SolveError if any value is NaN
    /// or infinite: such a cell would fail the test V <= 0 and read as safe.
    template <typename T>
    void downloadValue(std::vector<double>& out, const T* src, std::size_t n) {
        const std::size_t bad = download<T>(out, src, n);
        if (bad)
            throw SolveError("the solve produced " + std::to_string(bad) + " non-finite values out of " +
                             std::to_string(n) + "; initial_data or the constraints may be too steep or too "
                             "large for the chosen precision (keep |grad V| near 1, or use FP64)");
    }

    template <typename U>
    void downloadRaw(U* dst, const U* src, std::size_t n) {
        copy(dst, src, n * sizeof(U), cudaMemcpyDeviceToHost);
    }

    /// From one device array to another, after what was launched before and before what is
    /// launched next.
    template <typename U>
    void copyOnDevice(U* dst, const U* src, std::size_t n) {
        checkCuda(cudaMemcpyAsync(dst, src, n * sizeof(U), cudaMemcpyDeviceToDevice, stream_), "cudaMemcpyAsync");
    }

    /// Call after launching kernels. A launch that fails (for example because
    /// the library was built for another GPU) reports nothing by itself and
    /// would leave V0 in place as the "result".
    void launched(const char* what) const { checkCuda(cudaGetLastError(), what); }

    /// V0 constraints and TTR start values, see init_state_kernel in runtime.cuh. Only for
    /// files compiled by nvcc.
    template <typename T>
    void initState(T* v, double* ttr, T* obstacle, const T* target, int n, double height = double(INFINITY));

    void synchronize() const { checkCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); }

private:
    static constexpr std::size_t kChunk = std::size_t(1) << 18;

    /// Without their sign, the bits of floating-point numbers have the order of the numbers, and those of infinity and
    /// NaN come last. A compiler can compare several integers at once, but not several numbers that may be NaN.
    template <typename T>
    static std::size_t countNotFinite(const T* p, std::size_t n, T& most) {
        using Bits = std::conditional_t<sizeof(T) == 4, std::int32_t, std::int64_t>;
        Bits top = 0;
        for (std::size_t i = 0; i < n; ++i) {
            Bits bits;
            std::memcpy(&bits, p + i, sizeof(T));
            bits &= std::numeric_limits<Bits>::max();
            top = bits > top ? bits : top;
        }
        T largest;
        std::memcpy(&largest, &top, sizeof(T));
        most = std::max(most, largest);
        if (largest <= std::numeric_limits<T>::max()) return 0;
        return std::size_t(std::count_if(p, p + n, [](T v) { return !(std::fabs(v) <= std::numeric_limits<T>::max()); }));
    }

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

} // namespace gpu
} // namespace hjb
