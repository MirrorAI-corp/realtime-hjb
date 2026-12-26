// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Kernels compiled at run time, on the GPU: results, errors, threads, contexts.

#include "cuda_calls.hpp"
#include "problems.hpp"

#include "detail/rtc.hpp"

#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

using namespace test;
using hjb::CudaError;
namespace rtc = hjb::rtc;

namespace {

/// Device memory and a stream, released at the end of the scope.
template <typename T>
struct Buffer {
    T* data = nullptr;
    cudaStream_t stream = nullptr;
    int size;
    explicit Buffer(int n) : size(n) {
        cudaMalloc(&data, n * sizeof(T));
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        cudaMemsetAsync(data, 0, n * sizeof(T), stream);
    }
    ~Buffer() { cudaStreamDestroy(stream); cudaFree(data); }
    void set(const std::vector<T>& v) {
        cudaMemcpyAsync(data, v.data(), size * sizeof(T), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }
    std::vector<T> get() const {
        std::vector<T> v(size);
        cudaMemcpyAsync(v.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return v;
    }
};

/// Adds N to n elements, one per thread, for any shape of blocks.
const char* const kAddSource = R"(
template <int N> __global__ void add(int* p, int n) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y,
              z = blockIdx.z * blockDim.z + threadIdx.z;
    const int i = (z * (gridDim.y * blockDim.y) + y) * (gridDim.x * blockDim.x) + x;
    if (i < n) p[i] += N;
})";

rtc::Program add(int n) { return {kAddSource, {"add<" + std::to_string(n) + ">"}}; }

int count(const std::vector<int>& v, int value) { return int(std::count(v.begin(), v.end(), value)); }

/// The code() of the CudaError that fn throws, 0 if it throws none.
template <class Fn>
int cudaCode(Fn&& fn, const char* part = "CUDA error in ") {   // the message has to contain `part`
    try { fn(); } catch (const CudaError& e) { return std::strstr(e.what(), part) ? e.code() : 0; }
    return 0;
}

} // namespace

HJB_TEST(rtc_launch_shapes) {
    const rtc::Kernels kernels(rtc::compile({kAddSource, {"add<1>", "add<10>"}}, rtc::currentArchitecture()));
    struct { dim3 blocks, block; } const shapes[] = {
        {dim3(16), dim3(256)}, {dim3(8, 4), dim3(16, 8)}, {dim3(4, 2, 4), dim3(8, 4, 4)}};
    for (const auto& s : shapes) {
        Buffer<int> b(4096);
        const int n = 4000;
        kernels.launch(1, s.blocks, s.block, b.stream, b.data, n);
        kernels.launch(0, s.blocks, s.block, b.stream, b.data, n);
        const std::vector<int> v = b.get();
        CHECK(count(v, 11) == n && count(v, 0) == 96, "%u x %u x %u blocks: %d of %d cells written once by each kernel",
              s.blocks.x, s.blocks.y, s.blocks.z, count(v, 11), n);
    }
}

// The derivative of a parabola is exact in WENO5: every one of its stencils is.
HJB_TEST(rtc_weno5_from_the_embedded_header) {
    const rtc::Program program{R"(
#include "detail/stage.hpp"
template <typename T> __global__ void derivative(const T* v, T* dc, T* hj, int n, T half_inv_dx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T f[7];
    hjb::detail::fetch7<T>(v, i, n, 0, 1, hjb::detail::kLinear, f);
    hjb::detail::weno5_pair<T>(f, half_inv_dx, dc[i], hj[i]);
})", {"derivative<double>"}};
    const rtc::Kernels kernels(rtc::compile(program, rtc::currentArchitecture()));
    const int n = 200;
    const double dx = 0.01;
    Buffer<double> v(n), dc(n), hj(n);
    std::vector<double> parabola(n);
    for (int i = 0; i < n; ++i) parabola[i] = 3 * (i * dx) * (i * dx) - i * dx;
    v.set(parabola);
    kernels.launch(0, dim3(1), dim3(n), dc.stream, v.data, dc.data, hj.data, n, 0.5 / dx);
    const std::vector<double> d = dc.get(), jump = hj.get();
    double worst = 0;
    for (int i = 3; i < n - 3; ++i) worst = std::max({worst, std::fabs(d[i] - (6 * i * dx - 1)), std::fabs(jump[i])});
    CHECK(worst < 1e-11 && d[100] != 0, "largest error %.1e", worst);
}

// CUDA would read past the end of an argument that is too small, and a kernel that
// expects other arguments than it gets computes something.
HJB_TEST(rtc_wrong_arguments_throw) {
    const rtc::Kernels kernels(rtc::compile(add(1), rtc::currentArchitecture()));
    Buffer<int> b(256);
    const auto rejected = [&](const auto&... args) {
        return throws<std::logic_error>([&] { kernels.launch(0, dim3(1), dim3(256), b.stream, args...); });
    };
    CHECK(rejected(b.data) && rejected(b.data, 256, 1), "one too few, one too many");
    CHECK(rejected(b.data, 256.0) && rejected(b.data, short(256)) && rejected(256, 256), "a wrong size");
    CHECK(throws<std::out_of_range>([&] { kernels.launch(1, dim3(1), dim3(256), b.stream, b.data, 256); }), "no such kernel");
    std::string message;
    try { kernels.launch(0, dim3(1), dim3(256), b.stream, b.data, 256.0); } catch (const std::logic_error& e) { message = e.what(); }
    CHECK(message.find("kernel 0 ") != std::string::npos && message.find(" 8 4 bytes") != std::string::npos &&
          message.find(" 8 8 bytes") != std::string::npos, "%s", message.c_str());
    CHECK(count(b.get(), 0) == 256, "nothing ran");
}

// The tests of the solvers rely on cuda_calls.cpp: it has to see these launches too.
HJB_TEST(rtc_launches_are_counted) {
    const rtc::Kernels kernels(rtc::compile(add(1), rtc::currentArchitecture()));
    Buffer<int> b(256);
    const auto launch = [&](cudaStream_t stream) { kernels.launch(0, dim3(1), dim3(256), stream, b.data, 256); };
    const long calls = cudaCalls(), on_default = defaultStreamUses();
    launch(b.stream);
    CHECK(cudaCalls() == calls + 1 && defaultStreamUses() == on_default, "one call, not on the default stream");
    cudaStreamSynchronize(b.stream);
    launch(nullptr);
    CHECK(defaultStreamUses() == on_default + 1, "one call on the default stream");
    cudaStreamSynchronize(nullptr);
    failCudaCall(1);
    CHECK(cudaCode([&] { launch(b.stream); }) != 0 && std::string(failedCudaCall()) == "kernel launch" &&
          cudaPeekAtLastError() == cudaSuccess, "a failed launch throws");
    failCudaCall(0);
    CHECK(count(b.get(), 2) == 256, "and does not run");
}

HJB_TEST(rtc_cuda_errors_throw) {
    const int arch = rtc::currentArchitecture();
    const rtc::Binary good = rtc::compile(add(1), arch);
    const long before = liveLibraries();
    cudaGetLastError();
    const auto left = [&] { return liveLibraries() - before + (cudaPeekAtLastError() != cudaSuccess); };

    const int other = arch == 89 ? 90 : 89;
    CHECK(cudaCode([&] { rtc::Kernels k(rtc::compile(add(1), other)); }, "that it was compiled for") == cudaErrorNoKernelImageForDevice && left() == 0,
          "code for sm_%d on sm_%d", other, arch);
    rtc::Binary bad = good;
    bad.kernels[0].code.assign(bad.kernels[0].code.size(), 'x');
    CHECK(cudaCode([&] { rtc::Kernels k(bad); }) != 0 && left() == 0, "bytes that are no code");
    bad = good;
    bad.kernels.push_back({"no_such_kernel", good.kernels[0].code});
    CHECK(cudaCode([&] { rtc::Kernels k(bad); }) == cudaErrorSymbolNotFound && left() == 0,
          "a missing kernel, after another was loaded");
    failCudaCall(1);
    CHECK(cudaCode([&] { rtc::Kernels k(good); }) == cudaErrorMemoryAllocation && left() == 0, "no memory for the code");
    failCudaCall(0);

    const rtc::Kernels kernels(good);
    CHECK(cudaPeekAtLastError() == cudaSuccess, "no error is left when a kernel was loaded");
    Buffer<int> b(256);
    CHECK(cudaCode([&] { kernels.launch(0, dim3(1), dim3(1 << 20), b.stream, b.data, 256); }) != 0 &&
          cudaPeekAtLastError() == cudaSuccess, "a launch with a million threads in a block");
    kernels.launch(0, dim3(1), dim3(256), b.stream, b.data, 256);
    CHECK(count(b.get(), 1) == 256, "the next launch works");
}

HJB_TEST(rtc_nothing_left_behind) {
    const rtc::Binary binary = rtc::compile({kAddSource, {"add<1>", "add<2>", "add<3>"}}, rtc::currentArchitecture());
    const long libraries = liveLibraries();
    constexpr long long kMegabyte = 1 << 20;
    long long shrunk = 0;
    Buffer<int> b(256);
    // As in runtime_memory_does_not_grow, a drop has to show in every attempt. The rounds
    // are short, so that some fall between the allocations of other programs.
    for (int attempt = 0; attempt < 20; ++attempt) {
        std::size_t free_before = 0, free_after = 0, total = 0;
        cudaMemGetInfo(&free_before, &total);
        for (int n = 0; n < 50; ++n) {
            const rtc::Kernels kernels(binary);
            kernels.launch(n % 3, dim3(1), dim3(256), b.stream, b.data, 256);
            cudaStreamSynchronize(b.stream);
        }
        cudaMemGetInfo(&free_after, &total);
        shrunk = (long long)free_before - (long long)free_after;
        if (shrunk < kMegabyte) break;
    }
    CHECK(shrunk < kMegabyte && liveLibraries() == libraries, "50 times three kernels: %lld bytes, %ld libraries", shrunk,
          liveLibraries() - libraries);
}

// A solve must not start with loading code.
HJB_TEST(rtc_first_launch_does_not_load) {
    std::string source = "__global__ void k(float* p, int n) {\n    float t = p[threadIdx.x];\n";
    for (int i = 1; i < 1500; ++i) source += "    t = sinf(t * " + std::to_string(i) + ".5f) * p[(" + std::to_string(i) + " * n) % 256];\n";
    const rtc::Binary binary = rtc::compile({source + "    p[threadIdx.x] = t;\n}\n", {"k"}}, rtc::currentArchitecture());
    using clock = std::chrono::steady_clock;
    Buffer<float> b(256);
    double load = 1e9, launch = 1e9;   // the least of a few, because other programs disturb
    for (int n = 0; n < 5; ++n) {
        const auto start = clock::now();
        const rtc::Kernels kernels(binary);
        const auto loaded = clock::now();
        kernels.launch(0, dim3(1), dim3(256), b.stream, b.data, n);
        const auto launched = clock::now();
        cudaStreamSynchronize(b.stream);
        load = std::min(load, std::chrono::duration<double, std::micro>(loaded - start).count());
        launch = std::min(launch, std::chrono::duration<double, std::micro>(launched - loaded).count());
    }
    CHECK(launch < 0.2 * load, "%d kB: load %.0f us, first launch %.0f us", int(binary.kernels[0].code.size() / 1024), load, launch);
}

// Two solvers in two threads: each compiles, loads and runs its own kernels while the
// other does, next to solves with the kernels of the library.
HJB_TEST(rtc_from_several_threads) {
    const Problem problem = problems().front();
    const hjb::SolveResult alone = problem.solve();
    const int arch = rtc::currentArchitecture();
    const rtc::Kernels shared(rtc::compile(add(100), arch));
    const long libraries = liveLibraries();
    std::atomic<int> wrong{0}, launches{0};
    std::vector<std::thread> threads;
    for (int k = 1; k <= 4; ++k)
        threads.emplace_back([&, k] {
            try {
                for (int round = 0; round < 4; ++round) {
                    const rtc::Kernels own(rtc::compile(add(k), arch));
                    Buffer<int> b(256);
                    for (int n = 0; n < 50; ++n, launches += 2) {
                        own.launch(0, dim3(1), dim3(256), b.stream, b.data, 256);
                        shared.launch(0, dim3(1), dim3(256), b.stream, b.data, 256);
                    }
                    wrong += count(b.get(), 50 * (k + 100)) != 256;
                    wrong += !same(problem.solve(), alone);
                }
            } catch (const std::exception& e) {
                std::printf("  threw: %s\n", e.what());
                ++wrong;
            }
        });
    for (std::thread& t : threads) t.join();
    CHECK(wrong == 0 && launches == 1600 && liveLibraries() == libraries, "%d launches in 4 threads, %d wrong results", launches.load(), wrong.load());
}

// An application can make a context of its own current, and it can reset the device.
HJB_TEST(rtc_follows_the_context) {
    const rtc::Kernels kernels(rtc::compile(add(1), rtc::currentArchitecture()));
    const auto run = [&] {
        Buffer<int> b(256);
        kernels.launch(0, dim3(1), dim3(256), b.stream, b.data, 256);
        return count(b.get(), 1) == 256;
    };
    CHECK(run(), "the context that was current when the kernel was loaded");
    void* const driver = dlopen("libcuda.so.1", RTLD_NOW);
    const auto create = reinterpret_cast<int (*)(void**, unsigned, int)>(dlsym(driver, "cuCtxCreate_v2"));
    const auto destroy = reinterpret_cast<int (*)(void*)>(dlsym(driver, "cuCtxDestroy_v2"));
    void* context = nullptr;
    const bool created = create && destroy && create(&context, 0, 0) == 0;
    CHECK(created && run(), "a context that was made later");
    if (created) destroy(context);   // makes the first one current again
    CHECK(run(), "the first one again");
    cudaDeviceReset();
    CHECK(run(), "after cudaDeviceReset()");
}
