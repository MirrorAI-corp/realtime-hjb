// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// A kernel of the application that writes to a bad address makes every later CUDA call
// of the process fail. That must come out as an exception, not as a result or a crash.
// A program of its own, because nothing works after it.

#include "harness.hpp"

#include "detail/rtc.hpp"

#include <hjb/error.hpp>

using namespace test;
namespace rtc = hjb::rtc;

HJB_TEST(after_a_device_fault) {
    const int arch = rtc::currentArchitecture();
    const rtc::Binary binary = rtc::compile({"__global__ void write(int* p) { p[0] = 1; }", {"write"}}, arch);
    const rtc::Kernels kernels(binary);
    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    const auto code = [](auto&& fn) {
        try { fn(); } catch (const hjb::CudaError& e) { std::printf("  %s\n", e.what()); return e.code(); }
        return 0;
    };
    int* const nowhere = nullptr;
    kernels.launch(0, dim3(1), dim3(1), stream, nowhere);
    CHECK(cudaStreamSynchronize(stream) == cudaErrorIllegalAddress, "the fault");
    CHECK(code([&] { kernels.launch(0, dim3(1), dim3(1), stream, nowhere); }) == cudaErrorIllegalAddress, "launch throws");
    CHECK(code([&] { rtc::Kernels again(binary); }) == cudaErrorIllegalAddress, "loading throws");
    CHECK(rtc::compile({"__global__ void other(int* p) { p[0] = 2; }", {"other"}}, arch).kernels.size() == 1, "compiling works");
}
