// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// A computer without NVIDIA's run-time compiler and, as CMakeLists.txt hides the
// GPUs, without a GPU. The linker option --wrap sends the library's dlopen() here.

#include "harness.hpp"

#include "detail/rtc.hpp"

#include <hjb/error.hpp>

#include <cstring>

using namespace test;
namespace rtc = hjb::rtc;

namespace {
bool missing = false;
std::string opened;
}

extern "C" {
void* __real_dlopen(const char*, int);
void* __wrap_dlopen(const char* file, int flags) {
    opened += std::string(file) + "\n";
    return __real_dlopen(missing && std::strstr(file, "libnvrtc") ? "libnvrtc_that_is_not_there.so" : file, flags);
}
}

HJB_TEST(without_the_compiler) {
    const rtc::Program program{"__global__ void k(int* p) { p[0] = 1; }", {"k"}};
    std::string message = "no exception";
    missing = true;
    try { rtc::compile(program, 89); } catch (const std::runtime_error& e) { message = e.what(); }
    missing = false;
    for (const char* part : {"cuda-nvrtc-", "not_there.so", "LD_LIBRARY_PATH", "SolverOptions::kernel_file"})
        CHECK(message.find(part) != std::string::npos, "the message names %s", part);
    std::printf("  %s\n", message.c_str());
    CHECK(rtc::compile(program, 89).kernels.size() == 1, "works once the compiler is there");
    CHECK(opened.find("libnvrtc-builtins.so.") != std::string::npos, "opens the second library of the compiler too");
}

HJB_TEST(without_a_gpu) {
    const rtc::Binary binary = rtc::compile({"__global__ void k(int* p) { p[0] = 1; }", {"k"}}, 89);
    CHECK(throws<hjb::CudaError>([] { rtc::currentArchitecture(); }), "there is no architecture to compile for");
    CHECK(throws<hjb::CudaError>([&] { rtc::Kernels kernels(binary); }), "a kernel cannot be loaded");
}
