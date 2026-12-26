// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/rtc.hpp"

#include "detail/cuda_error.hpp"
#include "detail/device_headers.hpp"
#include "hjb/version.hpp"

#include <dlfcn.h>
#include <nvrtc.h>
#include <pthread.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <future>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace hjb {
namespace rtc {

namespace {

// ---- NVRTC ---------------------------------------------------------------------

/// Opens the NVRTC of the major CUDA version that the library was built with, whose
/// declarations it uses. The loader decides which minor version that is.
void* openNvrtc() {
    const std::string major = std::to_string(CUDART_VERSION / 1000), minor = std::to_string(CUDART_VERSION / 10 % 100);
    const std::string file = "libnvrtc.so." + major;
    if (void* library = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        // NVRTC opens a second library, but does not search the run path of this program,
        // where the first one may have been found. It takes one that is open already. If
        // there is none, compile() fails with the message of NVRTC.
        int version[2] = {};
        if (void* function = dlsym(library, "nvrtcVersion"))
            reinterpret_cast<decltype(&::nvrtcVersion)>(function)(&version[0], &version[1]);
        dlopen(("libnvrtc-builtins.so." + std::to_string(version[0]) + "." + std::to_string(version[1])).c_str(),
               RTLD_NOW | RTLD_LOCAL);
        return library;
    }
    const char* reason = dlerror();
    throw std::runtime_error(
        "the kernel for this problem has to be compiled, and NVIDIA's run-time compiler cannot be opened (" +
        std::string(reason ? reason : file) + "). It is part of the CUDA toolkit: install the package cuda-nvrtc-" +
        major + "-" + minor + " from NVIDIA's package repository, or the toolkit, and make sure that the loader finds " +
        file + " (ldconfig or LD_LIBRARY_PATH). A saved kernel works without it: write it with Solver::saveKernel() on a "
        "computer that has the compiler, and name the file in SolverOptions::kernel_file");
}

void* nvrtcFunction(const char* name) {
    static void* const library = openNvrtc();   // stays open; after a failure the next call tries again
    void* function = dlsym(library, name);
    if (!function) throw std::runtime_error(std::string("the installed libnvrtc has no function ") + name);
    return function;
}

/// Calls a function of NVRTC, with its declaration from nvrtc.h.
#define HJB_NVRTC(name) reinterpret_cast<decltype(&::name)>(nvrtcFunction(#name))

void check(nvrtcResult result, const char* what) {
    if (result != NVRTC_SUCCESS)
        throw std::runtime_error(std::string("NVRTC error in ") + what + ": " + HJB_NVRTC(nvrtcGetErrorString)(result));
}

/// The code generation options of the library's own kernels, so that a generated kernel
/// computes what one of them would.
constexpr const char* kLanguage = "-std=c++17";
constexpr const char* kFastMath = "-use_fast_math";

std::string architectureName(int architecture) { return "sm_" + std::to_string(architecture); }

struct NvrtcVersion {
    int major = 0, minor = 0;
    NvrtcVersion() { check(HJB_NVRTC(nvrtcVersion)(&major, &minor), "nvrtcVersion"); }
    std::string name() const { return "NVRTC " + std::to_string(major) + "." + std::to_string(minor); }
};

struct Compiled {
    Binary::Kernel kernel;
    std::string log;
};

Compiled compileKernel(const std::string& source, const std::string& expression, int architecture) {
    struct Handle {
        nvrtcProgram program = nullptr;
        ~Handle() { if (program) HJB_NVRTC(nvrtcDestroyProgram)(&program); }
    } handle;
    std::vector<const char*> texts, names;
    for (const DeviceHeader& header : kDeviceHeaders) {
        texts.push_back(header.text);
        names.push_back(header.name);
    }
    check(HJB_NVRTC(nvrtcCreateProgram)(&handle.program, source.c_str(), "kernel.cu", int(texts.size()), texts.data(),
                                        names.data()), "nvrtcCreateProgram");
    check(HJB_NVRTC(nvrtcAddNameExpression)(handle.program, expression.c_str()), "nvrtcAddNameExpression");

    const NvrtcVersion version;
    const std::string target = "-arch=" + architectureName(architecture);
    // By default NVRTC raises the stack limit of the whole process while it compiles, and
    // takes headers from the working directory, which origin() does not cover.
    std::vector<const char*> options = {target.c_str(), kLanguage, kFastMath, "-modify-stack-limit=false",
                                        "-no-source-include"};
    // From 12.9 on it also keeps its output in the driver's cache, a directory in the
    // user's home that all CUDA programs share and that may be on a network, and calls
    // cuInit() for it. A kernel is kept in a file if the user asks for one. Older
    // versions have no cache and reject the option.
    if (version.major > 12 || (version.major == 12 && version.minor >= 9)) options.push_back("-no-cache");
    const nvrtcResult result = HJB_NVRTC(nvrtcCompileProgram)(handle.program, int(options.size()), options.data());

    std::size_t size = 0;
    check(HJB_NVRTC(nvrtcGetProgramLogSize)(handle.program, &size), "nvrtcGetProgramLogSize");
    std::string log(size, '\0');
    if (size > 0) check(HJB_NVRTC(nvrtcGetProgramLog)(handle.program, &log[0]), "nvrtcGetProgramLog");
    log.erase(std::find(log.begin(), log.end(), '\0'), log.end());
    if (result != NVRTC_SUCCESS)
        throw std::runtime_error(version.name() + " could not compile the kernel " + expression + " for " +
                                 architectureName(architecture) + " (" + HJB_NVRTC(nvrtcGetErrorString)(result) + ")" +
                                 (result == NVRTC_ERROR_INVALID_OPTION
                                      ? ". If it does not know this GPU, install a newer CUDA toolkit" : "") +
                                 ":\n" + log);

    const char* name = nullptr;
    check(HJB_NVRTC(nvrtcGetLoweredName)(handle.program, expression.c_str(), &name), "nvrtcGetLoweredName");
    check(HJB_NVRTC(nvrtcGetCUBINSize)(handle.program, &size), "nvrtcGetCUBINSize");
    std::string code(size, '\0');
    check(HJB_NVRTC(nvrtcGetCUBIN)(handle.program, &code[0]), "nvrtcGetCUBIN");
    return {{name, code}, log};
}

/// compileKernel() in a thread of its own. The compiler recurses over nested expressions
/// and ends the process when the stack is full, so it gets more than the default, which
/// depends on the system, and never the stack of the caller.
class Compilation {
public:
    Compilation(const std::string& source, const std::string& expression, int architecture)
        : task_([&source, &expression, architecture] { return compileKernel(source, expression, architecture); }) {
        pthread_attr_t attributes;
        pthread_attr_init(&attributes);
        pthread_attr_setstacksize(&attributes, 64 << 20);
        const auto run = [](void* task) -> void* {
            (*static_cast<std::packaged_task<Compiled()>*>(task))();
            return nullptr;
        };
        const int error = pthread_create(&thread_, &attributes, run, &task_);
        pthread_attr_destroy(&attributes);
        if (error)
            throw std::system_error(error, std::generic_category(), "cannot start a thread with 64 MB of stack for the compiler");
    }
    ~Compilation() { pthread_join(thread_, nullptr); }
    Compilation(const Compilation&) = delete;

    Compiled result() { return task_.get_future().get(); }   // or the exception; once

private:
    std::packaged_task<Compiled()> task_;
    pthread_t thread_;
};

// ---- kernel files ----------------------------------------------------------------

constexpr const char* kFileType = "RealtimeHJB kernel file";

/// FNV-1a, for telling files apart and finding damage; no protection against forgery.
class Hash {
public:
    Hash& add(const std::string& text) {
        for (const char c : text + '\0') value_ = (value_ ^ std::uint8_t(c)) * 0x100000001b3u;
        return *this;
    }
    std::string text() const {
        char digits[17];
        std::snprintf(digits, sizeof digits, "%016llx", static_cast<unsigned long long>(value_));
        return digits;
    }

private:
    std::uint64_t value_ = 0xcbf29ce484222325u;
};

/// Everything that decides the machine code, but for the version of the compiler.
std::string origin(const Program& program, int architecture) {
    Hash hash;
    hash.add(program.source);
    for (const std::string& kernel : program.kernels) hash.add(kernel);
    for (const DeviceHeader& header : kDeviceHeaders) hash.add(header.name).add(header.text);
    return std::string("RealtimeHJB ") + HJB_VERSION_STRING + "\narchitecture " + architectureName(architecture) +
           "\noptions " + kLanguage + " " + kFastMath + "\nsource " + hash.text() + "\n";
}

[[noreturn]] void reject(const std::string& file, const std::string& why) {
    throw std::invalid_argument("kernel file " + file + " " + why +
                                ". Write it again with Solver::saveKernel(), for the same problem, options and GPU");
}

void check(cudaError_t error, const char* what) {
    gpu::checkCuda(error, what, "A kernel runs only on the GPU architecture that it was compiled for");
}

} // namespace

int currentArchitecture() {
    int device = 0, major = 0, minor = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "cudaDeviceGetAttribute");
    return 10 * major + minor;
}

Binary compile(const Program& program, int architecture) {
    Binary binary;
    binary.origin = origin(program, architecture);
    binary.compiler = NvrtcVersion().name();
    // One NVRTC program per kernel, all at once: most of the time is spent on optimising
    // each of them.
    std::deque<Compilation> jobs;
    for (const std::string& kernel : program.kernels) jobs.emplace_back(program.source, kernel, architecture);
    for (Compilation& job : jobs) {
        Compiled compiled = job.result();
        binary.kernels.push_back(std::move(compiled.kernel));
        binary.log += compiled.log;
    }
    return binary;
}

void save(const Binary& binary, const std::string& file) {
    std::string content = std::string(kFileType) + "\n" + binary.origin + binary.compiler + "\n";
    for (const Binary::Kernel& kernel : binary.kernels)
        content += kernel.name + " " + std::to_string(kernel.code.size()) + "\n" + kernel.code + "\n";
    std::ofstream out(file, std::ios::binary);
    out << content << Hash().add(content).text();
    out.close();   // flushes, so that a full disk is noticed
    if (!out) throw std::runtime_error("cannot write the kernel file " + file);
}

Binary load(const std::string& file, const Program& program, int architecture) {
    std::ifstream in(file, std::ios::binary);
    std::ostringstream bytes;
    if (!in || !(bytes << in.rdbuf())) reject(file, "cannot be read");
    std::string content = bytes.str();
    if (content.rfind(std::string(kFileType) + "\n", 0) != 0) reject(file, "is not a kernel file");
    const std::string checksum = content.substr(content.size() - std::min<std::size_t>(content.size(), 16));
    content.resize(content.size() - checksum.size());
    if (Hash().add(content).text() != checksum) reject(file, "is damaged or incomplete");

    Binary binary;
    binary.origin = origin(program, architecture);
    std::istringstream found(content), needed(binary.origin);
    std::string line, wanted;
    std::getline(found, line);
    while (std::getline(needed, wanted))
        if (!std::getline(found, line) || line != wanted)
            reject(file, "was made for something else: it has \"" + line + "\", needed is \"" + wanted + "\"");
    std::getline(found, binary.compiler);
    for (std::size_t k = 0; k < program.kernels.size(); ++k) {
        Binary::Kernel kernel;
        std::size_t size = 0;
        if (!(found >> kernel.name >> size) || size > content.size()) reject(file, "is damaged or incomplete");
        kernel.code.resize(size);
        if (!found.ignore().read(&kernel.code[0], std::streamsize(size))) reject(file, "is damaged or incomplete");
        binary.kernels.push_back(std::move(kernel));
    }
    return binary;
}

Kernels::Kernels(const Binary& binary) {
    const std::string loading = "loading a kernel made by " + binary.compiler;
    const char* const what = loading.c_str();
    for (const Binary::Kernel& kernel : binary.kernels) {
        kernels_.push_back({});
        Loaded& loaded = kernels_.back();
        cudaLibrary_t library = nullptr;
        check(cudaLibraryLoadData(&library, kernel.code.data(), nullptr, nullptr, 0, nullptr, nullptr, 0), what);
        loaded.library.reset(library);
        check(cudaLibraryGetKernel(&loaded.kernel, library, kernel.name.c_str()), what);
        // The first query loads the code on the device, which would otherwise happen at
        // the first launch. The end of the parameters is an invalid value.
        std::size_t offset = 0, size = 0;
        cudaError_t error;
        while ((error = cudaFuncGetParamInfo(loaded.kernel, loaded.parameters.size(), &offset, &size)) == cudaSuccess)
            loaded.parameters.push_back(size);
        if (error != cudaErrorInvalidValue) check(error, what);
        cudaGetLastError();
    }
}

void Kernels::launch(std::size_t kernel, dim3 blocks, dim3 block, cudaStream_t stream, void** args,
                     const std::size_t* sizes, std::size_t count) const {
    const Loaded& loaded = kernels_.at(kernel);
    // CUDA copies as many bytes as the kernel expects from wherever the pointers point.
    if (!std::equal(sizes, sizes + count, loaded.parameters.begin(), loaded.parameters.end())) {
        std::string message = "kernel " + std::to_string(kernel) + " takes arguments of ";
        for (const std::size_t size : loaded.parameters) message += std::to_string(size) + " ";
        message += "bytes, but is launched with ";
        for (std::size_t k = 0; k < count; ++k) message += std::to_string(sizes[k]) + " ";
        throw std::logic_error(message + "bytes");
    }
    check(cudaLaunchKernel(loaded.kernel, blocks, block, args, 0, stream), "launching a kernel");
}

} // namespace rtc
} // namespace hjb
