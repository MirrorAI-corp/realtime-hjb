// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// GPU kernels that are compiled while the program runs, with NVIDIA's run-time
/// compiler NVRTC.
///
///     const rtc::Program program{source, {"stage_kernel<System, 5, 1>"}};
///     const rtc::Binary binary = rtc::compile(program, rtc::currentArchitecture());
///     const rtc::Kernels kernels(binary);
///     kernels.launch(0, blocks, block, stream, grid, system, v, out);
///
/// libnvrtc is opened at the first compile() and is not linked, so everything else
/// works on a computer without it, also a kernel file.
///
/// Loading and launching use the CUDA runtime rather than the driver API. A runtime
/// library belongs to no context: it follows the caller to the device and context of
/// each launch and survives cudaDeviceReset(). A driver module would have to be loaded,
/// kept and released for every context, and libcuda opened by hand. A launch costs the
/// same.
///
/// All functions can be called from several threads at once.

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace hjb {
namespace rtc {

/// Source code and the kernels wanted from it, written as in C++ and with their
/// template arguments. The source can include the device headers of the library by
/// their path under src/ (HJB_RTC_HEADERS in CMakeLists.txt), and nothing else. (The
/// compiler would also read a header with an absolute path, but a kernel file does not
/// notice when that one changes.)
///
/// Write long formulas as a list of statements. The compiler recurses over nested
/// expressions, and at some ten thousand levels it overflows its stack, which ends the
/// process.
struct Program {
    std::string source;
    std::vector<std::string> kernels;
};

/// Machine code for one GPU architecture.
struct Binary {
    struct Kernel {
        std::string name;   ///< in the machine code
        std::string code;
    };
    std::string origin;     ///< what it was made from and for, one property per line
    std::string compiler;
    std::vector<Kernel> kernels;   ///< in the order of Program::kernels
    std::string log;        ///< warnings of the compiler; not saved
};

/// The architecture of the calling thread's current device, for example 89 for sm_89.
/// Throws CudaError without a device.
int currentArchitecture();

/// Compiles a program. Needs no GPU. Throws std::runtime_error if NVRTC is not
/// installed or does not know the architecture, or with the messages of the compiler.
Binary compile(const Program& program, int architecture);

void save(const Binary& binary, const std::string& file);

/// Reads the file of save() instead of compiling. Throws std::invalid_argument if it
/// is damaged or was not made from this program, for this architecture, by this version
/// of the library. The file is code: it must come from a source you trust.
Binary load(const std::string& file, const Program& program, int architecture);

/// Kernels ready to be launched. They are loaded on the current device by the
/// constructor, not by the first launch.
class Kernels {
public:
    explicit Kernels(const Binary& binary);

    /// Launches a kernel, by its position in Program::kernels, with blocks.x * blocks.y *
    /// blocks.z blocks of block.x * block.y * block.z threads. The arguments must have
    /// the types of the kernel's parameters. Throws CudaError, and std::logic_error if
    /// the number or the size of the arguments is wrong.
    ///
    /// The kernels must have finished before this object is destroyed.
    template <class... Args>
    void launch(std::size_t kernel, dim3 blocks, dim3 block, cudaStream_t stream, const Args&... args) const {
        static_assert(sizeof...(Args) > 0 && (std::is_trivially_copyable<Args>::value && ...),
                      "a kernel takes its arguments as plain bytes");
        const void* pointers[] = {&args...};
        const std::size_t sizes[] = {sizeof(Args)...};
        launch(kernel, blocks, block, stream, const_cast<void**>(pointers), sizes, sizeof...(Args));
    }

    /// The same with `count` arguments of `sizes` bytes, for types that only the kernel knows.
    void launch(std::size_t kernel, dim3 blocks, dim3 block, cudaStream_t stream, void** args,
                const std::size_t* sizes, std::size_t count) const;

private:
    struct Unload { void operator()(cudaLibrary_t library) const { cudaLibraryUnload(library); } };
    struct Loaded {
        std::unique_ptr<std::remove_pointer_t<cudaLibrary_t>, Unload> library;
        cudaKernel_t kernel = nullptr;
        std::vector<std::size_t> parameters;   // sizes in bytes
    };

    std::vector<Loaded> kernels_;
};

} // namespace rtc
} // namespace hjb
