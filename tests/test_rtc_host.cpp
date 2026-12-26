// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Run-time compilation and kernel files, as far as they need no GPU. NVRTC compiles
// without one. It must be installed, as it is with the toolkit that built this.

#include "harness.hpp"

#include "detail/device_headers.hpp"
#include "detail/rtc.hpp"

#include <dlfcn.h>
#include <malloc.h>
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <thread>

using namespace test;
namespace rtc = hjb::rtc;

namespace {

constexpr int kArch = 89;   // any that every supported NVRTC knows

const rtc::Program kScale{"template <typename T, int N> __global__ void scale(T* p) { p[threadIdx.x] *= T(N); }\n",
                          {"scale<float, 2>", "scale<double, 3>"}};

/// What rtc::compile() throws, or "" if it does not.
std::string compileError(const rtc::Program& program, int architecture = kArch) {
    try { rtc::compile(program, architecture); } catch (const std::runtime_error& e) { return e.what(); }
    return "";
}


bool same(const rtc::Binary& a, const rtc::Binary& b) {
    bool equal = a.origin == b.origin && a.compiler == b.compiler && a.kernels.size() == b.kernels.size();
    for (std::size_t k = 0; equal && k < a.kernels.size(); ++k)
        equal = a.kernels[k].name == b.kernels[k].name && a.kernels[k].code == b.kernels[k].code;
    return equal;
}

std::string readFile(const std::string& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// A file that is removed when the test ends.
struct File {
    std::string name;
    explicit File(const std::string& n) : name(n) {}
    ~File() { std::remove(name.c_str()); }
    void write(const std::string& content) const { std::ofstream(name, std::ios::binary) << content; }
};

} // namespace

HJB_TEST(rtc_compiles_every_kernel) {
    const rtc::Binary b = rtc::compile(kScale, kArch);
    CHECK(b.kernels.size() == 2 && b.log.empty(), "%d kernels, compiler messages: \"%s\"", int(b.kernels.size()), b.log.c_str());
    for (const auto& k : b.kernels)
        CHECK(k.code.compare(0, 4, "\x7f" "ELF") == 0 && contains(k.code, k.name), "%s, %d bytes", k.name.c_str(), int(k.code.size()));
    CHECK(contains(b.kernels[0].name, "If") && contains(b.kernels[1].name, "Id"), "in the order of the request");
    CHECK(same(b, rtc::compile(kScale, kArch)), "the same program gives the same code");
    const std::string unused = "template <int N> __global__ void k(int* p) { p[0] = N; }\n__device__ void never_called(int* p) { int never_used; p[0] = 1; }";
    const std::string one = rtc::compile({unused, {"k<1>"}}, kArch).log, two = rtc::compile({unused, {"k<1>", "k<2>"}}, kArch).log;
    CHECK(contains(one, "never_used") && two == one + one, "the warnings of every kernel are kept: %s", one.substr(0, 60).c_str());
}

// Generated kernels have to compute what the kernels of the library compute, which are
// built as C++17 with --use_fast_math.
HJB_TEST(rtc_uses_the_options_of_the_library) {
    const rtc::Program p{R"(
#if __cplusplus != 201703L
#error language
#endif
#if !__CUDA_FTZ || __CUDA_PREC_DIV || __CUDA_PREC_SQRT
#error fast math
#endif
__global__ void k(int* p) { p[0] = 1; })", {"k"}};
    const std::string error = compileError(p);
    CHECK(error.empty(), "C++17 with fast math %s", error.c_str());
}

HJB_TEST(rtc_finds_the_embedded_headers) {
    // Set by ctest. This program also runs where there is no source tree, as in the container image.
    const char* const sources = std::getenv("HJB_TEST_SOURCES");
    if (!sources) std::printf("  HJB_TEST_SOURCES is not set: no comparison with the source tree\n");
    for (const rtc::DeviceHeader& h : rtc::kDeviceHeaders) {
        if (sources) CHECK(readFile(std::string(sources) + h.name) == h.text, "%s is embedded as it is in the source tree", h.name);
        const std::string include = std::string("#include \"") + h.name + "\"\n";
        const std::string error = compileError({include + "__global__ void k(int* p) { p[0] = 1; }", {"k"}});
        CHECK(error.empty(), "%s compiles %s", h.name, error.c_str());
    }
    const std::string error = compileError({"#include \"detail/nothing.hpp\"\n__global__ void k(int* p) { p[0] = 1; }", {"k"}});
    CHECK(contains(error, "detail/nothing.hpp"), "an unknown header: %s", error.c_str());
    // A kernel file would not notice that a header on the disk has changed.
    const File on_disk("rtc_on_disk.hpp");
    on_disk.write("#define ON_DISK 1\n");
    CHECK(contains(compileError({"#include \"rtc_on_disk.hpp\"\n__global__ void k(int* p) { p[0] = ON_DISK; }", {"k"}}), "rtc_on_disk.hpp"),
          "a header in the working directory is not used");
}

HJB_TEST(rtc_reports_compile_errors) {
    std::string error = compileError({"__global__ void k(int* p) { p[0] = undefined_name; }", {"k"}});
    CHECK(contains(error, "undefined_name") && contains(error, "NVRTC ") && contains(error, "sm_89"), "%s", error.c_str());
    error = compileError({kScale.source, {"scale<float, 2>", "scale<float>"}});
    CHECK(contains(error, "scale<float>"), "the second kernel fails: %s", error.c_str());
    error = compileError(kScale, 999);
    CHECK(contains(error, "sm_999") && contains(error, "newer CUDA toolkit"), "%s", error.c_str());
}

// Neither the stack limit of the process nor the driver is any business of a compiler.
// NVRTC changes the first and starts the second unless it is told not to.
HJB_TEST(rtc_leaves_the_process_alone) {
    rlimit before;
    getrlimit(RLIMIT_STACK, &before);
    const rlimit low{std::min<rlim_t>(before.rlim_cur, 4 << 20), before.rlim_max};
    CHECK(setrlimit(RLIMIT_STACK, &low) == 0 && low.rlim_cur != low.rlim_max, "a stack limit that can be raised");
    std::atomic<bool> done{false};
    std::thread compile([&] { compileError(kScale); done = true; });
    int changed = 0, looks = 0;
    for (; !done; ++looks) {
        rlimit now;
        getrlimit(RLIMIT_STACK, &now);
        changed += now.rlim_cur != low.rlim_cur;
    }
    compile.join();
    setrlimit(RLIMIT_STACK, &before);
    CHECK(changed == 0 && looks > 100, "the stack limit was different at %d of %d looks", changed, looks);
    void* const driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    CHECK(driver == nullptr, "the CUDA driver library is not loaded");
}

HJB_TEST(rtc_compiles_in_several_threads) {
    constexpr int kThreads = 6;
    std::vector<rtc::Program> programs;
    std::vector<rtc::Binary> alone;
    for (int k = 0; k < kThreads; ++k) {
        programs.push_back({kScale.source, {"scale<float, " + std::to_string(k) + ">", "scale<double, 5>"}});
        alone.push_back(rtc::compile(programs[k], kArch));
    }
    std::atomic<int> wrong{0};
    std::vector<std::thread> threads;
    for (int k = 0; k < kThreads; ++k)
        threads.emplace_back([&, k] {
            for (int round = 0; round < 5; ++round) {
                try { wrong += !same(rtc::compile(programs[k], kArch), alone[k]); } catch (const std::exception&) { ++wrong; }
                wrong += compileError({"__global__ void k() { oops; }", {"k"}}).empty();
            }
        });
    for (std::thread& t : threads) t.join();
    CHECK(wrong == 0, "%d threads, 5 rounds with one failure each, %d wrong", kThreads, wrong.load());
}

// The compiler recurses over nested expressions. Without enough stack the whole process
// crashes: 2000 levels need more than the usual 8 MB of a thread, and the threads of an
// application can have less.
HJB_TEST(rtc_compiles_for_a_caller_with_a_small_stack) {
    std::string nested = "p[0]";
    for (int k = 0; k < 5000; ++k) nested = "(2 * " + nested + " + 1)";
    static std::string error;
    static rtc::Program program;
    program = {"__global__ void k(float* p) { p[0] = " + nested + "; }", {"k"}};
    pthread_attr_t small;
    pthread_attr_init(&small);
    pthread_attr_setstacksize(&small, 256 << 10);
    pthread_t caller;
    const bool started = pthread_create(&caller, &small, [](void*) -> void* { error = compileError(program); return nullptr; }, nullptr) == 0;
    if (started) pthread_join(caller, nullptr);
    pthread_attr_destroy(&small);
    CHECK(started && error.empty(), "5000 nested expressions, called with a stack of 256 kB %s", error.c_str());
}

HJB_TEST(rtc_compiler_thread_does_not_start) {
    rtc::compile(kScale, kArch);   // opens the libraries of the compiler
    std::ifstream statm("/proc/self/statm");
    rlim_t pages = 0;
    statm >> pages;
    rlimit before;
    getrlimit(RLIMIT_AS, &before);
    const rlimit low{pages * rlim_t(sysconf(_SC_PAGESIZE)) + (16 << 20), before.rlim_max};   // no room for its stack
    setrlimit(RLIMIT_AS, &low);
    const std::string error = compileError(kScale);
    setrlimit(RLIMIT_AS, &before);
    CHECK(contains(error, "thread"), "%s", error.c_str());
}

#if __GLIBC_PREREQ(2, 33)   // the first with mallinfo2()
HJB_TEST(rtc_compiler_releases_its_memory) {
    const auto grown = [] {   // over 50 failures: they are quick and leave by an exception
        const std::size_t before = mallinfo2().uordblks;
        for (int n = 0; n < 50; ++n) compileError({"__global__ void k() { oops; }", {"k"}});
        return (long(mallinfo2().uordblks) - long(before)) / 1024;
    };
    grown();   // what the compiler keeps from its first use
    const long kilobytes = grown();
    CHECK(kilobytes < 100, "the heap grew by %ld kB", kilobytes);
}
#endif

HJB_TEST(rtc_kernel_file_round_trip) {
    const File file("rtc_round_trip.kernel");
    const rtc::Binary b = rtc::compile(kScale, kArch);
    rtc::save(b, file.name);
    CHECK(same(rtc::load(file.name, kScale, kArch), b), "%d bytes: the same kernels", int(readFile(file.name).size()));
    CHECK(throws<std::runtime_error>([&] { rtc::save(b, "no/such/directory/file"); }), "a directory that does not exist");
    const rtc::Binary small{b.origin, b.compiler, {}, ""};   // fits a file buffer, so only closing the file writes it
    for (const rtc::Binary& any : {b, small})
        CHECK(throws<std::runtime_error>([&] { rtc::save(any, "/dev/full"); }), "a full disk, %d kernels", int(any.kernels.size()));
}

// A kernel for something else would run and give an answer to another question.
HJB_TEST(rtc_kernel_file_for_something_else) {
    const File file("rtc_other.kernel");
    const rtc::Binary b = rtc::compile(kScale, kArch);
    rtc::save(b, file.name);
    const auto refuses = [&](const rtc::Program& program, int architecture, const std::string& part) {
        return rejects([&] { rtc::load(file.name, program, architecture); }, part);
    };
    CHECK(refuses(kScale, 110, "\"architecture sm_89\", needed is \"architecture sm_110\""), "another GPU");
    rtc::Program other = kScale;
    other.source += " ";
    CHECK(refuses(other, kArch, "source "), "another source");
    other = kScale;
    other.kernels[1] = "scale<double, 4>";
    CHECK(refuses(other, kArch, "source "), "another kernel");
    other = kScale;
    other.kernels.pop_back();
    CHECK(refuses(other, kArch, "source "), "fewer kernels");
    // FNV-1a over everything that goes into the compiler, computed here again.
    std::uint64_t hash = 0xcbf29ce484222325u;
    const auto add = [&](const std::string& text) {
        for (std::size_t i = 0; i <= text.size(); ++i) hash = (hash ^ std::uint8_t(text.c_str()[i])) * 0x100000001b3u;
    };
    add(kScale.source);
    for (const std::string& kernel : kScale.kernels) add(kernel);
    for (const rtc::DeviceHeader& h : rtc::kDeviceHeaders) { add(h.name); add(h.text); }
    char expected[32];
    std::snprintf(expected, sizeof expected, "source %016llx\n", static_cast<unsigned long long>(hash));
    CHECK(contains(b.origin, expected), "the hash covers the source, the kernels and the embedded headers");
    for (const char* line : {"RealtimeHJB " HJB_VERSION_STRING, "options -std=c++17"}) {   // from another version of the library
        rtc::Binary old = b;
        const std::size_t at = old.origin.find(line);
        CHECK(at != std::string::npos, "the file states \"%s\"", line);
        old.origin.insert(at + std::string(line).size(), "1");
        rtc::save(old, file.name);
        CHECK(refuses(kScale, kArch, std::string(line) + "1"), "\"%s1\"", line);
    }
}

HJB_TEST(rtc_kernel_file_damaged) {
    const File file("rtc_damaged.kernel");
    const rtc::Binary b = rtc::compile(kScale, kArch);
    rtc::save(b, file.name);
    const std::string good = readFile(file.name);
    const auto refuses = [&](const std::string& content, const std::string& part) {
        file.write(content);
        return rejects([&] { rtc::load(file.name, kScale, kArch); }, part);
    };
    int tried = 0, accepted = 0;
    const std::size_t head = good.find("\x7f" "ELF") + 8, type = good.find('\n');
    for (std::size_t i = 0; i < good.size(); i += i < head ? 1 : 97) {
        const std::string why = i <= type ? "is not a kernel file" : "is damaged or incomplete";
        std::string bad = good;
        bad[i] = char(bad[i] ^ 1);
        accepted += !refuses(bad, why);
        accepted += !refuses(good.substr(0, i), i == 0 ? "cannot be read" : why);
        tried += 2;
    }
    CHECK(accepted == 0, "one bit changed or cut short: %d of %d files accepted", accepted, tried);
    CHECK(refuses(good + "x", "damaged") && refuses("", "cannot be read"), "one byte too many, an empty file");
    CHECK(rejects([&] { rtc::load("no_such.kernel", kScale, kArch); }, "cannot be read"), "no file");
    CHECK(rejects([&] { rtc::load(".", kScale, kArch); }, "cannot be read"), "a directory");
    // The checksum is right here, so only the sizes can tell.
    for (const char* name : {"a 99999999999999999999", "a 18446744073709551615", "a -1", "a 99999", "a 5000", "a", "a b"}) {
        rtc::Binary forged = b;
        forged.kernels.back().name = name;
        rtc::save(forged, file.name);
        const bool plain = !std::strchr(name, ' ');   // a name that fits is no damage
        CHECK(plain != rejects([&] { rtc::load(file.name, kScale, kArch); }, "damaged"), "a kernel called \"%s\"", name);
    }
    rtc::Binary fewer = b;
    fewer.kernels.pop_back();
    rtc::save(fewer, file.name);
    CHECK(rejects([&] { rtc::load(file.name, kScale, kArch); }, "damaged"), "a kernel is missing");
}
