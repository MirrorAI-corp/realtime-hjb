// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/backend.hpp"
#include "detail/launch.hpp"
#include "detail/rtc.hpp"
#include "detail/session.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace hjb {
namespace detail {

namespace {

std::string gigabytes(double bytes) { return number(std::ceil(bytes / 1e7) / 100) + " GB"; }

/// The memory in bytes that can be allocated on the GPU. One that shares the memory of the
/// computer can also have what Linux uses to keep files, which CUDA counts as taken.
double freeMemory() {
    std::size_t free = 0, total = 0;
    gpu::checkCuda(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    int device = 0, integrated = 0;
    gpu::checkCuda(cudaGetDevice(&device), "cudaGetDevice");
    gpu::checkCuda(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device), "cudaDeviceGetAttribute");
    std::ifstream info("/proc/meminfo");
    double available = 0.0;   // in kB
    for (std::string word; integrated && info >> word;)
        if (word == "MemAvailable:") info >> available;
    return std::max(double(free), 1024 * available);
}

/// Throws CudaError if there is less free memory than a solve needs. The first allocations
/// would succeed otherwise, and the message of the last would not say what to do.
void checkMemory(double needed, const Grid& grid, bool single_precision) {
    const double free = freeMemory();
    if (needed <= free) return;
    std::string points;
    for (int d = 0; d < grid.dim; ++d) points += (d ? " x " : "") + std::to_string(grid.N[std::size_t(d)]);
    const double keep = std::pow(free / needed, 1.0 / grid.dim);
    throw CudaError("a solve on a grid of " + points + " points needs " + gigabytes(needed) + " of memory on the GPU, and " +
                    gigabytes(free) + " are free. Use at most " + number(std::floor(100 * keep)) +
                    " % of the points on every axis" + (single_precision ? "" : ", or Precision::FP32, which needs half as much"),
                    int(cudaErrorMemoryAllocation));
}

template <typename T, int D>
class GpuBackend : public SolverBackend {
public:
    GpuBackend(const Question& question, const Grid& grid, int order, const SolverOptions& options)
        : question_(question), order_(order), source_(question, options.precision, order), view_(gridView<T, D>(grid)),
          shape_(launchShape(view_)) {
        checkCoordinates<T>(grid);
        const std::size_t cells = std::size_t(view_.cells);
        const bool arrivals = question.reach && question.tube, settles = !question.moving;
        std::vector<std::size_t> sizes;
        for (const KernelSource::Table& t : source_.tables) {
            sizes.push_back(1);
            for (int d = 0; d < D; ++d) sizes.back() *= t.axes >> d & 1 ? std::size_t(view_.N[d]) : 1;
        }
        for (const int f : source_.fields) sizes.push_back(question.fields[std::size_t(f)]->values.size());
        double needed = double(cells) * ((order == 5 ? 3 : 2) + arrivals + settles);
        for (const std::size_t n : sizes) needed += double(n);
        const int architecture = rtc::currentArchitecture();
        checkMemory(needed * sizeof(T), grid, sizeof(T) == sizeof(float));

        const rtc::Program program{source_.text, source_.kernels};
        binary_ = options.kernel_file.empty() ? rtc::compile(program, architecture)
                                              : rtc::load(options.kernel_file, program, architecture);
        kernels_ = std::make_unique<rtc::Kernels>(binary_);
        session_ = std::make_unique<gpu::Session>();
        v_ = session_->alloc<T>(cells);
        y1_ = session_->alloc<T>(cells);
        if (order == 5) y2_ = session_->alloc<T>(cells);
        if (arrivals) arrival_ = session_->alloc<T>(cells);
        if (settles) {
            before_ = session_->alloc<T>(cells);
            moved_ = session_->alloc<unsigned>(1);
        }
        for (const std::size_t n : sizes) tables_.push_back(session_->alloc<T>(n));

        // The system: see KernelSource for its members.
        offsets_[0] = tables_.size() * sizeof(T*);
        for (int k = 0; k < kSets; ++k) offsets_[k + 1] = offsets_[k] + source_.numbers[k].size() * sizeof(T);
        std::size_t bytes = offsets_[kSets] + (std::size_t(D) + 1 + (question.wall ? 3 : 0)) * sizeof(T);
        if (!tables_.empty()) bytes = (bytes + sizeof(T*) - 1) / sizeof(T*) * sizeof(T*);
        system_.resize(bytes);
        if (!tables_.empty()) std::memcpy(system_.data(), tables_.data(), offsets_[0]);
    }

    void load(const NodeSearch& nodes, std::uint64_t parameters, bool fields) override {
        values_ = nodes.values();
        std::size_t next = 0;
        for (const KernelSource::Table& t : source_.tables) {
            T* const table = tables_[next++];
            const Dependence& d = t.formula.entries()[std::size_t(t.formula.results()[0])].dependence;
            if (loaded_ && !(d.parameters & parameters) && !(d.fields && fields)) continue;
            const std::vector<double> values = nodes.table(t.formula, t.axes);
            session_->write(table, values.data(), values.size());
        }
        for (const int f : source_.fields) {
            T* const table = tables_[next++];
            if (loaded_ && !fields) continue;
            session_->write(table, values_.fields[f], question_.fields[std::size_t(f)]->values.size());
        }
        loaded_ = true;
    }

    void start(const Schedule& schedule, const Tuning& tuning) override {
        schedule_ = schedule;
        now_ = 0.0;
        std::vector<double> numbers_of_sets(tuning.epsilon, tuning.epsilon + D);
        numbers_of_sets.push_back(tuning.target_room);
        if (question_.wall) numbers_of_sets.insert(numbers_of_sets.end(), {tuning.wall_slope, tuning.wall_room, tuning.wall_depth});
        put(offsets_[kSets], numbers_of_sets);
        const StageNumbers<T> numbers = startNumbers<T>(schedule);
        putNumbers(numbers, false);
        launch(0, v_, arrival_, numbers);
    }

    int advance(double to) override {
        const int steps = march(schedule_, now_, to, v_, y1_, y2_,
                                [&](int stage, const T* src, const T* vold, T* out, const StageNumbers<T>& numbers) {
            putNumbers(numbers, true);
            launch(stage, src, vold, out, arrival_, numbers);
        });
        now_ = to;
        return steps;
    }

    void remember() override { session_->copyOnDevice(before_, v_, std::size_t(view_.cells)); }
    double movement(double step, Movement what) override {
        unsigned bits = 0;
        session_->uploadRaw(moved_, &bits, 1);
        const T* const v = v_;
        const T* const before = before_;
        kernels_->launch(source_.kernels.size() - 1, shape_.blocks, shape_.block, session_->stream(), view_, v, before,
                         T(step), int(what), moved_);
        session_->downloadRaw(&bits, moved_, 1);
        float moved = 0;
        std::memcpy(&moved, &bits, sizeof moved);
        return double(moved);
    }

    std::size_t values(std::vector<double>& out, double& largest) override { return session_->download(out, v_, std::size_t(view_.cells), &largest); }
    void arrivals(std::vector<double>& out) override { session_->download(out, arrival_, std::size_t(view_.cells)); }
    const KernelSource* source() const override { return &source_; }
    void saveKernel(const std::string& file) const override { rtc::save(binary_, file); }

private:
    void put(std::size_t offset, const std::vector<double>& numbers) {
        for (const double value : numbers) {
            const T converted = T(value);
            std::memcpy(&system_[offset], &converted, sizeof(T));
            offset += sizeof(T);
        }
    }
    /// Puts the numbers for the times of a stage into the system: all, or those that change.
    void putNumbers(const StageNumbers<T>& stage, bool only_moving) {
        for (int k = 0; k < kSets; ++k) {
            const KernelSource::Numbers& numbers = source_.numbers[k];
            if (only_moving && !numbers.moving()) continue;
            Point p = values_;
            p.t = double(k == 1 || k == 2 ? stage.t_value : stage.t_from);   // the sets, or the rates
            put(offsets_[k], numbers.at(p));
        }
    }

    /// Launches a kernel of stage.hpp, whose second argument is the system.
    template <class... Args>
    void launch(int kernel, const Args&... args) {
        const void* pointers[] = {&view_, system_.data(), &args...};
        const std::size_t sizes[] = {sizeof view_, system_.size(), sizeof args...};
        kernels_->launch(std::size_t(kernel), shape_.blocks, shape_.block, session_->stream(), const_cast<void**>(pointers), sizes,
                         sizeof...(args) + 2);
    }

    const Question& question_;
    const int order_;
    const KernelSource source_;
    const GridView<T, D> view_;
    const LaunchShape shape_;
    rtc::Binary binary_;
    std::unique_ptr<rtc::Kernels> kernels_;       // before the session, which waits for them to finish
    std::unique_ptr<gpu::Session> session_;
    T *v_ = nullptr, *y1_ = nullptr, *y2_ = nullptr, *arrival_ = nullptr, *before_ = nullptr;
    unsigned* moved_ = nullptr;
    std::vector<T*> tables_;                      // KernelSource::tables, then KernelSource::fields
    std::vector<char> system_;                    // the bytes of the system
    static constexpr int kSets = KernelSource::kSets;
    std::size_t offsets_[kSets + 1];              // where KernelSource::numbers begin in it, and where they end
    Point values_;
    bool loaded_ = false;
    Schedule schedule_{};
    double now_ = 0.0;
};

template <typename T>
std::unique_ptr<SolverBackend> make(const Question& question, const Grid& grid, int order, const SolverOptions& options) {
    switch (grid.dim) {
        case 1: return std::make_unique<GpuBackend<T, 1>>(question, grid, order, options);
        case 2: return std::make_unique<GpuBackend<T, 2>>(question, grid, order, options);
        case 3: return std::make_unique<GpuBackend<T, 3>>(question, grid, order, options);
        case 4: return std::make_unique<GpuBackend<T, 4>>(question, grid, order, options);
        case 5: return std::make_unique<GpuBackend<T, 5>>(question, grid, order, options);
        default: return std::make_unique<GpuBackend<T, 6>>(question, grid, order, options);
    }
}

} // namespace

std::unique_ptr<SolverBackend> makeGpuBackend(const Question& question, const Grid& grid, int order, const SolverOptions& options) {
    return options.precision == Precision::FP64 ? make<double>(question, grid, order, options)
                                                : make<float>(question, grid, order, options);
}

} // namespace detail
} // namespace hjb
