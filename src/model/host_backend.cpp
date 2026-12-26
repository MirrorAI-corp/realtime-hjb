// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/backend.hpp"
#include "detail/host_loop.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace hjb {
namespace detail {

namespace {

/// A Question as a system for stage.hpp, computed from the formulas of its Game.
template <int D, int MEANING, bool TUBE, bool WALL>
struct FormulaSystem : SystemDefaults<double, D, MEANING> {
    static constexpr bool kTube = TUBE, kConstrained = WALL, kRidges = true;
    const Question* question;
    const Tape* sets;
    unsigned limited;      // a bit for each state with limits
    Point values;          // of the parameters and tables
    Tuning tuning;

    double epsilon(int d) const { return tuning.epsilon[d]; }
    double rhs(const GridView<double, D>& g, const Cell<D>& c, double t, const double* dc, const double* hj) const {
        double x[D], p[D], alpha[D], dissipation = 0.0;
        int side[D], end[D];
        const Point at = pointAt(g, c, t, x);
        findEnds(g, c, side, end);
        question->game.dissipation(at, alpha);
        for (int d = 0; d < D; ++d) {
            p[d] = dc[d] - side[d] * hj[d];   // at a limit the derivative from inside, as in keepInside()
            if (!side[d]) dissipation += alpha[d] * hj[d];
        }
        return question->game.hamiltonian(at, p, side) + dissipation;
    }
    bool onlyAtEdges() const { return question->onlyEdgesMatter(); }
    template <bool EDGES>
    double ridges(const GridView<double, D>& g, const Cell<D>& c, double t, const double* dc, const double* hj, const double* near_dc, const double* near_hj,
                  const Ridges<double>& asked) const {
        double x[D];
        int side[D], end[D];
        findEnds(g, c, side, end);
        if (!EDGES) std::fill(end, end + D, 0);
        return question->game.ridgeExcess(pointAt(g, c, t, x), dc, hj, near_dc, near_hj, asked, side, end, g.half_inv_dx);
    }
    double target(const GridView<double, D>& g, const Cell<D>& c, double t) const { return -withEdge(-set(g, c, t, 0), tuning.target_room, tuning.target_room); }
    double constraint(const GridView<double, D>& g, const Cell<D>& c, double t) const {
        return withEdge(tuning.wall_slope * set(g, c, t, 1), tuning.wall_room, tuning.wall_depth);
    }

private:
    /// The coordinates go to x.
    Point pointAt(const GridView<double, D>& g, const Cell<D>& c, double t, double* x) const {
        for (int d = 0; d < D; ++d) x[d] = g.coord(d, c.i[d]);
        Point at = values;
        at.x = x;
        at.t = t;
        return at;
    }
    /// -1 and 1 at the first and last points of the axes: those of states with limits, and the kClamped ones.
    void findEnds(const GridView<double, D>& g, const Cell<D>& c, int* side, int* end) const {
        for (int d = 0; d < D; ++d) {
            const int here = c.i[d] == 0 ? -1 : c.i[d] == g.N[d] - 1 ? 1 : 0;
            side[d] = limited >> d & 1 ? here : 0;
            end[d] = g.bdry[d] == kClamped ? here : 0;
        }
    }
    double set(const GridView<double, D>& g, const Cell<D>& c, double t, int which) const {
        double x[D], v[2];
        sets->evaluate(pointAt(g, c, t, x), v);
        return v[which];
    }
};

template <class System>
class HostBackend : public SolverBackend {
    static constexpr int D = System::kDim;

public:
    HostBackend(const Question& question, const Grid& grid) : grid_(grid), sets_(question.setFormulas(), question.fields) {
        system_.question = &question;
        system_.sets = &sets_;
        system_.limited = 0;
        for (const Game::Saturation& s : question.game.saturations) system_.limited |= 1u << s.state;
    }

    void load(const NodeSearch& nodes, std::uint64_t, bool) override { system_.values = nodes.values(); }

    void start(const Schedule& schedule, const Tuning& tuning) override {
        system_.tuning = tuning;
        loop_.reset();   // its memory first
        loop_ = std::make_unique<HostLoop<System>>(grid_, system_, schedule);
    }
    int advance(double to) override {
        const int before = loop_->steps();
        loop_->advance(to);
        return loop_->steps() - before;
    }

    void remember() override { before_.assign(loop_->values(), loop_->values() + grid_.total_points); }
    double movement(double step, Movement what) override {
        const GridView<double, D> g = gridView<double, D>(grid_);
        const double* v = loop_->values();
        double most = 0.0;
        Cell<D> c;
        for (int i = 0; i < g.cells; ++i) {
            cellAt(g, i, c);
            most = std::max(most, detail::movement(g, c, v, before_.data(), step, what));
        }
        return most;
    }

    std::size_t values(std::vector<double>& out, double& largest) override {
        out.assign(loop_->values(), loop_->values() + grid_.total_points);
        largest = 0.0;
        for (const double v : out) largest = std::max(largest, std::fabs(v));
        return std::size_t(std::count_if(out.begin(), out.end(), [](double v) { return !std::isfinite(v); }));
    }
    void arrivals(std::vector<double>& out) override { out = loop_->arrivals(); }
    const KernelSource* source() const override { return nullptr; }
    void saveKernel(const std::string&) const override {
        throw std::logic_error("saveKernel(): this Solver runs on the host and has no kernel; make one with Backend::Gpu");
    }

private:
    const Grid& grid_;
    const Tape sets_;
    System system_;
    std::unique_ptr<HostLoop<System>> loop_;
    std::vector<double> before_;
};

template <int D>
std::unique_ptr<SolverBackend> make(const Question& q, const Grid& grid) {
    const auto of = [&](auto meaning, auto wall) -> std::unique_ptr<SolverBackend> {
        constexpr int kMeaning = decltype(meaning)::value;
        constexpr bool kWall = decltype(wall)::value;
        if (q.tube) return std::make_unique<HostBackend<FormulaSystem<D, kMeaning, true, kWall>>>(q, grid);
        return std::make_unique<HostBackend<FormulaSystem<D, kMeaning, false, kWall>>>(q, grid);
    };
    if (q.wall) return of(std::integral_constant<int, kReached>(), std::true_type());
    switch (q.meaning) {
        case kReached: return of(std::integral_constant<int, kReached>(), std::false_type());
        case kDanger: return of(std::integral_constant<int, kDanger>(), std::false_type());
        default: return of(std::integral_constant<int, kLargest>(), std::false_type());
    }
}

} // namespace

std::unique_ptr<SolverBackend> makeHostBackend(const Question& question, const Grid& grid) {
    switch (grid.dim) {
        case 1: return make<1>(question, grid);
        case 2: return make<2>(question, grid);
        case 3: return make<3>(question, grid);
        case 4: return make<4>(question, grid);
        case 5: return make<5>(question, grid);
        default: return make<6>(question, grid);
    }
}

} // namespace detail
} // namespace hjb
