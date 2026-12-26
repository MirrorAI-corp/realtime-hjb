// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// A dynamical system with two players, written as formulas:
///
///     x' = f(x, u, d, t),   linear in the control u and the disturbance d.
///
/// Example, a point that steers at constant speed in a cross wind:
///
///     hjb::Model m;
///     auto x = m.state("x"), y = m.state("y"), heading = m.angle("heading");
///     auto turn = m.control("turn", hjb::Interval{-1, 1});
///     auto gust = m.disturbance("gust", hjb::Ball{2, 0.3});
///     m.rate(x, 5 * cos(heading) + gust[0]);
///     m.rate(y, 5 * sin(heading) + gust[1]);
///     m.rate(heading, turn);
///
/// Everything else is derived from the formulas: the Hamiltonian, the best inputs of
/// both players, the numerical dissipation and the time step.

#include "expr.hpp"

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace hjb {

/// Limits of a scalar input. They may depend on the states, on time and on parameters.
struct Interval {
    Expr lo, hi;
};

/// Limits of a vector input: |w - center|_2 <= radius. The radius may depend on the
/// states, on time and on parameters.
struct Ball {
    int size;
    Expr radius;
};

enum class Player { Control, Disturbance };

/// Names of the inputs with one value per component.
using InputValues = std::map<std::string, std::vector<double>>;

namespace detail { struct ModelData; }

class Model {
public:
    Model();

    /// A state on a line, and one that is an angle in radians with period 2 pi. The
    /// order of the calls is the order of the grid axes. Names must differ.
    Expr state(const std::string& name);
    Expr angle(const std::string& name);

    /// Time in seconds since the start of the horizon: every solve begins at 0. For data that go by a
    /// clock, add the time of the clock at the start as a parameter, as in table({now + m.time()}). Any
    /// other unit works too if the rates, the horizon and the tables have the same one.
    Expr time() const;

    /// A number that Solver::set() can change between solves.
    Expr parameter(const std::string& name, double value);

    Expr control(const std::string& name, const Interval& limits);
    std::vector<Expr> control(const std::string& name, const Ball& limits);
    Expr disturbance(const std::string& name, const Interval& limits);
    std::vector<Expr> disturbance(const std::string& name, const Ball& limits);

    /// Sets the rate of change of a state. A state without a rate is an error when the
    /// model is used; a constant state has the rate 0.
    void rate(const Expr& state, const Expr& value);

    /// The state stays within [lo, hi] because the system itself cannot leave it, for
    /// example at top speed: there, the input that drives it loses the part that would
    /// push it further. The grid must end exactly at lo and hi. Without this, the state can go
    /// on beyond the edge of the grid. The control gains nothing from that, but a disturbance can,
    /// for example by braking into reverse, which makes the distances that are needed too long.
    /// Only for a state that a single scalar input of its own drives.
    void saturate(const Expr& state, double lo, double hi);

    // ---- what the library derives ----

    int dim() const;
    const std::vector<std::string>& stateNames() const;
    bool isAngle(int state) const;
    std::vector<Expr> states() const;
    std::vector<Expr> rates() const;

    /// f(x, u, d, t) in double precision. Inputs that are not given are at the centre of
    /// their limits.
    std::vector<double> rates(const std::vector<double>& x, const InputValues& inputs, double t = 0.0) const;

    /// The equations, the limits and who owns which input, as text.
    std::string describe() const;

    /// Checks the model: every state has a rate, and the rates are linear in the inputs
    /// without products of inputs. Throws std::invalid_argument that names the term.
    /// Whatever uses a model calls this.
    void check() const;

    /// For the library.
    const detail::ModelData& data() const { return *data_; }
    explicit Model(std::shared_ptr<detail::ModelData> data) : data_(std::move(data)) {}

private:
    std::shared_ptr<detail::ModelData> data_;
};

} // namespace hjb
