// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Formulas. An Expr stands for a number that is computed at every grid point, such
/// as a rate of change or the distance to a target. It is built with ordinary C++
/// operators from the states and inputs of a Model, and the library reads its
/// structure: which states it depends on, whether it is linear in the inputs, its
/// derivatives and its range.

#include <string>
#include <memory>
#include <vector>

namespace hjb {

namespace detail { struct Node; }

/// The outcome of a comparison between formulas. It has no value while the formula is
/// written, so it does not convert to bool: `if (x > 0)` does not compile. Use select().
class Condition;

class Expr {
public:
    Expr(double constant = 0.0);

    /// True if the formula is a number; constant() then returns it and otherwise throws
    /// std::logic_error.
    bool isConstant() const;
    double constant() const;

    /// The formula as text, with the names of the states and inputs.
    std::string text() const;

    Expr operator-() const;
    Expr& operator+=(const Expr& b);
    Expr& operator-=(const Expr& b);
    Expr& operator*=(const Expr& b);
    Expr& operator/=(const Expr& b);

    /// For the library.
    explicit Expr(std::shared_ptr<const detail::Node> node);
    const std::shared_ptr<const detail::Node>& node() const { return node_; }

private:
    std::shared_ptr<const detail::Node> node_;
};

class Condition {
public:
    explicit operator bool() const = delete;
    /// For the library.
    Condition(Expr a, Expr b, bool strict) : a_(a), b_(b), strict_(strict) {}
    const Expr& less() const { return a_; }      // the condition is less() < more(), or <= if not strict()
    const Expr& more() const { return b_; }
    bool strict() const { return strict_; }

private:
    Expr a_, b_;
    bool strict_;
};

Expr operator+(const Expr& a, const Expr& b);
Expr operator-(const Expr& a, const Expr& b);
Expr operator*(const Expr& a, const Expr& b);
Expr operator/(const Expr& a, const Expr& b);
Condition operator<(const Expr& a, const Expr& b);
Condition operator<=(const Expr& a, const Expr& b);
Condition operator>(const Expr& a, const Expr& b);
Condition operator>=(const Expr& a, const Expr& b);

/// a where the condition holds, b elsewhere.
Expr select(const Condition& condition, const Expr& a, const Expr& b);

// Not among these: asin(x) is atan2(x, sqrt(1 - x * x)), acos(x) is atan2(sqrt(1 - x * x), x), and
// tanh(x) is 1 - 2 / (exp(2 * x) + 1).
Expr sin(const Expr& x);
Expr cos(const Expr& x);
Expr tan(const Expr& x);
Expr atan2(const Expr& y, const Expr& x);
Expr exp(const Expr& x);
Expr log(const Expr& x);
Expr sqrt(const Expr& x);
Expr abs(const Expr& x);
Expr fabs(const Expr& x);
Expr pow(const Expr& x, int n);
Expr pow(const Expr& x, double n) = delete;   // only whole powers; for others use exp(n * log(x)) or sqrt(x)
Expr min(const Expr& a, const Expr& b);
Expr max(const Expr& a, const Expr& b);
Expr hypot(const Expr& a, const Expr& b);
Expr hypot(const Expr& a, const Expr& b, const Expr& c);

/// Measured data: values on a rectangular grid of one to six axes, interpolated
/// linearly, such as a flow, a map of distances to walls or a table of forces. An axis
/// may stand for time. Beyond an axis that is not periodic the value at its end is used.
///
///     hjb::Field depth("depth", {{0, 100, 101}, {0, 50, 51}}, values);
///     hjb::Expr d = depth({x, y});
///
/// Copies share the data. Solver::set() replaces the values between solves.
class Field {
public:
    struct Axis {
        double min, max;      // the first and the last point; for a periodic axis, one period
        int points;
        bool periodic = false;
    };
    /// The last axis varies fastest in `values`. Throws std::invalid_argument for a wrong
    /// number of values, NaN or infinity, or an axis with fewer than two points.
    Field(std::string name, std::vector<Axis> axes, std::vector<double> values);

    Expr operator()(const std::vector<Expr>& at) const;

    const std::string& name() const;
    const std::vector<Axis>& axes() const;
    const std::vector<double>& values() const;

    /// For the library.
    struct Data;
    const std::shared_ptr<const Data>& data() const { return data_; }

private:
    std::shared_ptr<const Data> data_;
};

} // namespace hjb
