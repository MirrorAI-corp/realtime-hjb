// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// The systems that the library solves with a function of their own, as formulas.

#pragma once

#include "general.hpp"

namespace test {

/// x' = u, |u| <= speed.
struct Holonomic {
    Model m;
    Expr x = m.state("x"), y = m.state("y");
    explicit Holonomic(double speed) {
        const auto u = m.control("u", Ball{2, speed});
        m.rate(x, u[0]);
        m.rate(y, u[1]);
    }
};

/// x' = v, v' = u, |u| <= limit.
struct DoubleIntegrator {
    Model m;
    Expr x = m.state("x"), v = m.state("v");
    explicit DoubleIntegrator(double limit) {
        const Expr u = m.control("u", Interval{-limit, limit});
        m.rate(x, v);
        m.rate(v, u);
    }
};

/// The pursuer's position and heading relative to the evader, see solver_gpu_3d.hpp.
struct Air3D {
    Model m;
    Expr x = m.state("x"), y = m.state("y"), psi = m.angle("psi");
    Air3D(double v_a, double v_b, double turn) {
        const Expr e = m.control("evader turn", Interval{-turn, turn});
        const Expr p = m.disturbance("pursuer turn", Interval{-turn, turn});
        m.rate(x, -v_a + v_b * cos(psi) + e * y);
        m.rate(y, v_b * sin(psi) - e * x);
        m.rate(psi, p - e);
    }
};

/// Two agents in the plane, see solver_gpu_4d.hpp: the first one is the control.
struct Pursuit {
    Model m;
    Expr x = m.state("x"), y = m.state("y"), ox = m.state("ox"), oy = m.state("oy");
    Pursuit(double v_ego, double v_obs) {
        const auto u = m.control("u", Ball{2, v_ego});
        const auto d = m.disturbance("d", Ball{2, v_obs});
        m.rate(x, u[0]);
        m.rate(y, u[1]);
        m.rate(ox, d[0]);
        m.rate(oy, d[1]);
    }
    Expr distance() const { return hypot(x - ox, y - oy); }
};

/// Two bodies in space whose accelerations are limited: r1, v1, r2, v2.
struct TwoBodies {
    Model m;
    std::vector<Expr> r1, v1, r2, v2, u, d;
    TwoBodies() {
        const auto add = [&](std::vector<Expr>& v, const std::string& n) {
            for (const char* axis : {"x", "y", "z"}) v.push_back(m.state(axis + n));
        };
        add(r1, "1");
        add(v1, "1'");
        add(r2, "2");
        add(v2, "2'");
    }
    /// Accelerations: the input, plus `common`, minus drag times the speed.
    void drive(const std::vector<Expr>& common, double drag1, double drag2) {
        for (int i = 0; i < 3; ++i) {
            m.rate(r1[i], v1[i]);
            m.rate(v1[i], u[i] + common[i] - drag1 * v1[i]);
            m.rate(r2[i], v2[i]);
            m.rate(v2[i], d[i] + common[i] - drag2 * v2[i]);
        }
    }
    void round() { u = m.control("u", Ball{3, 1.5}); d = m.disturbance("d", Ball{3, 0.5}); }
    Expr distance() const { return hypot(r1[0] - r2[0], r1[1] - r2[1], r1[2] - r2[2]); }

    /// Distance, closing speed and speed across, and the states that have them.
    std::vector<std::pair<std::string, Expr>> coordinates() const {
        Expr a = 0.0, square = 0.0;
        const Expr r = distance();
        for (int i = 0; i < 3; ++i) {
            a += (r1[i] - r2[i]) * (v1[i] - v2[i]) / r;
            square += (v1[i] - v2[i]) * (v1[i] - v2[i]);
        }
        return {{"r", r}, {"a", a}, {"b", sqrt(square - a * a)}};
    }
    static std::vector<Expr> inverse(const std::vector<Expr>& z) {
        std::vector<Expr> x(12, Expr(0.0));
        x[0] = z[0];
        x[3] = z[1];
        x[4] = z[2];
        return x;
    }
};

/// x' = w(x) + a u + b d with the flow w given at the points of `grid`.
struct Drifter {
    Model m;
    Expr x = m.state("x"), y = m.state("y");
    Drifter(const hjb::Grid& g, const hjb::ArrayND& flow_x, const hjb::ArrayND& flow_y, double a, double b) {
        const std::vector<hjb::Field::Axis> axes = {{g.min[0], g.max[0], g.N[0]}, {g.min[1], g.max[1], g.N[1]}};
        const hjb::Field fx("flow x", axes, flow_x.hostVec()), fy("flow y", axes, flow_y.hostVec());
        const auto u = m.control("u", Ball{2, a});
        const auto d = m.disturbance("d", Ball{2, b});
        m.rate(x, fx({x, y}) + u[0] + d[0]);
        m.rate(y, fy({x, y}) + u[1] + d[1]);
    }
};

} // namespace test
