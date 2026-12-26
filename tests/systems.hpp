// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Systems for the general solver, written by hand as the library would generate them.
// The host tests and the GPU tests run the same structs. The time step is
// 0.75 / sum_i speed_i / dx_i with the speeds that each one names.

#pragma once

#include "detail/stage.hpp"

#include <math.h>   // unlike <cmath>, puts the overloads for float in the global namespace, as CUDA does

namespace test {

using hjb::detail::Cell;
using hjb::detail::GridView;
using hjb::detail::SystemDefaults;

/// Moves in any direction with speed 1 towards a ball: V = max(|x| - tau, 0) - radius.
/// Speeds: 1 on every axis.
template <typename T, int D>
struct Ball : SystemDefaults<T, D> {
    static constexpr bool kTube = true, kConstrained = false;
    T radius;
    HJB_HD static T length(const T* p) {
        T sum = T(0);
        for (int d = 0; d < D; ++d) sum += p[d] * p[d];
        return sqrt(sum);
    }
    HJB_HD T rhs(const GridView<T, D>&, const Cell<D>&, T, const T dc[D], const T hj[D]) const {
        T dissipation = T(0);
        for (int d = 0; d < D; ++d) dissipation += hj[d];
        return dissipation - length(dc);
    }
    HJB_HD T target(const GridView<T, D>& g, const Cell<D>& c, T) const {
        T x[D];
        for (int d = 0; d < D; ++d) x[d] = g.coord(d, c.i[d]);
        return length(x) - radius;
    }
};

/// Two vehicles that turn at up to 1, both with speed 5, in the frame of the first, which
/// must keep a distance of 5: the problem of solveGPU_Air3D. Speeds: see rhs().
template <typename T, int MEANING>
struct TwoVehiclesAs : SystemDefaults<T, 3, MEANING> {
    static constexpr bool kTube = true, kConstrained = false;
    HJB_HD T rhs(const GridView<T, 3>& g, const Cell<3>& c, T, const T dc[3], const T hj[3]) const {
        const T x = g.coord(0, c.i[0]), y = g.coord(1, c.i[1]), psi = g.coord(2, c.i[2]);
        const T f0 = T(5) * cos(psi) - T(5), f1 = T(5) * sin(psi);
        const T H = f0 * dc[0] + f1 * dc[1] + (fabs(y * dc[0] - x * dc[1] - dc[2]) - fabs(dc[2]));
        return H + ((fabs(f0) + fabs(y)) * hj[0] + (fabs(f1) + fabs(x)) * hj[1] + T(2) * hj[2]);
    }
    HJB_HD T target(const GridView<T, 3>& g, const Cell<3>& c, T) const {
        const T x = g.coord(0, c.i[0]), y = g.coord(1, c.i[1]);
        return sqrt(x * x + y * y) - T(5);
    }
};
template <typename T>
struct TwoVehicles : TwoVehiclesAs<T, hjb::detail::kReached> {};

/// The same as a Solver has it, for which V <= 0 is a danger: with the limits at ridges and at the edges of the grid.
template <typename T>
struct Evader : TwoVehiclesAs<T, hjb::detail::kDanger> {
    static constexpr bool kRidges = true;
    HJB_HD bool onlyAtEdges() const { return false; }
    template <bool EDGES>
    HJB_HD T ridges(const GridView<T, 3>& g, const Cell<3>& c, T, const T dc[3], const T hj[3], const T near_dc[3], const T near_hj[3], const hjb::detail::Ridges<T>& asked) const {
        const T x = g.coord(0, c.i[0]), y = g.coord(1, c.i[1]);
        const T value[1] = {y * dc[0] - x * dc[1] - dc[2]}, slope[1] = {y * near_dc[0] - x * near_dc[1] - near_dc[2]};
        const T fall[1] = {fabs(y) * near_hj[0] + fabs(x) * near_hj[1] + near_hj[2]};
        const T moves = fabs(y) * g.half_inv_dx[0] + fabs(x) * g.half_inv_dx[1] + g.half_inv_dx[2];
        const int leaving[1] = {EDGES ? hjb::detail::leaving<0>(g, c, y, moves) | hjb::detail::leaving<1>(g, c, -x, moves) : 0};
        const T psi = g.coord(2, c.i[2]), crossing = fabs(T(5) * cos(psi) - T(5)) * fabs(hj[0]) + fabs(T(5) * sin(psi)) * fabs(hj[1]) + fabs(hj[2]);
        return hjb::detail::ridgeExcess(value, fabs(y) * hj[0] + fabs(x) * hj[1] + hj[2], slope, fall, leaving, crossing, asked);
    }
};

/// Position s and speed v, s' = v - frame, v' = w with |w| <= push. w makes V small. The
/// target is side * s, so side = 1 asks how much gap a lead vehicle can take away by
/// braking, and side = -1 how far one gets by speeding up. With `limited`, v stays within
/// its axis. Speeds: |v - frame| and push.
template <typename T>
struct SpeedLimit : SystemDefaults<T, 2> {
    static constexpr bool kTube = true, kConstrained = false;
    T push, frame, side;
    bool limited;
    HJB_HD T rhs(const GridView<T, 2>& g, const Cell<2>& c, T, const T dc[2], const T hj[2]) const {
        const T f = g.coord(1, c.i[1]) - frame;
        T centre = T(0), radius = push, dc1 = dc[1], hj1 = hj[1];
        if (limited) hjb::detail::keepInside<1>(g, c, centre, radius, dc1, hj1);
        return f * dc[0] + centre * dc1 - radius * fabs(dc1) + fabs(f) * hj[0] + (fabs(centre) + radius) * hj1;
    }
    HJB_HD T target(const GridView<T, 2>& g, const Cell<2>& c, T) const { return side * g.coord(0, c.i[0]); }
};

/// x' = u + 3 until t = 1, then x' = u, |u| <= 1, towards |x| <= 0.5. Speed: 4.
template <typename T>
struct SwitchingWind : SystemDefaults<T, 1> {
    static constexpr bool kTube = true, kConstrained = false;
    HJB_HD T rhs(const GridView<T, 1>&, const Cell<1>&, T t, const T dc[1], const T hj[1]) const {
        const T wind = t < T(1) ? T(3) : T(0);
        return wind * dc[0] - fabs(dc[0]) + (fabs(wind) + T(1)) * hj[0];
    }
    HJB_HD T target(const GridView<T, 1>& g, const Cell<1>& c, T) const { return fabs(g.coord(0, c.i[0])) - T(0.5); }
};

/// The same seen from the air: the target moves to negative x until t = 1. Speed: 1.
template <typename T>
struct MovingTarget : SystemDefaults<T, 1> {
    static constexpr bool kTube = true, kConstrained = false;
    HJB_HD T rhs(const GridView<T, 1>&, const Cell<1>&, T, const T dc[1], const T hj[1]) const {
        return hj[0] - fabs(dc[0]);
    }
    HJB_HD T target(const GridView<T, 1>& g, const Cell<1>& c, T t) const {
        return fabs(g.coord(0, c.i[0]) + T(3) * (t < T(1) ? t : T(1))) - T(0.5);
    }
};

/// x' = u, |u| <= 1, towards |x| <= 0.5, chased by a wall that fills x > 3 - 1.5 t. Speed: 1.
template <typename T>
struct MovingWall : SystemDefaults<T, 1> {
    static constexpr bool kTube = true, kConstrained = true;
    HJB_HD T rhs(const GridView<T, 1>&, const Cell<1>&, T, const T dc[1], const T hj[1]) const {
        return hj[0] - fabs(dc[0]);
    }
    HJB_HD T target(const GridView<T, 1>& g, const Cell<1>& c, T) const { return fabs(g.coord(0, c.i[0])) - T(0.5); }
    HJB_HD T constraint(const GridView<T, 1>& g, const Cell<1>& c, T t) const {
        return g.coord(0, c.i[0]) - T(3) + T(1.5) * t;
    }
};

/// A ball at (0, -0.6) behind a wall along y = 0 with a door in it, reached with speed 1. The
/// constraint is `slope` times about the distance. Speeds: 1 and 1.
template <typename T>
struct Door : Ball<T, 2> {
    static constexpr bool kConstrained = true;
    T slope, half_width;
    HJB_HD T target(const GridView<T, 2>& g, const Cell<2>& c, T) const {
        const T p[2] = {g.coord(0, c.i[0]), g.coord(1, c.i[1]) + T(0.6)};
        return this->length(p) - this->radius;
    }
    HJB_HD T constraint(const GridView<T, 2>& g, const Cell<2>& c, T) const {
        const T a = T(0.11) - fabs(g.coord(1, c.i[1])), b = fabs(g.coord(0, c.i[0])) - half_width;
        return slope * (a < b ? a : b);
    }
};

/// A turning vehicle seen from the side: x' = 2 cos(heading), heading' = u, |u| <= 1, for
/// the set (not the tube) of 0.3 x + sin(heading). Speeds: 2 |cos| and 1.
template <typename T>
struct Turning : SystemDefaults<T, 2> {
    static constexpr bool kTube = false, kConstrained = false;
    HJB_HD T rhs(const GridView<T, 2>& g, const Cell<2>& c, T, const T dc[2], const T hj[2]) const {
        const T f = T(2) * cos(g.coord(1, c.i[1]));
        return f * dc[0] - fabs(dc[1]) + fabs(f) * hj[0] + hj[1];
    }
    HJB_HD T target(const GridView<T, 2>& g, const Cell<2>& c, T) const {
        return T(0.3) * g.coord(0, c.i[0]) + sin(g.coord(1, c.i[1]));
    }
};

/// x' = rate, for the set of x: V = x + rate tau. Speed: |rate|.
template <typename T>
struct Conveyor : SystemDefaults<T, 1> {
    static constexpr bool kTube = false, kConstrained = false;
    T rate;
    HJB_HD T rhs(const GridView<T, 1>&, const Cell<1>&, T, const T dc[1], const T hj[1]) const {
        return rate * dc[0] + fabs(rate) * hj[0];
    }
    HJB_HD T target(const GridView<T, 1>& g, const Cell<1>& c, T) const { return g.coord(0, c.i[0]); }
};

/// The same system for the set that is in the target at the end, not the tube.
template <class System>
struct AtTheEnd : System {
    static constexpr bool kTube = false;
};

/// Two systems side by side that know nothing of each other, for the set of the sum of
/// their targets. V is then the sum of their V, also on the grid if the time steps agree.
template <class A, class B>
struct Both : SystemDefaults<typename A::Real, A::kDim + B::kDim> {
    using T = typename A::Real;
    static constexpr int DA = A::kDim, DB = B::kDim, D = DA + DB;
    static constexpr bool kTube = false, kConstrained = false;
    A a;
    B b;
    GridView<T, DA> view_a;   // the grids that the two would have alone
    GridView<T, DB> view_b;
    HJB_HD static void split(const Cell<D>& c, Cell<DA>& ca, Cell<DB>& cb) {
        ca.idx = cb.idx = 0;
        for (int d = 0; d < DA; ++d) ca.i[d] = c.i[d];
        for (int d = 0; d < DB; ++d) cb.i[d] = c.i[DA + d];
    }
    HJB_HD T rhs(const GridView<T, D>&, const Cell<D>& c, T t, const T dc[D], const T hj[D]) const {
        Cell<DA> ca;
        Cell<DB> cb;
        split(c, ca, cb);
        return a.rhs(view_a, ca, t, dc, hj) + b.rhs(view_b, cb, t, dc + DA, hj + DA);
    }
    HJB_HD T target(const GridView<T, D>&, const Cell<D>& c, T t) const {
        Cell<DA> ca;
        Cell<DB> cb;
        split(c, ca, cb);
        return a.target(view_a, ca, t) + b.target(view_b, cb, t);
    }
};

} // namespace test
