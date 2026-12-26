// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// One Runge-Kutta stage at one grid cell, without anything that depends on where it
/// runs. The same text is compiled three ways: by nvcc for the solvers of
/// solver_gpu*.hpp, by NVIDIA's run-time compiler for systems given as formulas, and by
/// the C++ compiler for host_loop.hpp. It includes nothing that one of them lacks.
///
/// A system is a small struct that is passed by value and compiled in, so that a general
/// solver costs nothing over one written by hand:
///
///     template <typename T>
///     struct MySystem : SystemDefaults<T, 2> {
///         T speed;
///         HJB_HD T rhs(const GridView<T, 2>& g, const Cell<2>& c, T t, const T dc[2], const T hj[2]) const;
///     };
///
/// rhs() is dV/dt in time to go at one cell and at the physical time t: the Hamiltonian
/// at the central derivatives dc = (dL + dR) / 2 plus the dissipation sum_i alpha_i hj_i,
/// with the half jumps hj = (dR - dL) / 2 and alpha_i >= |dH/dp_i|, or any other monotone
/// flux of the two. The time step must be at most 1 / sum_i alpha_i / dx_i.
///
/// There are two ways to end a step. finish_step() belongs to the solvers of
/// solver_gpu*.hpp, which get their constraints as arrays. generalStage() is for all
/// other systems. It asks the system for its constraints at the time of each value, so
/// that they may move:
///
///     static constexpr bool kTube = true;          // V <- min(target, V) after every step
///     static constexpr bool kConstrained = true;   // V <- max(constraint, V) after every stage
///     HJB_HD T target(const GridView<T, 2>& g, const Cell<2>& c, T t) const;
///     HJB_HD T constraint(const GridView<T, 2>& g, const Cell<2>& c, T t) const;   // if kConstrained
///
/// A system must state both flags. One that forgot them would be solved without its
/// constraint, or for the wrong question.
///
/// Where V is a danger, the control can drive the state up to a ridge of V from both sides. At best it stays
/// there, while something else may carry it down along the ridge. WENO5 does not see that: a part of a grid
/// step below the ridge, the derivatives of both sides cancel, and what they say is that the control can still
/// climb. Every step then restores the ridge of the target, V stands still, on any grid, and the states
/// there look safe. So with
///
///     static constexpr bool kRidges = true;
///
/// there is ridges(), like rhs() but with the first-order derivatives as two more arrays and a weight for the distance
/// from the target. It gives by how much rhs() is too large, or too small if it is below 0: ridgeExcess() for every input of the control. It
/// also keeps the control from gaining something with a move over a kClamped edge, where nothing is known.
///
/// Only the sign of the constraint decides what is reached, so it may be multiplied by a
/// factor and cut at a height. With about three times the slope of the target where it
/// crosses zero, an obstacle ends where it does, also between two cells. Where a drift
/// carries states past an obstacle, V jumps beside it. The scheme smears the jump out, and
/// its zero stays in place if V is cut as far above 0 as below, and the constraint has that
/// height at every cell of the obstacle.

#if defined(__CUDACC__)
#define HJB_HD __host__ __device__ __forceinline__
#else
#include <algorithm>
#include <cmath>
#define HJB_HD inline
#endif
#if defined(__CUDA_ARCH__)   // the part of nvcc that compiles for the GPU
#define HJB_UNROLL _Pragma("unroll")
#else
#define HJB_UNROLL
#endif
#if defined(__CUDACC_RTC__) && !defined(INFINITY)   // the run-time compiler has no <cmath>
#define INFINITY __uint_as_float(0x7f800000)
#endif

namespace hjb {
namespace detail {

#if !defined(__CUDACC__)
using std::fabs;
using std::fmin;
using std::isfinite;
using std::isinf;
using std::isnan;
using std::max;
using std::min;
using std::sqrt;
#endif

// ---- the grid ------------------------------------------------------------------

/// Boundary rule of one axis.
enum Boundary : int { kLinear = 0, kPeriodic = 1, kClamped = 2 };

/// A Grid as the kernels see it, made by gridView().
template <typename T, int D>
struct GridView {
    int N[D], stride[D], bdry[D];
    int cells;
    T lo[D], dx[D], half_inv_dx[D];

    HJB_HD T coord(int d, int i) const { return lo[d] + T(i) * dx[d]; }
    /// stride[d], as a constant for the last axis: its stencil then needs no
    /// address arithmetic.
    template <int d>
    HJB_HD int step() const { return d == D - 1 ? 1 : stride[d]; }
};

/// A grid point: its flat index and its index on every axis.
template <int D>
struct Cell {
    int idx;
    int i[D];
};

/// The cell with flat index idx.
template <typename T, int D>
HJB_HD void cellAt(const GridView<T, D>& g, int idx, Cell<D>& c) {
    c.idx = idx;
    int rest = idx;
    HJB_UNROLL
    for (int d = D - 1; d > 0; --d) {
        const int q = rest / g.N[d];
        c.i[d] = rest - q * g.N[d];
        rest = q;
    }
    c.i[0] = rest;
}

#if defined(__CUDACC__)
/// The cell of the calling thread for any launchShape(); false if it has none.
template <typename T, int D>
__device__ __forceinline__ bool threadCell(const GridView<T, D>& g, Cell<D>& c) {
    if constexpr (D == 2 || D == 3) {
        if (blockDim.y > 1) {
            c.i[D - 1] = blockIdx.x * blockDim.x + threadIdx.x;
            c.i[D - 2] = blockIdx.y * blockDim.y + threadIdx.y;
            if (D == 3) c.i[0] = blockIdx.z * blockDim.z + threadIdx.z;
            // Leave as soon as the cell is outside. With the test the other way
            // round ("inside: go on"), the compiler takes the rest of the kernel for
            // a branch that threads take apart, and on a Jetson AGX Thor it then
            // copies the memory descriptor before every load: 7 % slower.
            if (c.i[D - 1] >= g.N[D - 1] || c.i[D - 2] >= g.N[D - 2] || c.i[0] >= g.N[0]) return false;
            c.idx = ((D == 3 ? c.i[0] * g.N[1] : 0) + c.i[D - 2]) * g.N[D - 1] + c.i[D - 1];
            return true;
        }
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= g.cells) return false;
    cellAt(g, idx, c);
    return true;
}
#endif

// ---- values along an axis ------------------------------------------------------

/// What V says to the control, for the values beyond a kClamped edge, which nobody knows, and for
/// ridges.
enum Meaning : int {
    kReached = 0,    // V <= 0 is what the control wants
    kDanger = 1,     // V <= 0 is what it wants to avoid
    kLargest = 2,    // V is a number that it wants to be large, and 0 means nothing
    kContinued = 3   // as kReached for the solvers of solver_gpu*.hpp, where reached states go on beyond the edge
};

/// Change of V per grid step beyond the edge of an axis. `edge` is the last
/// value inside the domain and `inner` its neighbour. kLinear continues the
/// line through the two. kClamped does too, unless that would act as a target: a V that
/// the control wants small does not fall outwards, but stays at `edge`. It
/// can rise, because constant ghost values would continue a target beyond the edge.
/// kContinued lets a V that is not above 0 fall as well. A danger must not come from
/// beyond the edge, but one that reaches it must not end there: a state that is driven
/// out of the grid would be safe as soon as round-off makes V rise.
template <typename T, int MEANING = kReached>
HJB_HD T ghost_slope(T edge, T inner, int bdry) {
    T s = edge - inner;
    if constexpr (MEANING == kReached) {
        if (bdry == kClamped && s < T(0)) s = T(0);
        return s;
    }
    if constexpr (MEANING == kLargest) {
        if (bdry == kClamped && s > T(0)) s = T(0);
        return s;
    }
    // For a danger both cases in one: s would lead towards 0.
    if (bdry == kClamped && (MEANING == kDanger ? (edge > T(0)) == (s < T(0)) : edge > T(0) && s < T(0))) s = T(0);
    return s;
}

/// V at position p of one axis (V[p * stride + base]), which may lie outside
/// the grid. Used by the first- and second-order schemes.
template <typename T, int MEANING = kReached>
HJB_HD T fetchB(const T* __restrict__ V, int p, int N, int base, int stride, int bdry) {
    if (p >= 0 && p < N) return V[p * stride + base];
    if (bdry == kPeriodic) { int s = ((p % N) + N) % N; return V[s * stride + base]; }
    if (p < 0) {
        T edge = V[base];
        return edge + T(-p) * ghost_slope<T, MEANING>(edge, V[stride + base], bdry);
    }
    T edge = V[(N - 1) * stride + base];
    return edge + T(p - (N - 1)) * ghost_slope<T, MEANING>(edge, V[(N - 2) * stride + base], bdry);
}

/// Seven consecutive values along one axis, centred on `idxc`. Cells at least
/// three points from both edges, the vast majority, take one branch and seven
/// plain loads.
template <typename T, int MEANING = kReached>
HJB_HD void fetch7(const T* __restrict__ V, int idxc, int N, int base, int stride, int bdry, T f[7]) {
    if (idxc >= 3 && idxc < N - 3) {
        const T* p = V + (base + idxc * stride);
        HJB_UNROLL
        for (int k = -3; k <= 3; ++k) f[k + 3] = p[k * stride];
    } else if (bdry == kPeriodic) {
        HJB_UNROLL
        for (int k = -3; k <= 3; ++k) {
            const int p = idxc + k;
            // With two points the stencil wraps more than once. A select, not a
            // branch: a separate path for this rare case slows every kernel down.
            int q = p < 0 ? p + N : (p >= N ? p - N : p);
            q = N == 2 ? (p & 1) : q;
            f[k + 3] = V[base + q * stride];
        }
    } else {
        const T lo = V[base], hi = V[base + (N - 1) * stride];
        const T slo = ghost_slope<T, MEANING>(lo, V[base + stride], bdry);
        const T shi = ghost_slope<T, MEANING>(hi, V[base + (N - 2) * stride], bdry);
        HJB_UNROLL
        for (int k = -3; k <= 3; ++k) {
            const int p = idxc + k;
            T v = V[base + min(max(p, 0), N - 1) * stride];
            if (p < 0)     v = lo + T(-p) * slo;
            if (p > N - 1) v = hi + T(p - (N - 1)) * shi;
            f[k + 3] = v;
        }
    }
}

// ---- derivatives ---------------------------------------------------------------

/// Fifth-order WENO derivatives at the centre of seven consecutive values,
/// left-biased (dL) and right-biased (dR), evaluated together. Returns
///     dc = (dL + dR) / 2   and   hj = (dR - dL) / 2,
/// the two combinations that the Lax-Friedrichs and Godunov fluxes need.
///
/// This is the scheme of Jiang and Peng (2000), written in first and second
/// differences of the divided differences D0..D5 so that both sides share them. With
/// E_k = D_{k+1} - D_k and s_k = E_{k+1} - E_k, the left side has the smoothness indicators
///     b0 = 13/12 s0^2 + 1/4 (3 E1 - E0)^2
///     b1 = 13/12 s1^2 + 1/4 (E1 + E2)^2
///     b2 = 13/12 s2^2 + 1/4 (3 E2 - E3)^2,
/// the candidates p1 = D2 + E2/3 + E1/6, p0 = p1 - (s1 - s0)/3 and
/// p2 = p1 - (s2 - s1)/6, and the weights c_k / (epsilon + b_k)^2 with
/// c = (0.1, 0.6, 0.3). The right side is the mirror image. D is stored halved,
/// which absorbs the factors 1/4 in b_k and 1/2 in dc and hj.
///
/// epsilon keeps noise out of the weights where V is flat. It is compared with squares
/// of slopes, and 1e-6 fits where V changes by about 1 per unit of the axis.
///
/// The normalised weights are evaluated in two ways. FP64 multiplies through by
/// the denominators and needs one division for both sides, or two where their
/// product would overflow. In FP32 those products grow with the eighth power of
/// the gradient and overflow from |grad V| of about 1e4, so there each weight is
/// formed as a ratio to the smallest indicator. The results are good to a few
/// units of round-off up to |grad V| of about 1e17 in FP32 and 1e33 in FP64.
/// Beyond that the indicators overflow: the FP32 weights lose accuracy over one
/// decade, then both forms give NaN, which downloadValue() reports.
template <typename T>
HJB_HD void weno5_pair(const T f[7], T half_inv_dx, T& dc, T& hj, T eps = T(1e-6)) {
    const T c13_3 = T(13.0 / 3.0);
    T D0 = (f[1] - f[0]) * half_inv_dx, D1 = (f[2] - f[1]) * half_inv_dx, D2 = (f[3] - f[2]) * half_inv_dx;
    T D3 = (f[4] - f[3]) * half_inv_dx, D4 = (f[5] - f[4]) * half_inv_dx, D5 = (f[6] - f[5]) * half_inv_dx;
    T E0 = D1 - D0, E1 = D2 - D1, E2 = D3 - D2, E3 = D4 - D3, E4 = D5 - D4;
    T s0 = E1 - E0, s1 = E2 - E1, s2 = E3 - E2, s3 = E4 - E3;
    T c0 = c13_3 * s0 * s0 + eps, c1 = c13_3 * s1 * s1 + eps;
    T c2 = c13_3 * s2 * s2 + eps, c3 = c13_3 * s3 * s3 + eps;
    T gl0 = T(3) * E1 - E0, gl1 = E1 + E2, gl2 = T(3) * E2 - E3;
    T gr0 = T(3) * E3 - E4, gr1 = E3 + E2, gr2 = T(3) * E2 - E1;
    // epsilon + b_k of the left and right side.
    T l0 = c0 + gl0 * gl0, l1 = c1 + gl1 * gl1, l2 = c2 + gl2 * gl2;
    T r0 = c3 + gr0 * gr0, r1 = c2 + gr1 * gr1, r2 = c1 + gr2 * gr2;
    T t0 = s1 - s0, t1 = s2 - s1, t2 = s3 - s2;

    // ql = w0 (s1 - s0) + w2 (s2 - s1) / 2 with normalised weights; qr mirrored.
    T ql, qr;
    if constexpr (sizeof(T) == sizeof(float)) {
        T ml = fmin(l0, fmin(l1, l2)), mr = fmin(r0, fmin(r1, r2));
        l0 = ml / l0; l1 = ml / l1; l2 = ml / l2;
        r0 = mr / r0; r1 = mr / r1; r2 = mr / r2;
        l0 *= l0; l1 *= l1; l2 *= l2; r0 *= r0; r1 *= r1; r2 *= r2;
        ql = (l0 * t0 + T(1.5) * l2 * t1) / (l0 + T(6) * l1 + T(3) * l2);
        qr = (r0 * t2 + T(1.5) * r2 * t1) / (r0 + T(6) * r1 + T(3) * r2);
    } else {
        l0 *= l0; l1 *= l1; l2 *= l2; r0 *= r0; r1 *= r1; r2 *= r2;
        T nl = l1 * (l2 * t0 + T(1.5) * l0 * t1), dl = l1 * (l2 + T(3) * l0) + T(6) * l0 * l2;
        T nr = r1 * (r2 * t2 + T(1.5) * r0 * t1), dr = r1 * (r2 + T(3) * r0) + T(6) * r0 * r2;
        const T den = dl * dr;
        if (den < T(1e300)) {
            const T rec = T(1) / den;
            ql = nl * (dr * rec);
            qr = nr * (dl * rec);
        } else {
            ql = nl / dl;
            qr = nr / dr;
        }
    }
    T L = D2 + (T(1.0 / 3.0) * (E2 - ql) + T(1.0 / 6.0) * E1);
    T R = D3 - (T(1.0 / 3.0) * (E2 - qr) + T(1.0 / 6.0) * E3);
    dc = L + R;
    hj = R - L;
}


/// The first-order derivatives of one axis from the values beside a cell, as (central average,
/// half jump), for ridgeExcess().
template <typename T>
HJB_HD void near_pair(T below, T here, T above, T half_inv_dx, T& dc, T& hj) {
    dc = half_inv_dx * (above - below);
    hj = half_inv_dx * ((above - here) - (here - below));
}

/// First-order upwind and second-order ENO derivatives of one axis at the cell idx, as
/// (central average, half jump). LEAST and NEAR as in derivatives(). As in fetch7(), cells away from
/// the edges take one branch and plain loads: with the general path for every cell, first
/// order is 10 to 20 % slower on a Jetson AGX Thor.
template <typename T, int ORDER, int MEANING, bool LEAST, bool NEAR>
HJB_HD void low_order_pair(const T* __restrict__ V, int idx, int idxc, int N, int stride, int bdry, T half_inv_dx,
                           T& dc, T& hj, T& near_dc, T& near_hj, T& least) {
    constexpr int reach = ORDER;
    const T c = V[idx];
    T m1, p1, m2 = T(0), p2 = T(0);
    if (idxc >= reach && idxc < N - reach) {
        m1 = V[idx - stride];
        p1 = V[idx + stride];
        if (ORDER == 2) {
            m2 = V[idx - 2 * stride];
            p2 = V[idx + 2 * stride];
        }
    } else {
        const int base = idx - idxc * stride;
        m1 = fetchB<T, MEANING>(V, idxc - 1, N, base, stride, bdry);
        p1 = fetchB<T, MEANING>(V, idxc + 1, N, base, stride, bdry);
        if (ORDER == 2) {
            m2 = fetchB<T, MEANING>(V, idxc - 2, N, base, stride, bdry);
            p2 = fetchB<T, MEANING>(V, idxc + 2, N, base, stride, bdry);
        }
    }
    if (LEAST) least = fmin(least, fmin(m1, p1));
    if constexpr (NEAR) near_pair(m1, c, p1, half_inv_dx, near_dc, near_hj);
    if (ORDER == 1) {
        dc = half_inv_dx * (p1 - m1);
        hj = half_inv_dx * ((p1 - c) - (c - m1));
        return;
    }
    T dL = c - m1, dR = p1 - c;
    // Correct each side with the smaller of its two second differences.
    const T sm = dL - (m1 - m2), s0 = dR - dL, sp = (p2 - p1) - dR;
    dL += T(0.5) * (fabs(sm) <= fabs(s0) ? sm : s0);
    dR -= T(0.5) * (fabs(s0) <= fabs(sp) ? s0 : sp);
    dc = half_inv_dx * (dL + dR);
    hj = half_inv_dx * (dR - dL);
}

/// Along the axis d. With LEAST, `least` is lowered to the values next to the cell. With NEAR,
/// near_dc and near_hj get those of near_pair().
template <int ORDER, bool LEAST, bool NEAR, int d, class System, typename T, int D>
HJB_HD void derivatives(const GridView<T, D>& g, const System& system, const Cell<D>& c, const T* __restrict__ src,
                        T& dc, T& hj, T& near_dc, T& near_hj, T& least) {
    if constexpr (ORDER == 5) {
        T f[7];
        system.template fetch<d>(g, c, src, f);
        weno5_pair<T>(f, g.half_inv_dx[d], dc, hj, system.epsilon(d));
        if (LEAST) least = fmin(least, fmin(f[2], f[4]));
        if constexpr (NEAR) near_pair(f[2], f[3], f[4], g.half_inv_dx[d], near_dc, near_hj);
    } else {
        low_order_pair<T, ORDER, System::kMeaning, LEAST, NEAR>(src, c.idx, c.i[d], g.N[d], g.template step<d>(), g.bdry[d],
                                                                g.half_inv_dx[d], dc, hj, near_dc, near_hj, least);
    }
}

/// derivatives() of the axes from d on. The axes are expanded here rather than by a
/// loop, so that the compiler sees each of them on its own from the start.
template <int ORDER, bool LEAST, bool NEAR, int d = 0, class System, typename T, int D>
HJB_HD void allDerivatives(const GridView<T, D>& g, const System& system, const Cell<D>& c, const T* __restrict__ src,
                           T* dc, T* hj, T* near_dc, T* near_hj, T& least) {
    derivatives<ORDER, LEAST, NEAR, d>(g, system, c, src, dc[d], hj[d], near_dc[NEAR ? d : 0], near_hj[NEAR ? d : 0], least);
    if constexpr (d + 1 < D) allDerivatives<ORDER, LEAST, NEAR, d + 1>(g, system, c, src, dc, hj, near_dc, near_hj, least);
}

// ---- systems -------------------------------------------------------------------

/// What a system may override besides rhs().
template <typename T, int D, int MEANING = kReached>
struct SystemDefaults {
    using Real = T;
    static constexpr int kDim = D, kMeaning = MEANING;
    static constexpr bool kRidges = false;

    /// Seven values along axis d, centred on the cell.
    template <int d>
    HJB_HD void fetch(const GridView<T, D>& g, const Cell<D>& c, const T* __restrict__ V, T f[7]) const {
        fetch7<T, MEANING>(V, c.i[d], g.N[d], c.idx - c.i[d] * g.template step<d>(), g.template step<d>(), g.bdry[d], f);
    }
    /// Of weno5_pair() along an axis.
    HJB_HD T epsilon(int) const { return T(1e-6); }

    // For the solvers of solver_gpu*.hpp only.

    /// False for a cell that keeps V0 and that no other cell reads.
    HJB_HD bool active(const Cell<D>&) const { return true; }
    /// Applied to the value at the end of every stage.
    HJB_HD T limit(T v) const { return v; }
};

/// For rhs(), where the system itself cannot take the state on axis d beyond the ends of
/// the axis, such as a speed at its limit. The rates of the state are centre +- radius, and
/// dc and hj are the derivatives along its axis. At the first and the last node, the rates
/// that lead outwards are taken away. What is left leads inwards, so the derivative from
/// inside is the upwind one, and the other, which knows only the ghost values, must not
/// count: it would raise V there in every step. Afterwards, H is centre dc +- radius |dc|
/// and alpha is |centre| + radius, as before.
///
/// The node index decides, not the coordinate: in FP32 the coordinate of the last node
/// often comes out below the end of the axis, and the limit would never act.
template <int d, typename T, int D>
HJB_HD void keepInside(const GridView<T, D>& g, const Cell<D>& c, T& centre, T& radius, T& dc, T& hj) {
    const bool first = c.i[d] == 0, last = c.i[d] == g.N[d] - 1;
    if (!first && !last) return;
    T lo = centre - radius, hi = centre + radius;
    if (first ? lo < T(0) : lo > T(0)) lo = T(0);
    if (first ? hi < T(0) : hi > T(0)) hi = T(0);
    centre = T(0.5) * (lo + hi);
    radius = T(0.5) * (hi - lo);
    dc = first ? dc + hj : dc - hj;
    hj = T(0);
}

template <int M, typename T>
HJB_HD T length(const T (&v)[M]) {
    if constexpr (M == 1) return fabs(v[0]);
    T squares = T(0);
    HJB_UNROLL
    for (int j = 0; j < M; ++j) squares += v[j] * v[j];
    return sqrt(squares);
}

/// What ridgeExcess() is asked for: `weight` from 0 to 1, and the other two as it says.
template <typename T>
struct Ridges { T weight = T(1), reach = T(1), drift = T(0); };

/// How much too large the gain of an input of the control is on a ridge and at an edge of the grid. The
/// gain is what |G^T p| and its dissipation add to dV/dt if the control wants V large, and what they
/// take from it if it wants V small:
///
///     gain = |value|_2 + spread,    value = G^T dc,    spread = +- sum_i |G_i|_2 hj_i,    with the row G_i of axis i.
///
/// `slope` = +- G^T near_dc and `fall` = +- sum_i |G_ij| near_hj_i, one for every component j, are
/// their first-order counterparts: slope_j + fall_j and -slope_j + fall_j are the gains of a move along the
/// component one way and the other way. If both are below 0, the control can only stay. A way that is `leaving` the
/// grid gains nothing. So the gain is at most
///
///     sqrt(sum_j max(0, slope_j + fall_j, -slope_j + fall_j)^2),
///
/// which makes a monotone scheme, and at least 0, because the control can stay. The result is what is above the one
/// or, with a minus sign, below the other. With the upper bound alone, the errors to both sides would not cancel any
/// more: arrival times came out later by up to a tenth of a grid step.
///
/// But it can only stay where nothing else moves the state across the ridge. For a danger, the lower bound is
/// -drift * `crossing`, where crossing = sum_i a_i |hj_i| over the axes of the input is the dissipation of everything else,
/// at a rate of a_i along axis i. With 0, V got a peak at grid points where a drift changes its direction, such as a speed of 0.
/// The verdicts were right, but the slopes there led a safety filter astray: it lost a cart with a pole from half of the safe starts. With
/// drift = 3 it still did on a finer grid, with 10 it lost some, and with 30 none. Without any lower bound it lost systems that rest on a ridge.
///
/// The upper bound is only exact to first order, so it counts at an edge and where |slope| is less than `reach` times
/// |fall|, but for a small slope between the two. With reach = 1, that is the top of a ridge: whoever stands there
/// cannot climb by a move. That must hold everywhere, or errors add up on every way that the control can go to and
/// fro. With reach = 3, it is a strip of about two cells to each side, which keeps a ridge of the target from coming
/// back, see above. With 2, V still stood still in some cases, and with 6 smooth sets lost accuracy.
template <int M, typename T>
HJB_HD T ridgeExcess(const T (&value)[M], T spread, const T (&slope)[M], const T (&fall)[M], const int (&leaving)[M], T crossing, const Ridges<T>& asked) {
    T down[M], rise[M];
    int edge = 0;
    HJB_UNROLL
    for (int j = 0; j < M; ++j) {
        const T one = leaving[j] & 1 ? T(0) : slope[j] + fall[j], other = leaving[j] & 2 ? T(0) : fall[j] - slope[j];
        rise[j] = max(max(one, other), T(0));
        down[j] = min(fall[j], T(0));
        edge |= leaving[j];
    }
    const T gain = length(value) + spread, depth = length(down);
    // The small part of the gain keeps round-off from deciding where V is flat.
    const T steepness = (length(slope) + T(1e-3) * fabs(gain)) / max(depth, T(1e-30));
    const T share = edge ? T(1) : asked.weight * max(min(T(2) * (asked.reach - steepness), T(1)), T(0));
    return share * (gain - max(min(gain, length(rise)), -asked.drift * crossing));
}

/// Whether a cell is the first or the last one of axis d.
template <int d, typename T, int D>
HJB_HD bool isEnd(const GridView<T, D>& g, const Cell<D>& c) {
    return c.i[d] == 0 || c.i[d] == g.N[d] - 1;
}

/// Whether a cell is at a kClamped edge of any axis from d on.
template <int d, typename T, int D>
HJB_HD bool atEdge(const GridView<T, D>& g, const Cell<D>& c) {
    const bool here = isEnd<d>(g, c) && g.bdry[d] == kClamped;
    if constexpr (d + 1 < D) return here || atEdge<d + 1>(g, c);
    return here;
}

/// Which way a move along a component of an input leads over a kClamped edge of axis d, if `gain` is its
/// effect on the axis: 1 for the positive one, 2 for the other, 0 for neither. `all` is the sum of |gain| / (2 dx) over
/// the axes if there are several. A move that leaves by less than a thousandth of it does not count: whether
/// a coordinate is 0 or 1e-7 must not matter.
template <int d, typename T, int D>
HJB_HD int leaving(const GridView<T, D>& g, const Cell<D>& c, T gain, T all = T(0)) {
    if (g.bdry[d] != kClamped || !isEnd<d>(g, c) || !(fabs(gain) * g.half_inv_dx[d] > T(1e-3) * all)) return 0;
    return (gain > T(0)) == (c.i[d] != 0) ? 1 : 2;
}

// ---- a stage -------------------------------------------------------------------

/// ORDER 5: WENO5 with SSP-RK3 (stages 1 to 3). ORDER 2: ENO2 with SSP-RK2 (stages 1
/// and 2). ORDER 1: first-order upwind with forward Euler (stage 1). The last stage may
/// be written in place (out == vold) if ORDER > 1, because vold is only read at the
/// cell itself.
HJB_HD constexpr int stagesOf(int order) { return order == 5 ? 3 : order; }

/// V at a cell after a stage, before any constraint. vold holds the values before the step; in
/// stage 1, src is the same array. With LEAST, `least` gets the smallest of the
/// values there and next to it along the axes from which it was made. `ridges` is for ridges().
template <int ORDER, int STAGE, bool LEAST = false, class System, typename T, int D>
HJB_HD T stageValue(const GridView<T, D>& g, const System& system, const Cell<D>& c, const T* __restrict__ src,
                    const T* vold, T t, T dt, T* least = nullptr, Ridges<T> ridges = {}) {
    constexpr bool kNear = System::kRidges;
    T dc[D], hj[D];   // central derivative and half jump of every axis
    T near_dc[kNear ? D : 1], near_hj[kNear ? D : 1];
    T beside = T(INFINITY);
    allDerivatives<ORDER, LEAST, kNear>(g, system, c, src, dc, hj, near_dc, near_hj, beside);
    // In stage 1, src holds the old values. Another load of them would take time.
    if constexpr (LEAST) *least = fmin(beside, STAGE == 1 ? src[c.idx] : fmin(src[c.idx], vold[c.idx]));

    T rhs = system.rhs(g, c, t, dc, hj);
    if constexpr (kNear) {   // the edges in the last stage, which is enough
        constexpr bool last = STAGE == stagesOf(ORDER);
        if (!system.onlyAtEdges() || (last && atEdge<0>(g, c)))
            rhs -= system.template ridges<last>(g, c, t, dc, hj, near_dc, near_hj, ridges);
    }
    T v = src[c.idx] + dt * rhs;
    if (ORDER == 5 && STAGE == 2) v = T(0.75) * vold[c.idx] + T(0.25) * v;
    if (ORDER == 5 && STAGE == 3) v = T(1.0 / 3.0) * vold[c.idx] + T(2.0 / 3.0) * v;
    if (ORDER == 2 && STAGE == 2) v = T(0.5) * (vold[c.idx] + v);
    return v;
}

/// End of a time step at one cell for the solvers of solver_gpu*.hpp: the tube
/// restriction, then the constraints
///     V <- max(obstacle, min(target, V)),
/// then the first-arrival time. The obstacle comes last because a state inside
/// an obstacle must not count as reached, even where a target overlaps it.
///
/// Written with comparisons instead of fmin/fmax on purpose: those return the
/// other argument for NaN, which would turn a failed cell into a plausible
/// "not reached". Here NaN survives and downloadValue() reports it. Infinity
/// needs a test of its own, or the old value or a constraint would replace it.
template <typename T>
HJB_HD T finish_step(int idx, T v, T v_old, double dt, const T* obstacle, const T* target, double* ttr,
                     int restrict_update, double t_now) {
    if (isinf(v)) return v;
    if (restrict_update && v_old < v) v = v_old;
    if (target && target[idx] < v) v = target[idx];
    if (obstacle && v < obstacle[idx]) v = obstacle[idx];
    if (ttr && isinf(ttr[idx]) && v <= T(0)) {
        ttr[idx] = (v_old > T(0))
            ? t_now + double(v_old) / (double(v_old) - double(v)) * dt
            : t_now;
    }
    return v;
}

// ---- the general solver --------------------------------------------------------

/// What generalStage() needs to know about a stage, the same for all cells. march() in
/// march.hpp fills it in. A Runge-Kutta stage starts from values at one time and gives
/// values at another; both are physical times. H is homogeneous in grad V, so cutting all
/// data at a height above 0 cuts V there and changes nothing below.
template <typename T>
struct StageNumbers {
    T dt;
    T t_from;            // for the rates
    T t_value;           // for the constraints
    T height;            // V is cut to [-height, height] after every step; INFINITY: it is not
    T wall;              // the constraint is cut at this height; INFINITY: it is not
    double elapsed, step;   // time to go before the step, and its length
    T ridges = T(0);     // ridges of a danger count fully up to 2 / ridges from the target and not at all from 3 / ridges on
};

/// The constraints of the system on a finite v, with the target l if TARGET. NaN in a constraint gives NaN, so
/// that the solve reports it.
template <bool TARGET, class System, typename T, int D>
HJB_HD T constrained(const GridView<T, D>& g, const System& system, const Cell<D>& c, const StageNumbers<T>& s, T v, T l) {
    if constexpr (TARGET)
        if (l < v || isnan(l)) v = l;
    if constexpr (System::kConstrained) {
        T k = system.constraint(g, c, s.t_value);
        if (k > s.wall) k = s.wall;
        if (v < k || isnan(k)) v = k;
    }
    return v;
}

/// The depth v in a set, positive inside. Its edge belongs to it, also where round-off says
/// otherwise by less than `room`, and it is nowhere less deep than `depth`.
template <typename T>
HJB_HD T withEdge(T v, T room, T depth) {
    return v > -room && v < depth ? depth : v;
}

/// v within [-height, height]. NaN stays NaN.
template <typename T>
HJB_HD T cut(T v, T height) {
    return v > height ? height : v < -height ? -height : v;
}

/// V at time to go 0: max(constraint, target). For the numbers of startNumbers().
template <class System, typename T, int D>
HJB_HD T startValue(const GridView<T, D>& g, const System& system, const Cell<D>& c, const StageNumbers<T>& s) {
    return cut(constrained<true>(g, system, c, s, T(INFINITY), system.target(g, c, s.t_value)), s.height);
}

/// One stage at one cell, from src and vold to out. `arrival`, which may be null, gets
/// the time to go at which V first becomes <= 0. It starts at 0 where startValue() is <= 0
/// already, and at INFINITY elsewhere.
///
/// V is kept below the target rather than below its old value. Behind a target that moves on,
/// the old value is wrong. For data that do not change the two agree but for the errors of the
/// scheme: the old value would keep every small undershoot, which gives more states that seem
/// to be reached and are not, and in return more of the trail of a target of about one cell.
///
/// V is kept above the constraint in every stage, or the next one would look through a thin
/// wall. If V <= 0 is what the control wants, no value above 0 may fall below all of those
/// around it. The exact V does not, unless something smaller than a cell passes between them,
/// but WENO5 does, a little at every corner of a wall, and that adds up. With this bound,
/// nobody gets out of a room if every line of cells that crosses its wall has a cell in it.
template <int ORDER, int STAGE, class System, typename T, int D, typename A>
HJB_HD void generalStage(const GridView<T, D>& g, const System& system, const Cell<D>& c, const T* __restrict__ src,
                         const T* vold, T* out, A* arrival, const StageNumbers<T>& s) {
    constexpr bool last = STAGE == stagesOf(ORDER);
    constexpr bool kBounded = System::kConstrained && System::kMeaning == kReached;
    constexpr bool kDangerous = System::kRidges && System::kTube && System::kMeaning != kReached;
    T least = T(0), l = T(0);
    if constexpr (System::kTube && (last || kDangerous)) l = system.target(g, c, s.t_value);
    Ridges<T> ridges;
    if constexpr (kDangerous)   // fading out, or round-off would decide too much
        ridges = {min(max(T(3) - ((l < s.height ? l : s.height) - src[c.idx]) * s.ridges, T(0)), T(1)), T(3), System::kMeaning == kDanger ? T(30) : T(0)};
    T v = stageValue<ORDER, STAGE, kBounded>(g, system, c, src, vold, s.t_from, s.dt, &least, ridges);
    if (isfinite(v)) {   // a failed value stays visible instead of being cut or replaced
        if (kBounded && least > T(0) && v < least) v = least;
        v = constrained<last && System::kTube>(g, system, c, s, v, l);
        if (last) v = cut(v, s.height);   // in an earlier stage it would only cost time
        if (last && arrival && v <= T(0) && isinf(arrival[c.idx])) {
            const A before = A(vold[c.idx]);   // above 0, or the arrival would be known
            arrival[c.idx] = A(s.elapsed) + before / (before - A(v)) * A(s.step);
        }
    }
    out[c.idx] = v;
}

/// How far the edge of {V <= 0} has moved at a cell since V was `before`, in grid steps. 0
/// away from the edge. That is the change of V over its change to the next cell, which is
/// taken as at least `step`: where V jumps at the edge, a small movement changes it a lot.
template <typename T, int D>
HJB_HD T edgeMovement(const GridView<T, D>& g, const Cell<D>& c, const T* __restrict__ v, const T* __restrict__ before, T step) {
    const T now = v[c.idx];
    bool edge = (now <= T(0)) != (before[c.idx] <= T(0));
    HJB_UNROLL
    for (int d = 0; d < D; ++d) {
        HJB_UNROLL
        for (int side = -1; side <= 1; side += 2) {
            const int i = c.i[d] + side, turn = i < 0 ? g.N[d] : i >= g.N[d] ? -g.N[d] : 0;
            if (turn && g.bdry[d] != kPeriodic) continue;
            const T next = v[c.idx + (side + turn) * g.stride[d]], change = fabs(next - now);
            if ((next <= T(0)) != (now <= T(0))) edge = true;
            if (change > step) step = change;
        }
    }
    return edge ? fabs(now - before[c.idx]) / step : T(0);
}

/// What movement() looks at: the edge of {V <= 0}, all changes of V, or only where V got larger.
enum Movement : int { kOfEdge = 0, kOfValues = 1, kUpwards = 2 };

/// How much one cell has changed since V was `before`: edgeMovement(), or the change over `step`.
template <typename T, int D>
HJB_HD T movement(const GridView<T, D>& g, const Cell<D>& c, const T* __restrict__ v, const T* __restrict__ before, T step, int what) {
    if (what == kOfEdge) return edgeMovement(g, c, v, before, step);
    const T change = v[c.idx] - before[c.idx];
    return what == kUpwards && change < T(0) ? T(0) : fabs(change) / step;
}

#if defined(__CUDACC__)
/// Raises *largest, which starts as 0, to the largest movement() of all cells. As the bits of a
/// float, which are ordered like the numbers.
template <typename T, int D>
__global__ void movement_kernel(GridView<T, D> g, const T* __restrict__ v, const T* __restrict__ before, T step, int what,
                                unsigned* largest) {
    Cell<D> c;
    if (!threadCell(g, c)) return;
    const T moved = movement(g, c, v, before, step, what);
    const unsigned bits = __float_as_uint(fabs(float(moved)));
    if (bits > *largest) atomicMax(largest, bits);
}

/// generalStage() and startValue() for every cell. A is the type of the arrival time.
template <class System, int ORDER, int STAGE, typename A = typename System::Real, typename T = typename System::Real,
          int D = System::kDim>
__global__ void general_stage_kernel(GridView<T, D> g, System system, const T* __restrict__ src, const T* vold, T* out,
                                     A* arrival, StageNumbers<T> s) {
    Cell<D> c;
    if (!threadCell(g, c)) return;
    generalStage<ORDER, STAGE>(g, system, c, src, vold, out, arrival, s);
}

template <class System, typename A = typename System::Real, typename T = typename System::Real, int D = System::kDim>
__global__ void general_start_kernel(GridView<T, D> g, System system, T* v, A* arrival, StageNumbers<T> s) {
    Cell<D> c;
    if (!threadCell(g, c)) return;
    v[c.idx] = startValue(g, system, c, s);
    if (arrival) arrival[c.idx] = v[c.idx] <= T(0) ? A(0) : A(INFINITY);
}
#endif

} // namespace detail
} // namespace hjb
