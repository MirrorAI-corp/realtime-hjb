// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Stencil code shared by all GPU solvers: ghost values, the fifth-order WENO
/// derivative pair, and the last part of each Runge-Kutta stage.

#include "hjb/core/types.hpp"

#include <cuda_runtime.h>

namespace hjb {
namespace gpu {

/// Boundary rule of one axis, as passed to the kernels.
enum Boundary : int { kLinear = 0, kPeriodic = 1, kClamped = 2 };

inline int boundaryCode(BoundaryType b) {
    switch (b) {
        case BoundaryType::Periodic:           return kPeriodic;
        case BoundaryType::ExtrapolateClamped: return kClamped;
        default:                               return kLinear;
    }
}

/// Change of V per grid step beyond the edge of an axis. `edge` is the last
/// value inside the domain and `inner` its neighbour. kLinear continues the
/// line through the two; kClamped does too, unless that would move V towards
/// zero, in which case the ghost values stay at `edge`.
template <typename T>
__device__ __forceinline__ T ghost_slope(T edge, T inner, int bdry) {
    T s = edge - inner;
    if (bdry == kClamped && ((edge > T(0) && s < T(0)) || (edge < T(0) && s > T(0)))) s = T(0);
    return s;
}

/// V at position p of one axis (V[p * stride + base]), which may lie outside
/// the grid. Used by the first- and second-order schemes.
template <typename T>
__device__ __forceinline__ T fetchB(const T* __restrict__ V, int p, int N,
                                    int base, int stride, int bdry) {
    if (p >= 0 && p < N) return V[p * stride + base];
    if (bdry == kPeriodic) { int s = ((p % N) + N) % N; return V[s * stride + base]; }
    if (p < 0) {
        T edge = V[base];
        return edge + T(-p) * ghost_slope(edge, V[stride + base], bdry);
    }
    T edge = V[(N - 1) * stride + base];
    return edge + T(p - (N - 1)) * ghost_slope(edge, V[(N - 2) * stride + base], bdry);
}

/// Seven consecutive values along one axis, centred on `idxc`. Cells at least
/// three points from both edges, the vast majority, take one branch and seven
/// plain loads.
template <typename T>
__device__ __forceinline__ void fetch7(const T* __restrict__ V, int idxc, int N,
                                       int base, int stride, int bdry, T f[7]) {
    if (idxc >= 3 && idxc < N - 3) {
        const T* p = V + (base + idxc * stride);
#pragma unroll
        for (int k = -3; k <= 3; ++k) f[k + 3] = p[k * stride];
    } else if (bdry == kPeriodic) {
#pragma unroll
        for (int k = -3; k <= 3; ++k) {
            int p = idxc + k;
            if (N >= 3) p = p < 0 ? p + N : (p >= N ? p - N : p);
            else        p = ((p % N) + N) % N;
            f[k + 3] = V[base + p * stride];
        }
    } else {
        const T lo = V[base], hi = V[base + (N - 1) * stride];
        const T slo = ghost_slope(lo, V[base + stride], bdry);
        const T shi = ghost_slope(hi, V[base + (N - 2) * stride], bdry);
#pragma unroll
        for (int k = -3; k <= 3; ++k) {
            const int p = idxc + k;
            T v = V[base + min(max(p, 0), N - 1) * stride];
            if (p < 0)     v = lo + T(-p) * slo;
            if (p > N - 1) v = hi + T(p - (N - 1)) * shi;
            f[k + 3] = v;
        }
    }
}

/// Fifth-order WENO derivatives at the centre of seven consecutive values,
/// left-biased (dL) and right-biased (dR), evaluated together. Returns
///     dc = (dL + dR) / 2   and   hj = (dR - dL) / 2,
/// the two combinations a Lax-Friedrichs scheme needs.
///
/// This is the scheme of Jiang and Peng (2000) with epsilon = 1e-6, written in
/// first and second differences of the divided differences D0..D5 so that both
/// sides share them. With E_k = D_{k+1} - D_k and s_k = E_{k+1} - E_k, the left
/// side has the smoothness indicators
///     b0 = 13/12 s0^2 + 1/4 (3 E1 - E0)^2
///     b1 = 13/12 s1^2 + 1/4 (E1 + E2)^2
///     b2 = 13/12 s2^2 + 1/4 (3 E2 - E3)^2,
/// the candidates p1 = D2 + E2/3 + E1/6, p0 = p1 - (s1 - s0)/3 and
/// p2 = p1 - (s2 - s1)/6, and the weights c_k / (epsilon + b_k)^2 with
/// c = (0.1, 0.6, 0.3). The right side is the mirror image. D is stored halved,
/// which absorbs the factors 1/4 in b_k and 1/2 in dc and hj.
///
/// The normalised weights are evaluated in two ways. FP64 multiplies through by
/// the denominators and needs one division for both sides. In FP32 those
/// products grow with the eighth power of the gradient and overflow from
/// |grad V| of about 1e4, so there each weight is formed as a ratio to the
/// smallest indicator. Both forms are good to a few units of round-off up to
/// |grad V| of 1e17. Beyond that the indicators or their products overflow: the
/// FP32 weights lose accuracy over one decade, then both forms give NaN, which
/// downloadValue() reports.
template <typename T>
__device__ __forceinline__ void weno5_pair(const T f[7], T half_inv_dx, T& dc, T& hj) {
    const T eps = T(1e-6), c13_3 = T(13.0 / 3.0);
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
    if (sizeof(T) == sizeof(float)) {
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
        T rec = T(1) / (dl * dr);
        ql = nl * dr * rec;
        qr = nr * dl * rec;
    }
    T L = D2 + (T(1.0 / 3.0) * (E2 - ql) + T(1.0 / 6.0) * E1);
    T R = D3 - (T(1.0 / 3.0) * (E2 - qr) + T(1.0 / 6.0) * E3);
    dc = L + R;
    hj = R - L;
}

/// Central derivative and half jump of one axis at grid index idxc. Element k
/// of the axis is V[base + k * stride].
template <typename T>
__device__ __forceinline__ void weno5_axis_cj(const T* __restrict__ V, int idxc, int N,
                                              int base, int stride, int bdry,
                                              T inv_dx, T& dc, T& hj) {
    T f[7];
    fetch7<T>(V, idxc, N, base, stride, bdry, f);
    weno5_pair<T>(f, T(0.5) * inv_dx, dc, hj);
}

/// The same as left- and right-biased derivatives, for upwind (Godunov) fluxes.
template <typename T>
__device__ __forceinline__ void weno5_axis(const T* __restrict__ V, int idxc, int N,
                                           int base, int stride, int bdry,
                                           T inv_dx, T& dL, T& dR) {
    T dc, hj;
    weno5_axis_cj<T>(V, idxc, N, base, stride, bdry, inv_dx, dc, hj);
    dL = dc - hj;
    dR = dc + hj;
}

/// End of a time step at one cell: the tube restriction, then the constraints
///     V <- max(obstacle, min(target, V)),
/// then the first-arrival time. The obstacle comes last because a state inside
/// an obstacle must not count as reached, even where a target overlaps it.
///
/// Written with comparisons instead of fmin/fmax on purpose: those return the
/// other argument for NaN, which would turn a failed cell into a plausible
/// "not reached". Here NaN survives and downloadValue() reports it. Infinity
/// needs a test of its own, or the old value or a constraint would replace it.
template <typename T>
__device__ __forceinline__ T finish_step(
    int idx, T v, T v_old, double dt,
    const T* obstacle, const T* target, double* ttr,
    int restrict_update, double t_now)
{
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

/// Combine step of the third-order SSP Runge-Kutta scheme. `r` is the
/// right-hand side at this cell and center == src[idx]. Stage 3 also finishes
/// the time step and may write in place (out == vold), because vold is only
/// read at the thread's own cell.
///   STAGE 1:  out = center + dt*r                       (src == vold == V)
///   STAGE 2:  out = 3/4 vold + 1/4 (center + dt*r)      (src == y1)
///   STAGE 3:  out = 1/3 vold + 2/3 (center + dt*r)      (src == y2)
template <typename T, int STAGE>
__device__ __forceinline__ void rk3_stage_write(
    int idx, T center, T r, T dt, const T* vold, T* out,
    const T* obstacle, const T* target, double* ttr,
    int restrict_update, double t_now)
{
    T v = center + dt * r;
    if (STAGE == 2) {
        v = T(0.75) * vold[idx] + T(0.25) * v;
    } else if (STAGE == 3) {
        const T v_old = vold[idx];
        v = T(1.0 / 3.0) * v_old + T(2.0 / 3.0) * v;
        v = finish_step<T>(idx, v, v_old, double(dt), obstacle, target, ttr, restrict_update, t_now);
    }
    out[idx] = v;
}

} // namespace gpu
} // namespace hjb
