// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// What generated kernels call besides stage.hpp and the functions of CUDA. NaN comes
/// through: fmin() would return the other argument, and a part of a set would be gone
/// without a message.

#include "detail/stage.hpp"

namespace hjb {
namespace detail {

#if !defined(__CUDACC__)
using std::floor;
#endif

template <typename T>
HJB_HD T minimum(T a, T b) { return a < b || isnan(a) ? a : b; }
template <typename T>
HJB_HD T maximum(T a, T b) { return a > b || isnan(a) ? a : b; }

/// A set must have a finite formula. log(0) can be infinite in single precision although the host found a number: then
/// this is NaN, which the solve reports. Infinity would be cut to an ordinary height.
template <typename T>
HJB_HD T finiteSet(T v) { return isinf(v) ? T(INFINITY) * T(0) : v; }

/// x to the power N >= 1.
template <int N, typename T>
HJB_HD T power(T x) {
    if constexpr (N == 1) {
        return x;
    } else if constexpr (N % 2) {
        return x * power<N - 1>(x);
    } else {
        const T root = power<N / 2>(x);
        return root * root;
    }
}

/// A position on one axis of a table: between two points, or beyond the end.
template <typename T>
struct Place {
    int lower, upper;
    T weight;       // of the upper point
    bool outside;   // where the table is constant
};

/// `start` is the first point of the axis and `points_per_unit` the inverse of the distance
/// between two. A periodic axis goes on from its last point to its first.
template <int POINTS, bool PERIODIC, typename T>
HJB_HD Place<T> place(T at, T start, T points_per_unit) {
    constexpr int kCells = PERIODIC ? POINTS : POINTS - 1;
    T s = (at - start) * points_per_unit;
    if (PERIODIC) s -= floor(s * (T(1) / T(kCells))) * T(kCells);
    const bool outside = s < T(0) || s > T(kCells);
    if (s < T(0)) s = T(0);
    if (s > T(kCells)) s = T(kCells);
    int i = int(s);
    if (i > kCells - 1) i = kCells - 1;
    return {i, PERIODIC && i == POINTS - 1 ? 0 : i + 1, s - T(i), outside};
}

/// The table at a position, linear between its points, whose last axis runs fastest.
/// SLOPE_AXIS >= 0 asks for the derivative along that axis instead, per distance of two
/// points.
template <int SLOPE_AXIS = -1, int N, typename T>
HJB_HD T interpolate(const T* values, const Place<T> (&at)[N], const int (&points)[N]) {
    if (SLOPE_AXIS >= 0 && at[SLOPE_AXIS < 0 ? 0 : SLOPE_AXIS].outside) return T(0);
    T sum = T(0);
    HJB_UNROLL
    for (int corner = 0; corner < 1 << N; ++corner) {
        T weight = T(1);
        int index = 0;
        HJB_UNROLL
        for (int d = 0; d < N; ++d) {
            const bool high = corner >> d & 1;
            index = index * points[d] + (high ? at[d].upper : at[d].lower);
            weight *= d == SLOPE_AXIS ? (high ? T(1) : T(-1)) : high ? at[d].weight : T(1) - at[d].weight;
        }
        sum += weight * values[index];
    }
    return sum;
}

} // namespace detail
} // namespace hjb
