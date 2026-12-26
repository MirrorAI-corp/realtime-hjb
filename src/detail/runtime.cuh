// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The part of Session (session.hpp) that starts a solve with a kernel compiled by nvcc.

#include "detail/launch.hpp"
#include "detail/session.hpp"

namespace hjb {
namespace gpu {

/// Applies the value constraints to V0 and initialises the time-to-reach from
/// the result, so that V, TTR and labels agree from the first step on. V0 and the
/// obstacle are cut at `height`, see detail::ObstacleTerm.
template <typename T>
__global__ void init_state_kernel(T* v, double* ttr, T* obstacle, const T* target, T height, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T x = v[i];
    if (target && target[i] < x) x = target[i];
    if (x > height) x = height;
    if (obstacle) {
        if (obstacle[i] > height) obstacle[i] = height;
        if (x < obstacle[i]) x = obstacle[i];
    }
    v[i] = x;
    if (ttr) ttr[i] = (x <= T(0)) ? 0.0 : double(INFINITY);
}

template <typename T>
void Session::initState(T* v, double* ttr, T* obstacle, const T* target, int n, double height) {
    if (!ttr && !obstacle && !target) return;
    init_state_kernel<T><<<detail::blocksFor(n, 256), 256, 0, stream_>>>(v, ttr, obstacle, target, T(height), n);
    launched("init_state_kernel");
}

} // namespace gpu
} // namespace hjb
