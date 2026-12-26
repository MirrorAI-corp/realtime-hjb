// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// How the cells of a grid are spread over the threads of a GPU; threadCell() in
/// stage.hpp is the other side. For host code, also outside nvcc.

#include "detail/stage.hpp"

#include <vector_types.h>

namespace hjb {
namespace detail {

/// Number of blocks of `block` threads that cover n cells.
inline int blocksFor(int n, int block) { return n / block + (n % block != 0); }

struct LaunchShape {
    dim3 blocks, block;
};

/// The fastest shape by measurement on an RTX 4000 Ada. Blocks of consecutive cells
/// are the default: no thread is idle at the grid edges. In FP32, where memory
/// rather than arithmetic limits the kernel, compact blocks share more of the
/// stencil between threads: tiles of 8 x 16 cells in 2D (about 7 % faster), bricks
/// of 4 x 4 x 8 in 3D (up to 13 %, unless many of their threads fall outside the
/// grid). In 4D no brick is faster, and grids of more dimensions use blocks too.
template <typename T, int D>
LaunchShape launchShape(const GridView<T, D>& g) {
    constexpr int kMaxBlocks = 65535;   // CUDA's limit for gridDim.y and gridDim.z
    if constexpr (sizeof(T) == sizeof(float) && D == 2) {
        const dim3 cover(blocksFor(g.N[1], 16), blocksFor(g.N[0], 8));
        if (cover.y <= kMaxBlocks) return {cover, dim3(16, 8)};
    }
    if constexpr (sizeof(T) == sizeof(float) && D == 3) {
        const dim3 cover(blocksFor(g.N[2], 8), blocksFor(g.N[1], 4), blocksFor(g.N[0], 4));
        const double threads = 128.0 * cover.x * cover.y * cover.z;
        if (cover.y <= kMaxBlocks && cover.z <= kMaxBlocks && g.cells >= 0.85 * threads) return {cover, dim3(8, 4, 4)};
    }
    // A 200 x 200 grid in blocks of 256 would be only 157 blocks, which spreads
    // unevenly over the multiprocessors.
    const int block = D <= 2 ? 128 : 256;
    return {dim3(blocksFor(g.cells, block)), dim3(block)};
}

} // namespace detail
} // namespace hjb
