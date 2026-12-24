// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include "grid.hpp"
#include <vector>
#include <cstring>

namespace hjb {

/// Host array with one double per grid point, in the order of Grid::flatIndex
class ArrayND {
public:
    ArrayND() = default;
    explicit ArrayND(int size);
    explicit ArrayND(const Grid& grid);

    double& operator[](int i) { return host_data_[i]; }
    double  operator[](int i) const { return host_data_[i]; }

    double* data() { return host_data_.data(); }
    const double* data() const { return host_data_.data(); }

    int size() const { return static_cast<int>(host_data_.size()); }

    /// Resize. New entries are set to val, existing ones are kept.
    void resize(int n, double val = 0.0);

    /// Fill with a value
    void fill(double val);

    /// Copy from another array
    void copyFrom(const ArrayND& other);

    std::vector<double>& hostVec() { return host_data_; }
    const std::vector<double>& hostVec() const { return host_data_; }

private:
    std::vector<double> host_data_;
};

} // namespace hjb
