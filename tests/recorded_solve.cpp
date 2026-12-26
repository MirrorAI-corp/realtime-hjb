// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "recorded_solve.hpp"

#include <stdexcept>

namespace {

[[noreturn]] void missing() { throw std::logic_error("a recorded solve answers no questions"); }

struct Record : hjb::detail::PolicySolution {
    hjb::detail::SolutionData data;
    explicit Record(hjb::detail::SolutionData d) : data(std::move(d)) {}
    const hjb::Problem& problem() const override { return data.problem; }
    double horizon() const override { return data.horizon; }
    bool settled() const override { return data.settled; }
    const hjb::Grid& grid() const override { return data.grid; }
    const hjb::ArrayND& values() const override { return data.values; }
    const hjb::ArrayND& arrivals() const override { return data.arrivals; }
    hjb::Bounds value(const std::vector<double>&) const override { missing(); }
    hjb::Verdict verdict(const std::vector<double>&, double) const override { missing(); }
    hjb::Verdict verdictOverBox(const std::vector<double>&, const std::vector<double>&, double) const override { missing(); }
    std::vector<double> gradient(const std::vector<double>&) const override { missing(); }
    hjb::BestInputs inputs(const std::vector<double>&, double) const override { missing(); }
    hjb::detail::Policy policy(const std::vector<double>&, double) const override { missing(); }
    hjb::ArrivalKind arrivalKind() const override { missing(); }
    double arrival(const std::vector<double>&) const override { missing(); }
    std::string report() const override { missing(); }
};

} // namespace

namespace test {
const hjb::detail::SolutionData& recorded(const hjb::Solution& s) { return static_cast<const Record&>(s).data; }
} // namespace test

namespace hjb {
namespace detail {
std::shared_ptr<const PolicySolution> makeSolution(SolutionData data) { return std::make_shared<Record>(std::move(data)); }
} // namespace detail
} // namespace hjb
