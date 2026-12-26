// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The GPU program for a Question: its formulas as a system for stage.hpp, and what the
/// host has to put into that system.
///
/// What the kernel does not have to compute at every point of every stage it gets from the
/// host, in double precision: numbers that are the same for all points, and tables for parts
/// of the formulas that depend on a few of the axes only. New values of a parameter or a Field
/// change these numbers and tables, never the text. The text has no other numbers than halves
/// and quarters of whole ones, because a value like cos(0.3) can differ in its last digit
/// between two computers, and a saved kernel would then be refused on one of them.

#include "detail/formula.hpp"
#include "detail/question.hpp"
#include "hjb/core/types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace hjb {
namespace detail {

class KernelSource {
public:
    /// `order` as in stagesOf().
    KernelSource(const Question& question, Precision precision, int order);

    std::string text;

    /// The kernels, as Program::kernels wants them: the start, the stages 1 to stagesOf(order)
    /// and, for data that do not change over time, movement_kernel().
    std::vector<std::string> kernels;

    // The members of the system in the text, in this order: a pointer to each table, a
    // pointer to the values of each Field that is looked up in the kernel, the numbers of the
    // rates, of the target, of the wall and of ridges(), and the numbers of Tuning, those of a wall if there is one.

    struct Table {
        Tape formula;           // of one value
        std::uint64_t axes;     // it has the points of these, a bit for each; the last runs fastest
    };
    std::vector<Table> tables;
    std::vector<int> fields;    // numbers in Question::fields

    /// Numbers that are the same for all points.
    class Numbers {
    public:
        /// In the order of the text, at a point without x.
        std::vector<double> at(const Point& p) const;
        std::size_t size() const { return entries_.size(); }
        bool moving() const { return moving_; }   // they depend on time

    private:
        friend class KernelWriter;
        struct Number {
            int result;         // of values_, or -1
            bool inverse;
            double value;       // without a result
        };
        Tape values_;
        std::vector<Number> entries_;
        bool moving_ = false;
    };
    static constexpr int kSets = 4;
    Numbers numbers[kSets];     // of the rates, the target, the wall and ridges()

    /// The operations behind a function of the text, but for ridges(), which are among those of the rates.
    struct Function {
        Tape tape;                    // its results are all its entries
        std::vector<int> results;     // the entries that the function needs
        std::vector<char> computed;   // for each entry: in the kernel. Others come from the host.

        /// A number that single precision cannot hold, or can hold but not divide by, given the
        /// ranges of all entries. In a kernel it would become 0 or infinity, and 1 / infinity is a
        /// number again.
        std::optional<double> misfit(const Range* values) const;
    };
    std::vector<Function> functions;
};

} // namespace detail
} // namespace hjb
