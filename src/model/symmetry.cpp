// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// Finds reductions. What is found here is only a proposal, and restate() proves it. A formula is
/// a sum of independent products of atoms, so it is zero only if the factor of each product is.
/// That makes the conditions linear in what is looked for, and nothing has to be guessed or
/// sampled. Atoms that depend on each other in a way that the algebra does not see can only hide a
/// reduction.

#include "detail/reduction.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace hjb {
namespace detail {

namespace {

using Polynomial = Algebra::Polynomial;
using Row = std::vector<double>;
using Matrix = std::vector<Row>;

constexpr double kSmall = 1e-9;   // of numbers around 1 that should be 0

/// v without round-off, if it is as good as a whole number.
double cleaned(double v) {
    const double whole = std::round(v);
    return std::fabs(v - whole) < 1e-12 * std::max(1.0, std::fabs(whole)) ? whole : v;
}

Row unit(std::size_t size, std::size_t i) {
    Row row(size);
    row[i] = 1.0;
    return row;
}

/// The linear combinations of some rows.
class RowSpace {
public:
    explicit RowSpace(std::size_t columns) : columns_(columns) {}

    std::size_t size() const { return basis_.size(); }
    bool full() const { return size() == columns_; }

    void add(Row row) {
        if (full() || !takeOut(row)) return;
        basis_.emplace_back();
        for (std::size_t i = 0; i < columns_; ++i)
            if (std::fabs(row[i]) > 1e-15) basis_.back().emplace_back(i, row[i]);
    }
    bool contains(Row row) const { return !takeOut(row); }

    /// A basis in which row k is 1 in column pivots[k], where all others are 0. The pivots are the
    /// first possible ones in the given order of the columns.
    struct Echelon {
        std::vector<Row> rows;
        std::vector<std::size_t> pivots;
    };
    Echelon echelon(const std::vector<std::size_t>& order) const {
        Echelon e;
        e.rows.assign(size(), Row(columns_));
        for (std::size_t k = 0; k < size(); ++k)
            for (const auto& entry : basis_[k]) e.rows[k][entry.first] = entry.second;
        for (const std::size_t c : order) {
            const std::size_t k = e.pivots.size();
            if (k == e.rows.size()) break;
            const auto largest = std::max_element(e.rows.begin() + std::ptrdiff_t(k), e.rows.end(), [&](const Row& a, const Row& b) {
                return std::fabs(a[c]) < std::fabs(b[c]);
            });
            if (std::fabs((*largest)[c]) < kSmall) continue;
            std::swap(e.rows[k], *largest);
            const double pivot = e.rows[k][c];
            for (double& v : e.rows[k]) v /= pivot;
            for (std::size_t r = 0; r < e.rows.size(); ++r) {
                const double factor = e.rows[r][c];
                if (r == k || factor == 0) continue;
                for (std::size_t i = 0; i < columns_; ++i) e.rows[r][i] -= factor * e.rows[k][i];
                e.rows[r][c] = 0.0;
            }
            e.pivots.push_back(c);
        }
        for (Row& row : e.rows) for (double& v : row) v = cleaned(v);
        return e;
    }

private:
    /// Leaves the part of the row that is at right angles to the basis, of length 1. False if there
    /// is none.
    bool takeOut(Row& row) const {
        if (!normalize(row, 0.0)) return false;
        for (const auto& b : basis_) {
            double along = 0.0;
            for (const auto& entry : b) along += entry.second * row[entry.first];
            for (const auto& entry : b) row[entry.first] -= along * entry.second;
        }
        return normalize(row, kSmall);
    }

    static bool normalize(Row& row, double smallest) {
        double largest = 0.0, squares = 0.0;   // squares alone could overflow
        for (const double v : row) largest = std::max(largest, std::fabs(v));
        if (!(largest > smallest)) return false;
        for (double& v : row) { v /= largest; squares += v * v; }
        for (double& v : row) v /= std::sqrt(squares);
        return true;
    }

    std::size_t columns_;
    /// At right angles to each other, of length 1. Most entries are 0, so only the others are kept.
    std::vector<std::vector<std::pair<std::size_t, double>>> basis_;
};

/// 0, 1, ...
std::vector<std::size_t> columns(std::size_t n) {
    std::vector<std::size_t> out(n);
    std::iota(out.begin(), out.end(), std::size_t(0));
    return out;
}

/// sum of factors[i] * terms[i]
Expr combination(const Row& factors, const std::vector<Expr>& terms) {
    Expr sum;
    for (std::size_t i = 0; i < terms.size(); ++i) {
        if (factors[i] > 0) sum += factors[i] * terms[i];
        else if (factors[i] < 0) sum -= -factors[i] * terms[i];
    }
    return sum;
}

/// `name`, or with a mark if a parameter, an input or another state is called that already.
std::string unusedName(const ModelData& model, const std::vector<std::string>& others, std::string name) {
    const auto taken = [&](const auto& list) {
        return std::any_of(list.begin(), list.end(), [&](const auto& s) { return s.name == name; });
    };
    while (taken(model.inputs) || taken(model.parameters) || std::find(others.begin(), others.end(), name) != others.end()) name += "'";
    return name;
}

} // namespace

std::size_t rank(const std::vector<std::vector<double>>& rows) {
    if (rows.empty()) return 0;
    RowSpace space(rows[0].size());
    for (const Row& row : rows) space.add(row);
    return space.size();
}

// ---- states that do not matter ------------------------------------------------------

/// The rows L of z = L x span every direction in which a part of the question changes. A part of
/// z' is a part as well, so its directions come in too, until nothing is added.
Search withoutUnusedStates(const Problem& problem) {
    const ModelData& m = problem.model().data();
    const std::vector<Expr> x = problem.model().states();
    const Game game(problem.model(), problem.goal());
    const std::size_t n = x.size();
    Algebra algebra;
    RowSpace space(n);
    const auto follow = [&](const Polynomial& p) {
        std::map<Algebra::Monomial, Row> slopes;
        for (std::size_t j = 0; j < n; ++j)
            for (const auto& t : algebra.derivative(p, x[j])) {
                Row& row = slopes[t.first];
                row.resize(n);
                row[j] = t.second.value;
            }
        for (const auto& s : slopes) space.add(s.second);
    };
    for (const Polynomial& p : partsOf(algebra, problem, game, {}).others) follow(p);
    for (std::size_t before = 0; space.size() > before && !space.full();) {
        before = space.size();
        // Where a state stops at a limit depends on that state alone.
        for (std::size_t v = 0; v < n; ++v) {
            if (!m.states[v].limits) continue;
            const std::vector<Row> rows = space.echelon(columns(n)).rows;
            if (std::any_of(rows.begin(), rows.end(), [&](const Row& r) { return r[v] != 0; })) space.add(unit(n, v));
        }
        std::vector<std::vector<Expr>> L;
        for (const Row& r : space.echelon(columns(n)).rows) L.emplace_back(r.begin(), r.end());
        const Parts parts = partsOf(algebra, problem, game, L);
        for (const Polynomial& p : parts.drift) follow(p);
        for (const auto& square : parts.squares) for (const Polynomial& p : square) follow(p);
    }
    if (space.full()) return {};

    // An angle is the first state of its combination, so that the combination is an angle with the
    // same period.
    std::vector<std::size_t> order = columns(n);
    std::stable_partition(order.begin(), order.end(), [&](std::size_t i) { return m.states[i].angle; });
    const RowSpace::Echelon e = space.echelon(order);
    // In the order of the states that the combinations begin with.
    std::map<std::size_t, Row> rows;
    for (std::size_t k = 0; k < e.rows.size(); ++k) rows.emplace(e.pivots[k], e.rows[k]);
    std::vector<std::string> names;
    std::vector<Expr> coordinates;
    for (const auto& r : rows) {
        coordinates.push_back(combination(r.second, x));
        const std::string text = coordinates.back().text();
        names.push_back(coordinates.back().node()->op == Op::State ? text : unusedName(m, names, "(" + text + ")"));
    }
    Search out;
    out.what = "only " + quoted(names) + (names.size() == 1 ? " matters" : " matter");
    for (const double rest : {0.0, 1.0}) {   // of the states that do not matter; a formula may divide by them
        try {
            out.found = restate(problem, names, coordinates, [rows, n, rest](const std::vector<Expr>& z) {
                std::vector<Expr> state(n, Expr(rest));
                std::size_t k = 0;
                for (const auto& r : rows) {
                    double sum = 0.0;
                    for (std::size_t i = 0; i < n; ++i) if (!rows.count(i)) sum += r.second[i];
                    state[r.first] = z[k++] - rest * sum;
                }
                return state;
            });
            out.remark.clear();
            return out;
        } catch (const std::invalid_argument& error) {
            out.remark = "It seems that " + out.what + ", but this could not be proved: " + error.what();
        }
    }
    return out;
}

// ---- motions that change nothing ----------------------------------------------------

namespace {

Matrix product(const Matrix& a, const Matrix& b) {
    Matrix out(a.size(), Row(b[0].size()));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t k = 0; k < b.size(); ++k)
            if (a[i][k] != 0) for (std::size_t j = 0; j < b[0].size(); ++j) out[i][j] += a[i][k] * b[k][j];
    return out;
}

/// a + factor * b
Matrix sum(Matrix a, double factor, const Matrix& b) {
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < a.size(); ++j) a[i][j] += factor * b[i][j];
    return a;
}

/// The absolute value of the largest entry.
double size(const Matrix& a) {
    double largest = 0.0;
    for (const Row& row : a) for (const double v : row) largest = std::max(largest, std::fabs(v));
    return largest;
}

/// A motion x' = A x + a as the matrix of (x, 1)' = M (x, 1).
struct Motion {
    Matrix M;

    /// The unknowns are the entries of A by rows, then a.
    Motion(const Row& unknowns, std::size_t n) : M(n + 1, Row(n + 1)) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) M[i][j] = unknowns[i * n + j];
            M[i][n] = unknowns[n * n + i];
        }
    }

    /// The states moved until state j, which grows at the rate 1, is 0: the exponential of -x_j M times
    /// (x, 1). Nothing if that needs more than one frequency, or grows exponentially.
    std::optional<std::vector<Expr>> until(std::size_t j, const std::vector<Expr>& x) const {
        const std::size_t n = x.size();
        const Matrix zero(n + 1, Row(n + 1));
        Matrix one = zero;
        for (std::size_t i = 0; i <= n; ++i) one[i][i] = 1.0;
        // M turns some directions with a frequency f, where M^2 = -f^2, and has a finite Taylor series
        // along the others. Those do not show in the traces of M^2 and M^4, which are -2 f^2 and 2 f^4
        // for each pair of directions that turn.
        const Matrix square = product(M, M);
        double trace2 = 0.0, trace4 = 0.0;
        for (std::size_t i = 0; i <= n; ++i) {
            trace2 += square[i][i];
            for (std::size_t k = 0; k <= n; ++k) trace4 += square[i][k] * square[k][i];
        }
        const double frequency = trace2 < 0 ? cleaned(std::sqrt(-trace4 / trace2)) : 0.0;
        // A power that is high enough is 0 along the others. Along those that turn, its exponent is a multiple of
        // 4, because it takes two states besides x_j to turn, and so it is 1.
        Matrix power = frequency > 0 ? sum(zero, 1 / frequency, M) : M;
        const Matrix again = product(power, power);
        for (std::size_t exponent = 1; exponent <= n; exponent *= 2) power = product(power, power);
        if (frequency > 0 ? size(sum(product(again, power), 1.0, power)) > kSmall * size(power) : size(power) > kSmall) return {};
        const Matrix turning = frequency > 0 ? power : zero;
        const Matrix sideways = product(M, turning);
        std::vector<Expr> X = x;
        X.push_back(1.0);
        const auto row = [&](const Matrix& m, std::size_t i, double factor) {
            Row r = m[i];
            for (double& v : r) v = cleaned(v * factor);
            return combination(r, X);
        };
        Matrix series = sum(one, -1.0, turning);   // M^k / k! along the other directions
        std::vector<Expr> out(n);
        for (std::size_t k = 0; size(series) > kSmall; ++k) {
            for (std::size_t i = 0; i < n; ++i) {
                const Expr term = row(series, i, k % 2 ? -1.0 : 1.0);
                out[i] += k == 0 ? term : pow(x[j], int(k)) * term;
            }
            series = sum(zero, 1 / double(k + 1), product(M, series));
        }
        if (frequency > 0)
            for (std::size_t i = 0; i < n; ++i)
                out[i] += cos(frequency * x[j]) * row(turning, i, 1.0) + sin(frequency * x[j]) * row(sideways, i, -1 / frequency);
        return out;
    }

    /// "x' = -y, y' = x, h' = 1"
    std::string text(const std::vector<Expr>& x) const {
        std::vector<Expr> X = x;
        X.push_back(1.0);
        std::string out;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const Expr rate = combination(M[i], X);
            if (!rate.isConstant() || rate.constant() != 0) out += (out.empty() ? "" : ", ") + x[i].text() + "' = " + rate.text();
        }
        return out;
    }
};

/// A measure for the largest sum alpha_i / width_i, which sets the time step, on grids of several
/// sizes around 0.
double largestSpeed(const Problem& problem) {
    const Game game(problem.model(), problem.goal());
    const ModelData& m = problem.model().data();
    Random random;
    std::vector<double> x(m.states.size()), alpha(x.size()), width(x.size());
    double largest[3] = {};
    for (int test = 0; test < 3000; ++test) {
        const double size = std::pow(10.0, test % 3);
        for (std::size_t i = 0; i < x.size(); ++i) {
            const auto& limits = m.states[i].limits;
            const double lo = limits ? limits->lo : m.states[i].angle ? 0.0 : -size;
            width[i] = limits ? limits->hi - limits->lo : m.states[i].angle ? 6.283 : 2 * size;
            x[i] = random(lo, lo + width[i]);
        }
        Point at;
        at.x = x.data();
        game.dissipation(at, alpha.data());
        double sum = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) sum += alpha[i] / width[i];
        largest[test % 3] = std::max(largest[test % 3], sum);   // without states where it is not defined
    }
    return largest[0] + largest[1] + largest[2];
}

/// The parts of a question in its own states.
struct Analysis {
    const ModelData& model;
    std::vector<Expr> x;
    Game game;
    Algebra algebra;
    Parts parts;

    explicit Analysis(const Problem& problem)
        : model(problem.model().data()), x(problem.model().states()), game(problem.model(), problem.goal()) {
        std::vector<std::vector<Expr>> identity(x.size(), std::vector<Expr>(x.size(), Expr(0.0)));
        for (std::size_t i = 0; i < x.size(); ++i) identity[i][i] = 1.0;
        parts = partsOf(algebra, problem, game, identity);
    }
};

/// The conditions for a motion xi = A x + a that changes nothing, one row each: along it, a formula
/// of the question must not change, D b xi = A b for the drift b, and D S xi = A S + S A^T for a
/// square S.
RowSpace conditions(Analysis& a) {
    const std::size_t n = a.x.size();
    RowSpace space(n * n + n);
    std::vector<Polynomial> states;
    for (const Expr& x : a.x) states.push_back(a.algebra.polynomial(x));

    std::vector<Polynomial> condition(n * n + n);   // the factor of every unknown
    const auto along = [&](const Polynomial& p) {
        for (std::size_t l = 0; l < n; ++l) {
            const Polynomial slope = a.algebra.derivative(p, a.x[l]);
            if (slope.empty()) continue;
            condition[n * n + l] = Algebra::add(condition[n * n + l], slope);
            for (std::size_t k = 0; k < n; ++k)
                condition[l * n + k] = Algebra::add(condition[l * n + k], a.algebra.multiply(slope, states[k]));
        }
    };
    const auto subtract = [&](std::size_t i, std::size_t k, const Polynomial& p) {   // A_ik p
        condition[i * n + k] = Algebra::add(condition[i * n + k], p, -1.0);
    };
    const auto finish = [&] {
        std::map<Algebra::Monomial, Row> rows;
        for (std::size_t u = 0; u < condition.size(); ++u) {
            for (const auto& t : condition[u]) {
                Row& row = rows[t.first];
                row.resize(condition.size());
                row[u] = t.second.value;
            }
            condition[u].clear();
        }
        for (const auto& r : rows) space.add(r.second);
    };

    for (const Polynomial& p : a.parts.others) { along(p); finish(); }
    for (std::size_t i = 0; i < n; ++i) {
        along(a.parts.drift[i]);
        for (std::size_t k = 0; k < n; ++k) subtract(i, k, a.parts.drift[k]);
        finish();
    }
    for (const std::vector<Polynomial>& square : a.parts.squares)
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = i; j < n; ++j) {
                along(square[i * n + j]);
                for (std::size_t k = 0; k < n; ++k) {
                    subtract(i, k, square[k * n + j]);
                    subtract(j, k, square[i * n + k]);
                }
                finish();
            }
    // A state with limits must stay where it is.
    for (std::size_t v = 0; v < n; ++v) {
        if (!a.model.states[v].limits) continue;
        for (std::size_t k = 0; k < n; ++k) space.add(unit(n * n + n, v * n + k));
        space.add(unit(n * n + n, n * n + v));
    }
    return space;
}

/// A solution of the conditions in which the unknown `free` is 1 and most others are 0.
Row solution(const RowSpace::Echelon& e, std::size_t free, std::size_t size) {
    Row out = unit(size, free);
    for (std::size_t k = 0; k < e.rows.size(); ++k) out[e.pivots[k]] = -e.rows[k][free];
    return out;
}

} // namespace

Search withoutMotion(const Problem& problem) {
    Analysis a(problem);
    const std::size_t n = a.x.size(), unknowns = n * n + n;
    const RowSpace space = conditions(a);
    Search best;
    if (space.full()) {
        if (!a.algebra.multipliedOut())
            best.remark = "a formula has too many terms when it is multiplied out, so there may be a smaller problem that was not found; if you know "
                          "coordinates for it, give them and their inverse to reduce()";
        return best;
    }

    // If a state moves at a constant rate, every state can be moved to where that one is 0, and there
    // is only one way to. Of several such states, the one is best that lets the solver take the
    // largest steps: seen from a frame that turns fast, everything else moves fast.
    double speed = INFINITY;
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t free = n * n + j;   // its rate
        RowSpace constant = space;
        for (std::size_t k = 0; k < n; ++k) constant.add(unit(unknowns, j * n + k));
        if (constant.contains(unit(unknowns, free))) continue;
        std::vector<std::size_t> order = columns(unknowns);
        order.erase(order.begin() + std::ptrdiff_t(free));
        order.push_back(free);
        const Motion motion(solution(constant.echelon(order), free, unknowns), n);
        const std::string frozen = a.model.states[j].name;
        const std::string what = "nothing changes with the motion " + motion.text(a.x) + ", so '" + frozen + "' can be 0";
        const auto moved = motion.until(j, a.x);
        if (!moved) {
            best.remark = what + ", but the library cannot write down that motion";
            continue;
        }
        std::vector<std::string> names;
        std::vector<Expr> coordinates;
        for (std::size_t i = 0; i < n; ++i) {
            if (i == j) continue;
            const Expr& e_i = (*moved)[i];
            std::string name = a.model.states[i].name;
            if (e_i.node() != a.x[i].node()) {
                const bool turns = std::any_of(motion.M[i].begin(), motion.M[i].end() - 1, [](double v) { return v != 0; });
                if (!name.empty() && name.front() == '(' && name.back() == ')') name = name.substr(1, name.size() - 2);
                name = turns ? "(" + name + " | " + frozen + " = 0)" : "(" + e_i.text() + ")";
            }
            names.push_back(unusedName(a.model, names, name));
            coordinates.push_back(e_i);
        }
        try {
            Restated r = restate(problem, names, coordinates, [j](std::vector<Expr> z) {
                z.insert(z.begin() + std::ptrdiff_t(j), Expr(0.0));
                return z;
            });
            const double here = largestSpeed(r.problem);
            if (best.found && !(here < speed * (1 - 1e-6))) continue;
            speed = here;
            best.found = std::move(r);
            best.what = what;
        } catch (const std::invalid_argument& error) {
            best.remark = what + ", but this could not be proved: " + error.what();
        }
    }
    if (best.found) {
        best.remark.clear();
        return best;
    }

    // What remains has no state that moves at a constant rate. How many states could go is the
    // number of independent directions at a typical state.
    const RowSpace::Echelon e = space.echelon(columns(unknowns));
    Random random;
    std::vector<double> x(n);
    for (double& v : x) v = random(1, 2);
    RowSpace directions(n);
    std::string motions;
    for (std::size_t free = 0; free < unknowns; ++free) {
        if (std::find(e.pivots.begin(), e.pivots.end(), free) != e.pivots.end()) continue;
        const Motion motion(solution(e, free, unknowns), n);
        Row direction(n);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = motion.M[i][n];
            for (std::size_t k = 0; k < n; ++k) direction[i] += motion.M[i][k] * x[k];
        }
        directions.add(direction);
        motions += "\n        " + motion.text(a.x);
    }
    if (best.remark.empty())
        best.remark = "nothing changes with a motion like" + motions + "\n    so the number of states can go down from " + std::to_string(n) + " to " +
                      std::to_string(n - directions.size()) + ", with coordinates that stay the same along it, for example a "
                      "distance.\n    There are states that the motion leaves where they are, and the coordinates have no slope "
                      "there. To use it, give\n    the coordinates and their inverse to reduce(), and a grid that begins about "
                      "half a cell from those states or inside the set";
    return best;
}

} // namespace detail
} // namespace hjb
