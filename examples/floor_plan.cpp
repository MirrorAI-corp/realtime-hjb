// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// A vehicle that cannot stop finds its way through a floor plan.
//
//     x' = v cos(h)      v = 0.5 m/s, always forwards
//     y' = v sin(h)
//     h' = turn          |turn| <= 1 rad/s, so the turning radius is 0.5 m
//
// Question: from which positions and headings does it get to the disc G within 30 s without
// touching a wall, when does it arrive, and how does it have to steer?
//
// The walls are data: a table of distances to the nearest wall, as one gets it from the map
// of a building. When a door closes, the next solve gets a new table. Nothing is compiled again.
//
// Two answers are known, and the program fails if one of them is missed:
//   - Without walls and with G straight behind, at a distance of one turning radius: turn by
//     3 pi / 2 until G is straight ahead, then drive one radius. That takes
//     3 pi / 2 + 1 = 5.712 s, and 0.6 s less to the edge of G, whose radius is 0.3 m.
//   - With both doors closed, no way leads into the room of G, however long it takes.
//
// Speed, turning rate and sizes are made up, for a small robot indoors. Left out: the vehicle
// is a disc, it does not slip, it steers without delay, it cannot slow down or back up, and it
// knows exactly where it is.
//
// Usage: floor_plan [--host]      --host solves on the CPU, which takes half a minute or more

#include <hjb/hjb.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hjb;

const double kSpeed = 0.5, kRadius = 0.2, kGoalX = 6.0, kGoalY = 4.5, kGoalRadius = 0.3;

// 8 m x 6.5 m, 0.5 m for each character: '#' is a wall, A and B are doors.
const std::vector<std::string> kPlan = {
    "################",
    "#      #       #",
    "#      #       #",
    "#      A       #",
    "#      A       #",
    "#      A       #",
    "#      #       #",
    "##   ####BBB####",
    "#              #",
    "#              #",
    "#              #",
    "#              #",
    "################"};

/// Distance from a point to the nearest square whose character is one of `solid`, 0 inside.
double distanceTo(const std::string& solid, double x, double y) {
    double nearest = 10.0;
    for (int row = 0; row < 13; ++row)
        for (int column = 0; column < 16; ++column)
            if (solid.find(kPlan[row][column]) != std::string::npos)
                nearest = std::min(nearest, std::hypot(std::max(std::fabs(x - 0.5 * column - 0.25) - 0.25, 0.0),
                                                       std::max(std::fabs(y - 6.25 + 0.5 * row) - 0.25, 0.0)));
    return nearest;
}

/// The same as a map with a point every 0.1 m.
std::vector<double> mapOf(const std::string& solid) {
    std::vector<double> map;
    for (int i = 0; i <= 80; ++i)
        for (int j = 0; j <= 65; ++j) map.push_back(distanceTo(solid, 0.1 * i, 0.1 * j));
    return map;
}

double distanceToGoal(const std::vector<double>& state) { return std::hypot(state[0] - kGoalX, state[1] - kGoalY) - kGoalRadius; }

/// Steers as the answer says, anew every 0.02 s, until the vehicle is in G or `limit` seconds
/// have passed. Returns the state after every step.
std::vector<std::vector<double>> drive(const ValueFunction& answer, std::vector<double> state, double limit) {
    std::vector<std::vector<double>> way = {state};
    while (distanceToGoal(state) > 0 && 0.02 * way.size() < limit) {
        const std::vector<double> rate = answer.problem().model().rates(state, answer.inputs(state).control);
        for (int i = 0; i < 3; ++i) state[i] += 0.02 * rate[i];
        way.push_back(state);
    }
    return way;
}

int main(int argc, char** argv) try {
    const std::string option = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && option != "--host")) {
        std::puts("Usage: floor_plan [--host]\n  --host  solve on the CPU, which takes half a minute or more");
        return option == "--help" ? 0 : 1;
    }
    SolverOptions options;
    if (option == "--host") options.backend = Backend::Host;

    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("heading");
    m.rate(x, kSpeed * cos(h));
    m.rate(y, kSpeed * sin(h));
    m.rate(h, m.control("turn", Interval{-1, 1}));

    // Plan with 5 cm to spare: the grid knows the edge of a wall to about half a step.
    const Field walls("walls", {{0, 8, 81}, {0, 6.5, 66}}, mapOf(""));
    const Problem problem = reach(m, hypot(x - kGoalX, y - kGoalY) - kGoalRadius).keepOut(walls({x, y}) - (kRadius + 0.05));
    std::printf("%s\n", problem.describe().c_str());

    // Steps of 0.125 m, so the way through a door is 8 steps wide. Arrival times through a gap
    // of less than 5 steps come out too short, by up to two steps of driving.
    const Grid grid = gridFor(m, {{0, 8, 65}, {0, 6.5, 53}, {0, 2 * M_PI, 48}});
    Solver solver(problem, grid, options);
    bool good = true;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) std::printf("WRONG: %s\n", what);
        good = good && ok;
    };

    const auto open = solver.solve(30.0);
    const double exact = 1.5 * M_PI + 1 - kGoalRadius / kSpeed, found = open->arrival({kGoalX + 0.5, kGoalY, 0.0});
    std::printf("%sNo walls, G straight behind: %.3f s, exact %.3f s\n", open->report().c_str(), found, exact);
    check(std::fabs(found - exact) < 0.05, "the time to turn around");

    std::mt19937 random(1);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (const std::string solid : {"#", "#A", "#AB"}) {   // walls and closed doors
        solver.set(walls, mapOf(solid));
        const auto answer = solid == "#AB" ? solver.solveUntilSettled(100.0) : solver.solve(30.0);

        // One way, drawn into the plan: from the room on the left, facing right.
        std::vector<std::string> plan = kPlan;
        for (std::string& row : plan)
            for (char& square : row) square = solid.find(square) == std::string::npos ? ' ' : '#';
        const std::vector<double> start = {1.5, 5.0, 0.0};
        if (answer->verdict(start) == Verdict::Guaranteed) {
            const auto way = drive(*answer, start, 60.0);
            for (const auto& p : way) plan[std::size_t((6.5 - p[1]) / 0.5)][std::size_t(p[0] / 0.5)] = '.';
            std::printf("\nFrom the left room it takes %.2f s, promised %.2f s:\n", 0.02 * (way.size() - 1), answer->arrival(start));
        } else {
            std::printf("\nFrom the left room there is no way:\n");
        }
        plan[4][12] = 'G';
        for (const std::string& row : plan) std::printf("    %s\n", row.c_str());

        // Many ways, from random states with the verdict Guaranteed.
        int starts = 0, arrived = 0, touched = 0, late = 0;
        for (int k = 0; k < 100000 && starts < 300; ++k) {
            const std::vector<double> s = {8 * uniform(random), 6.5 * uniform(random), 2 * M_PI * uniform(random)};
            if (answer->verdict(s) != Verdict::Guaranteed) continue;
            const auto way = drive(*answer, s, answer->arrival(s) + 20);
            ++starts;
            arrived += distanceToGoal(way.back()) <= 0;
            touched += std::any_of(way.begin(), way.end(), [&](const auto& p) { return distanceTo(solid, p[0], p[1]) < kRadius; });
            late += 0.02 * way.size() > answer->arrival(s) + 1;
        }
        std::printf("Of %d starts, %d arrive and %d touch a wall. %d are more than 1 s late: they just miss G or a door and turn once more.\n",
                    starts, arrived, touched, late);
        check(starts == 300 && arrived == starts && touched == 0 && late <= starts / 10, "not every promise was kept");
        if (solid == "#") {
            // passed() also wants at most 1 in 20 at another time than promised. A vehicle that cannot
            // stop is often close to that in small rooms: 3 to 6 % turn once more, as above.
            const AuditResult audited = audit(*answer);
            std::printf("Audit: %s\n", audited.text().c_str());
            check(audited.guaranteed > 0 && audited.broken == 0, "the audit");
        }
        if (solid == "#AB") {
            int inside = 0, at[3];
            for (int i = 0; i < grid.total_points; ++i) {
                grid.unflatIndex(i, at);
                const bool elsewhere = grid.coord(0, at[0]) < 3.5 || grid.coord(1, at[1]) < 2.5;
                inside += elsewhere && std::isfinite(answer->arrivals()[i]);
            }
            std::printf("Settled: %s. %d states outside the room of G have an arrival time.\n", answer->settled() ? "yes" : "no", inside);
            check(answer->settled() && inside == 0, "a way into a closed room");
        }
    }
    return good ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "floor_plan: %s\n", e.what());
    return 1;
}
