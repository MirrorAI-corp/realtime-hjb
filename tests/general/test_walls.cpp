// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Obstacles that are thick enough for the grid must hold, however long the question is and wherever they point. Those that are not must
// be refused. The grid steps are 1.

#include "systems.hpp"

using namespace test;

namespace {

/// A place on a floor and a direction, for obstacles that do not follow the axes.
struct Place {
    double x, y, angle;
    Expr along(const Expr& a, const Expr& b) const { return (a - x) * std::cos(angle) + (b - y) * std::sin(angle); }
    Expr across(const Expr& a, const Expr& b) const { return (b - y) * std::cos(angle) - (a - x) * std::sin(angle); }
    Vector at(double along, double across) const {
        return {x + along * std::cos(angle) - across * std::sin(angle), y + along * std::sin(angle) + across * std::cos(angle)};
    }
};
Place somewhere(Random& random, double middle = 30) { return {random(middle, middle + 1), random(middle, middle + 1), random(0, M_PI / 2)}; }

/// Moves in every direction at speed 1, in a wind.
struct Floor {
    Model m;
    Expr x = m.state("x"), y = m.state("y");
    explicit Floor(double wind_x = 0, double wind_y = 0) {
        const auto u = m.control("u", Ball{2, 1.0});
        m.rate(x, u[0] + wind_x);
        m.rate(y, u[1] + wind_y);
    }
};
const std::vector<hjb::GridAxis> kFloor = {{0, 60, 61}, {0, 60, 61}};

} // namespace

// The value in a closed room is flat. Whatever the scheme adds at the corners must not bring it below 0, not even after 120 s, in
// which the room can be crossed seven times.
HJB_TEST(nobody_leaves_a_closed_room) {
    Random random(11);
    for (const double thick : {2.05, 4.0}) {
        for (const std::string kind : {"a room", "a room in a wind", "a room from a map of 0 and 1", "a room that moves"}) {
            int open = 0;
            for (int k = 0; k < 3; ++k) {
                const Place p = somewhere(random);
                const double A = random(4, 9), B = random(4, 9), wind = random(0, 2 * M_PI);
                const Floor f = kind == "a room in a wind" ? Floor(0.3 * std::cos(wind), 0.3 * std::sin(wind)) : Floor();
                const auto room = [&](const Expr& x, const Expr& y) { return max(abs(p.along(x, y)) - A, abs(p.across(x, y)) - B); };
                Expr inside = room(f.x, f.y), wall = max(inside - thick, -inside);
                double horizon = 120;
                if (kind == "a room that moves") {
                    horizon = 20;
                    inside = room(f.x - 0.4 * (f.m.time() - 10), f.y);
                    wall = max(inside - thick, -inside);
                }
                if (kind == "a room from a map of 0 and 1") {
                    Vector map;
                    for (int i = 0; i < 61 * 61; ++i) {
                        const double a = (i / 61 - p.x) * std::cos(p.angle) + (i % 61 - p.y) * std::sin(p.angle), b = (i % 61 - p.y) * std::cos(p.angle) - (i / 61 - p.x) * std::sin(p.angle);
                        const double out = std::max(std::fabs(a) - A, std::fabs(b) - B);
                        map.push_back(out >= 0 && out <= thick);
                    }
                    wall = 0.5 - hjb::Field("walls", {{0, 60, 61}, {0, 60, 61}}, map)({f.x, f.y});
                }
                const auto v = solve(reach(f.m, thick + 3 - inside).keepOut(wall), kFloor, horizon);
                const Vector start = {p.x - (horizon == 20 ? 4 : 0), p.y};
                open += v->verdict(start) != Verdict::NotGuaranteed || (horizon == 120 && std::isfinite(v->arrival(start)));
            }
            CHECK(open == 0, "%s with walls of %g grid steps: the way out of %d of 3 is not excluded", kind.c_str(), thick, open);
        }
    }
}

// The way out of a dead end is long, and nobody arrives sooner. The scheme must not find a shorter one through the wall.
HJB_TEST(a_dead_end_takes_time) {
    Random random(5);
    int sooner = 0, starts = 0;
    for (int k = 0; k < 8; ++k) {
        const Place p = somewhere(random, 43);
        const Floor f;
        const Expr s = p.along(f.x, f.y), q = p.across(f.x, f.y);
        // The pocket is |q| < 6, |s| < 20, open at s = -20.
        const Expr outer = max(abs(q) - 8.05, max(s - 22.05, -s - 20)), pocket = max(abs(q) - 6, s - 20);
        const auto v = solve(reach(f.m, 25 - s).keepOut(max(outer, -pocket)), {{0, 86, 87}, {0, 86, 87}}, 60);
        for (double a = 0; a < 19; a += 0.7)
            for (double b = -5.5; b < 5.6; b += 0.5) {
                const double least = (a + 20) + 45;
                ++starts;
                sooner += v->verdict(p.at(a, b)) == Verdict::Guaranteed || v->arrival(p.at(a, b)) < least - 2;
            }
    }
    CHECK(sooner == 0, "%d of %d states deep in a dead end arrive too soon", sooner, starts);
}

// A door in a wall is as thin as it is, not as thick as the wall.
HJB_TEST(a_thin_door_between_thick_walls_is_refused) {
    Random random(3);
    for (const double door : {0.3, 0.6, 1.0}) {
        int leaks = 0, accepted = 0, refused = 0;
        for (const double width : {2.0, 3.0, 5.0})
            for (int k = 0; k < 8; ++k) {
                const Place p = somewhere(random);
                const Floor f;
                const Expr s = p.along(f.x, f.y), q = p.across(f.x, f.y);
                const auto keep = [&](double leaf) { return min(max(abs(s) - 2.5, 0.5 * width - abs(q)), max(abs(s) - 0.5 * leaf, abs(q) - 0.5 * width - 1)); };
                const auto closed = [&](double leaf) { return solve(reach(f.m, 7 - s).keepOut(keep(leaf)), kFloor, 40)->verdict(p.at(-8, 0)) != Verdict::Guaranteed; };
                try {
                    leaks += !closed(door);
                    ++accepted;
                } catch (const std::invalid_argument&) {}
                try { closed(3); } catch (const std::invalid_argument&) { ++refused; }
            }
        CHECK(leaks == 0 && accepted <= 2, "doors of %g grid steps: %d of 24 are accepted, %d let states through", door, accepted, leaks);
        CHECK(refused == 0, "doors of 3 grid steps: %d of 24 are refused", refused);
    }
}

// The control only changes the speed along the wind, so nothing gets around the disc.
HJB_TEST(a_throttle_does_not_steer) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), u = m.control("u", Interval{-0.3, 0.3});
    const Place p = {162.3, 78.2, 0.4};
    m.rate(x, std::cos(p.angle) * (1 + u));
    m.rate(y, std::sin(p.angle) * (1 + u));
    const auto behind = [&](double radius, int& all) {
        int wrong = 0;
        const auto v = solve(reach(m, radius + 3 - p.along(x, y)).keepOut(hypot(x - p.x, y - p.y) - radius), {{0, 175, 176}, {0, 90, 91}}, 240);
        for (double way = radius + 3; way < 160; way += 0.7)
            for (double off = -radius; off <= radius; off += 0.25, ++all) wrong += v->verdict(p.at(-way, off)) == Verdict::Guaranteed;
        return wrong;
    };
    int all = 0;
    CHECK(rejects([&] { behind(1.5, all); }, "a drift carries them along"), "a disc of 3 grid steps is too thin for that way");
    for (const double radius : {2.5, 4.0}) {
        all = 0;
        const int wrong = behind(radius, all);
        CHECK(wrong == 0, "radius %g: %d of %d states that are carried into the disc are guaranteed to pass it", radius, wrong, all);
    }
}

// Of a disc that comes into the grid, only a small part is on the grid at first. That does not make it thin.
HJB_TEST(an_obstacle_may_come_from_outside_of_the_grid) {
    for (const double radius : {1.5, 5.0})
        for (const double speed : {0.3, 1.0}) {
            const Floor f;
            std::string message = "accepted";
            try { solve(reach(f.m, hypot(f.x - 40, f.y - 40) - 3).keepOut(hypot(f.x + radius + 1 - speed * f.m.time(), f.y - 20.3) - radius), kFloor, 10); }
            catch (const std::invalid_argument& e) { message = e.what(); }
            CHECK(message == "accepted", "radius %g, speed %g: %s", radius, speed, message.c_str());
        }
}

// What lies beyond the end of the grid does not matter if nobody can get there. The report says so for a floor with a wall all around,
// and names the axes otherwise. An unsafe strip does the same as a wall: who is in it has lost already.
HJB_TEST(the_report_looks_at_the_ends_of_the_grid) {
    const Floor f(0.3, 0);
    const auto says = [](const hjb::Solution& answer, const std::string& part) { return answer.report().find(part) != std::string::npos; };
    const Expr target = hypot(f.x - 20, f.y - 20) - 3, inside = max(abs(f.x - 30), abs(f.y - 30));
    const auto open = solve(reach(f.m, target), kFloor, 10), closed = solve(reach(f.m, target).keepOut(26.9 - inside), kFloor, 10);
    CHECK(says(*open, "leave it along 'x' (up to 1.3 per second), 'y' (up to 1 per second)") && says(*open, "an obstacle along its edge"), "an open floor");
    CHECK(says(*closed, "The edge of the grid has no influence on this answer"), "a wall all around");
    const auto one_way = solve(reach(f.m, target).keepOut(26.9 - abs(f.y - 30)), kFloor, 10);
    CHECK(says(*one_way, "leave it along 'x' (up to 1.3 per second).") && !says(*one_way, "'y' (up to"), "walls on two sides");
    const auto safe = solve(avoid(f.m, min(target, 26.9 - inside)), kFloor, 10);
    CHECK(says(*safe, "no influence"), "an unsafe strip all around");
}
