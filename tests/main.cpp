// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "harness.hpp"

#include <cstring>

// Usage: <program> [filter]. Exit status 0 if every selected test passes, 1 if
// one fails or the filter matches nothing.
int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : "";
    int run = 0, failed = 0;
    std::printf("RealtimeHJB %s tests\n", HJB_VERSION_STRING);
    for (const test::Case& c : test::cases()) {
        if (!std::strstr(c.name, filter)) continue;
        ++run;
        std::printf("%s\n", c.name);
        const int before = test::failedChecks();
        try {
            c.fn();
        } catch (const std::exception& e) {
            std::printf("  FAIL  unexpected exception: %s\n", e.what());
            ++test::failedChecks();
        }
        failed += test::failedChecks() != before;
    }
    if (run == 0) std::printf("no test matches \"%s\"\n", filter);
    std::printf("%d test(s) run, %d failed\n", run, failed);
    return run == 0 || failed ? 1 : 0;
}
