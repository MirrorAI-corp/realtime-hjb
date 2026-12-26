# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

"""Turn the code in the documentation into a program, so that a test can compile and run it.

    python3 tests/docs_code.py program.cpp README.md docs/*.md

The ```cpp blocks of a page belong together, in their order. A comment in the page

    <!-- cpp
    code that a reader does not need to see
    -->

begins a new part with new variables. "<!-- cpp -->" does so without code of its own, and
"<!-- cpp more" adds hidden code to the part before.
check(condition) in hidden code makes the test fail. A block with a main() is a part of its own.
Code that is not to be compiled goes into a ```c++ block.
"""
import pathlib
import re
import sys

BLOCK = re.compile(r"^(?P<open>```cpp|<!-- cpp more|<!-- cpp)(?: -->$|\n(?P<code>.*?)^(?:```|-->)$)", re.S | re.M)
HEAD = """
#include <hjb/hjb.hpp>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

static void check(bool holds, int line = __builtin_LINE()) {
    if (!holds) throw std::runtime_error("the check in line " + std::to_string(line) + " failed");
}
"""

includes, functions, calls = [], [], []
for name in sys.argv[2:]:
    page = pathlib.Path(name)
    text = page.read_text()
    parts = []   # of this page: whether another block can be added, where it begins, the code
    for block in BLOCK.finditer(text):
        line = text.count("\n", 0, block.start()) + 2
        lines = (block["code"] or "").split("\n")
        includes += [l for l in lines if l.startswith("#include") and l not in includes]
        code = f'#line {line} "{page.name}"\n' + "\n".join("" if l.startswith("#include") else l for l in lines)
        program = "int main(" in code
        if program:   # only the real main() returns 0 by itself
            code = code.rstrip().removesuffix("}") + "return 0;\n}\n"
        if program or block["open"] == "<!-- cpp" or not parts or parts[-1][0]:
            parts.append((program, line, code))
        else:
            parts[-1] = (False, parts[-1][1], parts[-1][2] + code)
    for program, line, code in parts:
        part = f"part{len(calls)}"
        functions.append(f"namespace {part} {{\n{code}}}\n" if program else f"namespace {part} {{ int main() {{\n{code}return 0;\n}} }}\n")
        calls.append(f'    failed += !runs("{page.name}, line {line}", {part}::main);')

pathlib.Path(sys.argv[1]).write_text("\n".join(includes) + HEAD + "\n".join(functions) + """
static bool runs(const char* where, int (*part)()) {
    std::printf("---- %s\\n", where);
    try {
        if (part() == 0) return true;
        std::printf("returned an error\\n");
    } catch (const std::exception& e) { std::printf("threw: %s\\n", e.what()); }
    return false;
}

int main() {
    int failed = 0;
""" + "\n".join(calls) + """
    std::printf("---- %d failed\\n", failed);
    return failed != 0;
}
""")
