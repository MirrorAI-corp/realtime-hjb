# Contributing

RealtimeHJB is developed by Mirror AI, Corp. Changes to this repository are
made by its maintainers.

## Issues

Bug reports, questions and feature requests are welcome as
[issues](https://github.com/MirrorAI-corp/realtime-hjb/issues). For a bug,
include the RealtimeHJB version, the GPU, the CUDA version and the smallest
program that shows the problem.

## Pull requests

Only collaborators can open pull requests. If you want to change the code,
open an issue and describe the change; if it is accepted, a maintainer makes
it or adds you as a collaborator for it. A pull request must:

- build with `cmake --build build` and pass `ctest --test-dir build` on a GPU
  (CI has no GPU and runs only the host tests, `ctest --test-dir build -L host`);
- add a test for new behavior, against a closed-form solution where there is one;
- keep the code in the documentation correct: `ctest --test-dir build -R docs` compiles
  and runs it (`tests/docs_code.py` explains how);
- carry the SPDX license header on new files;
- be signed off under the [Developer Certificate of Origin](https://developercertificate.org/)
  (`git commit -s`).

Contributions are licensed under the Apache License, Version 2.0.
