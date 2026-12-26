# Security policy

## Reporting a vulnerability

Report security problems privately through GitHub's vulnerability reporting:
<https://github.com/MirrorAI-corp/realtime-hjb/security/advisories/new>. Please
do not open a public issue for a security problem.

We acknowledge reports within 7 days and aim to publish a fix and a security
advisory within 90 days of the report. We agree the disclosure date with the
reporter and credit them in the advisory unless they ask us not to.

## Supported versions

Security fixes go into the latest release.

## Scope

RealtimeHJB is a numerical library. It opens no network connections and reads no
environment variables. `writeNpy`, `Solver::saveKernel` and `PlanSolver::saveKernels`
write the files that the caller names. Reports about memory safety in the host code, the
CUDA kernels, the generated kernels or the input checks are in scope.

Two things that it loads are programs, and must come from a source that you trust:

- **Kernel files** (`SolverOptions::kernel_file`). The library checks that a file fits
  the problem and is not damaged. That is no protection against a forged file: whoever
  can write it can run code on your GPU with the rights of your process. Protect it like
  the program itself.
- **NVIDIA's run-time compiler** `libnvrtc`, which the system's loader finds in the
  usual places, including `LD_LIBRARY_PATH`. It is opened when the first `hjb::Solver`
  compiles a kernel.

Formulas are built by your program. The library does not read models from files, and the
names of states and inputs do not reach the generated source.

The value functions it computes are only as good as the model and grid you give
it: a reachable set that is wrong because the dynamics or the resolution do not
match the real system is not a security vulnerability.
