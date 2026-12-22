# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

"""Plot the output of the examples.

    python examples/plot_slice.py air3d_V.npy          # Air3D: three heading slices
    python examples/plot_slice.py ttr.npy              # 2D time-to-reach map

An .npy file does not store the grid, so the axes assume the domain of the
example that wrote it: [-20, 20]^2 x [0, 2 pi) for a 3D array and [-1, 1]^2 for a
2D one, with any number of points. For another domain, give its corners:

    python examples/plot_slice.py V.npy --lower 0 -5 --upper 30 5

Needs numpy and matplotlib.
"""
import argparse
import math
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("file", nargs="?", help="2D or 3D array written by writeNpy")
parser.add_argument("--lower", type=float, nargs="+", metavar="X", help="lower corner of the grid, one number per axis")
parser.add_argument("--upper", type=float, nargs="+", metavar="X", help="upper corner of the grid, one number per axis")
args = parser.parse_args()
if args.file is None:
    parser.print_help()
    sys.exit(1)

import matplotlib.pyplot as plt
import numpy as np

try:
    V = np.load(args.file)
except (OSError, ValueError) as e:
    sys.exit(f"cannot read {args.file}: {e}")
if V.ndim not in (2, 3):
    sys.exit(f"don't know how to plot a {V.ndim}-D array")

lower = args.lower or ([-20, -20, 0] if V.ndim == 3 else [-1, -1])
upper = args.upper or ([20, 20, 2 * math.pi] if V.ndim == 3 else [1, 1])
if len(lower) != V.ndim or len(upper) != V.ndim or not all(a < b for a, b in zip(lower, upper)):
    sys.exit(f"--lower and --upper need {V.ndim} numbers each, with lower < upper")
print("axes: " + " x ".join(f"[{a:g}, {b:g}]" for a, b in zip(lower, upper))
      + ("" if args.lower and args.upper else " (the example's domain; see --lower and --upper)"))
x, y = (np.linspace(lower[d], upper[d], V.shape[d]) for d in (0, 1))

if V.ndim == 3:  # Air3D: (x, y, psi), psi periodic
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    n = V.shape[2]
    for ax, k in zip(axes, (0, n // 4, n // 2)):
        if V[:, :, k].min() <= 0:
            ax.contourf(x, y, V[:, :, k].T, levels=[-np.inf, 0], colors=["tab:red"], alpha=0.5)
        if V[:, :, k].min() <= 0 < V[:, :, k].max():
            ax.contour(x, y, V[:, :, k].T, levels=[0], colors="k")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        ax.set_title(f"psi = {lower[2] + (upper[2] - lower[2]) * k / n:.2f} rad")
        ax.set_aspect("equal")
    fig.suptitle("Air3D backward reachable tube (red: V <= 0)")
else:  # time-to-reach map
    T = np.where(np.isfinite(V), V, np.nan)
    plt.pcolormesh(x, y, T.T, shading="nearest")
    plt.gca().set_aspect("equal")
    plt.colorbar(label="time to reach")
    plt.title("Time-to-reach the target (blank: not reached)")

out = args.file.rsplit(".", 1)[0] + ".png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"wrote {out}")
