# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

"""Draw docs/images/moments-{light,dark}.png, the counterexample of docs/reductions.md.

    python docs/images/make_moments_figure.py docs/images

Needs numpy and matplotlib.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")

THEMES = {
    "light": dict(bg="#ffffff", fg="#1f2328", muted="#59636e", grid="#d1d9e0", road="#afb8c1", fast="#2a78d6", slow="#eb6834"),
    "dark": dict(bg="#0d1117", fg="#e6edf3", muted="#9198a1", grid="#3d444d", road="#565e67", fast="#3987e5", slow="#d95926"),
}


def draw(theme):
    c = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": c["fg"], "axes.labelcolor": c["muted"],
                         "xtick.color": c["muted"], "ytick.color": c["muted"], "axes.edgecolor": c["grid"]})
    fig, ax = plt.subplots(figsize=(7.4, 4.1), facecolor=c["bg"])
    ax.set_facecolor(c["bg"])
    t = np.linspace(0, 2.8, 2801)
    at = {"fast": -1.5 + 2 * t, "slow": -1.5 + t}
    ax.fill_between(t, at["slow"], at["fast"], color=c["muted"], alpha=0.18, lw=0)
    ax.axhspan(0, 1, color=c["road"], alpha=0.55, lw=0)
    ax.text(0.05, 0.5, "road", va="center")
    for name, x in at.items():
        inside = (x >= -1e-9) & (x <= 1 + 1e-9)
        ax.plot(t, x, color=c[name], lw=2)
        ax.plot(t[inside], x[inside], color=c[name], lw=6, solid_capstyle="round")
        print(f"{name}: on the road from {t[inside][0]:.2f} to {t[inside][-1]:.2f} s")
    ax.text(1.53, 1.72, "2 m/s", ha="right", va="center")
    ax.text(2.56, 0.78, "1 m/s", ha="left", va="center")
    for moment, text, side in ((1.0, "at 1 s, the slow one\nis still in front of it", "right"),
                               (1.8, "at 1.8 s, the fast one\nis already behind it", "left")):
        ax.axvline(moment, color=c["muted"], lw=1, ls=(0, (4, 3)))
        ax.text(moment + (0.03 if side == "left" else -0.03), -1.25, text, fontsize=9.5, color=c["muted"], va="center", ha=side)
    ax.set_xlim(0, 2.8)
    ax.set_ylim(-1.5, 2)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position (m)")
    ax.tick_params(length=2.5, labelsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"moments-{theme}.png", dpi=110, facecolor=c["bg"], bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


for th in THEMES:
    draw(th)
