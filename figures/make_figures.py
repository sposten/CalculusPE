#!/usr/bin/env python3
"""Rebuild every SVG figure in "The Pro Enough Guide to Calculus".

Run from the repo root:
  uv run --no-project --with numpy --with matplotlib --with scipy --with sympy \
      python figures/make_figures.py
(Run data/make_elevator_data.py first if data/elevator_accel.csv is missing.)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
BLUE, RED, GREEN, INK, GREY = "#2563eb", "#dc2626", "#16a34a", "#0f172a", "#94a3b8"
plt.rcParams.update({
    "svg.fonttype": "path", "font.size": 11, "axes.labelsize": 11,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / f"{name}.svg", format="svg", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote", name)


# 1. Secants turning into the tangent ------------------------------------------
def fig_secant():
    f = lambda x: x**2
    x = np.linspace(-0.2, 2.6, 300)
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(x, f(x), color=INK, label="$f(x)=x^2$")
    for h, c in [(1.5, GREY), (0.8, BLUE), (0.3, GREEN)]:
        m = (f(1 + h) - f(1)) / h
        ax.plot(x, f(1) + m * (x - 1), color=c, lw=1.4, ls="--", label=f"secant, $h={h}$, slope {m:.1f}")
        ax.plot([1 + h], [f(1 + h)], "o", color=c)
    ax.plot(x, 1 + 2 * (x - 1), color=RED, lw=2, label="tangent at $x=1$, slope 2")
    ax.plot([1], [1], "o", color=RED)
    ax.set_xlim(-0.2, 2.6); ax.set_ylim(-1, 6.5)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.legend(loc="upper left", fontsize=9.5)
    save(fig, "fig01_secant_tangent")


# 2. Three ways continuity fails ------------------------------------------------
def fig_continuity():
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6))
    x = np.linspace(-2, 2, 400)
    axs[0].plot(x, x + 1, color=BLUE)
    axs[0].plot([1], [2], "o", mfc="white", mec=BLUE, ms=7)
    axs[0].set_title("hole: $(x^2-1)/(x-1)$", fontsize=10)
    xl, xr = x[x < 0], x[x >= 0]
    axs[1].plot(xl, np.zeros_like(xl), color=BLUE); axs[1].plot(xr, np.ones_like(xr), color=BLUE)
    axs[1].plot([0], [0], "o", mfc="white", mec=BLUE, ms=7); axs[1].plot([0], [1], "o", color=BLUE, ms=7)
    axs[1].set_ylim(-0.5, 1.5); axs[1].set_title("jump: step function", fontsize=10)
    for part in (x[x < -0.05], x[x > 0.05]):
        axs[2].plot(part, 1 / part, color=BLUE)
    axs[2].axvline(0, color=GREY, ls=":", lw=1)
    axs[2].set_ylim(-8, 8); axs[2].set_title("blow-up: $1/x$", fontsize=10)
    for a in axs:
        a.set_xlabel("$x$")
    save(fig, "fig02_continuity")


# 3. f, f', f'' -----------------------------------------------------------------
def fig_sketch():
    x = np.linspace(-2.3, 2.3, 400)
    f, fp, fpp = x**3 - 3 * x, 3 * x**2 - 3, 6 * x
    fig, axs = plt.subplots(3, 1, figsize=(6.5, 4.6), sharex=True)
    for a, y, lab, c in zip(axs, (f, fp, fpp), ("$f(x)=x^3-3x$", "$f'(x)=3x^2-3$", "$f''(x)=6x$"), (INK, BLUE, GREEN)):
        a.plot(x, y, color=c); a.axhline(0, color=GREY, lw=0.8); a.set_ylabel(lab, fontsize=10)
    axs[0].plot([-1, 1], [2, -2], "o", color=RED)
    axs[0].annotate("local max", (-1, 2), (-2.2, 1.2), fontsize=9.5, arrowprops=dict(arrowstyle="->", color=INK))
    axs[0].annotate("local min", (1, -2), (1.35, -4.4), fontsize=9.5, arrowprops=dict(arrowstyle="->", color=INK))
    axs[0].plot([0], [0], "s", color=GREEN)
    axs[1].plot([-1, 1], [0, 0], "o", color=RED)
    axs[2].plot([0], [0], "s", color=GREEN)
    axs[2].set_xlabel("$x$")
    save(fig, "fig03_f_fp_fpp")


# 4. Linear approximation and Newton's method -----------------------------------
def fig_linear_newton():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0))
    x = np.linspace(0.5, 9, 300)
    axs[0].plot(x, np.sqrt(x), color=INK, label=r"$\sqrt{x}$")
    axs[0].plot(x, 2 + (x - 4) / 4, color=RED, ls="--", label="tangent at 4")
    axs[0].plot([4], [2], "o", color=RED)
    axs[0].legend(fontsize=9.5); axs[0].set_xlabel("$x$")
    f = lambda x: x**2 - 2
    x = np.linspace(0.8, 3.2, 300)
    axs[1].plot(x, f(x), color=INK, label="$x^2-2$"); axs[1].axhline(0, color=GREY, lw=0.8)
    xn = 3.0
    for k, c in enumerate((BLUE, GREEN, RED)):
        x1 = xn - f(xn) / (2 * xn)
        axs[1].plot([xn, xn], [0, f(xn)], color=GREY, lw=0.8, ls=":")
        axs[1].plot([xn, x1], [f(xn), 0], color=c, lw=1.5, label=f"step {k + 1}: {x1:.4f}")
        xn = x1
    axs[1].legend(fontsize=9, loc="upper left"); axs[1].set_xlabel("$x$")
    save(fig, "fig04_linear_newton")


# 5. Riemann sums ----------------------------------------------------------------
def fig_riemann():
    f = lambda x: x**2
    a, b, n = 0, 2, 6
    dx = (b - a) / n
    xs = np.linspace(a, b, 300)
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.5), sharey=True)
    for ax, (name, off) in zip(axs, (("left", 0), ("midpoint", 0.5), ("right", 1))):
        left = a + dx * np.arange(n)
        h = f(left + off * dx)
        ax.bar(left, h, width=dx, align="edge", color=BLUE, alpha=0.25, edgecolor=BLUE)
        ax.plot(xs, f(xs), color=INK)
        ax.set_title(f"{name}: {np.sum(h) * dx:.3f}", fontsize=10)
        ax.set_xlabel("$x$")
    save(fig, "fig05_riemann")


# 6. A probability density -------------------------------------------------------
def fig_density():
    x = np.linspace(-4, 4, 400)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.plot(x, norm.pdf(x), color=INK)
    m = (x >= -1) & (x <= 1)
    ax.fill_between(x[m], norm.pdf(x[m]), color=BLUE, alpha=0.3)
    ax.text(0, 0.15, f"area = {norm.cdf(1) - norm.cdf(-1):.4f}", ha="center", fontsize=10.5)
    ax.set_xlabel("$x$ (standard deviations from the mean)"); ax.set_ylabel("density $p(x)$")
    save(fig, "fig06_density")


# 7. Taylor polynomials of sin ---------------------------------------------------
def fig_taylor():
    x = np.linspace(-2 * np.pi, 2 * np.pi, 600)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(x, np.sin(x), color=INK, lw=3, label=r"$\sin x$")
    from math import factorial
    terms = np.zeros_like(x)
    colors = (GREY, BLUE, GREEN, RED)
    for k, c in zip(range(4), colors):
        n = 2 * k + 1
        terms = terms + (-1) ** k * x**n / factorial(n)
        ax.plot(x, terms, color=c, lw=1.5, ls="--", label=f"degree {n}")
    ax.set_ylim(-2.2, 2.2); ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel("$x$"); ax.legend(ncol=5, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    save(fig, "fig07_taylor_sin")


# 8. Numerical errors -------------------------------------------------------------
def fig_numerics():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0))
    h = np.logspace(-15, 0, 200)
    x0 = 1.0
    fwd = np.abs((np.sin(x0 + h) - np.sin(x0)) / h - np.cos(x0))
    cen = np.abs((np.sin(x0 + h) - np.sin(x0 - h)) / (2 * h) - np.cos(x0))
    axs[0].loglog(h, fwd, color=BLUE, lw=1.2, label="forward")
    axs[0].loglog(h, cen, color=RED, lw=1.2, label="central")
    axs[0].set_xlabel("step $h$"); axs[0].set_ylabel("error in $f'(1)$"); axs[0].legend(fontsize=9.5)
    ns = 2 ** np.arange(1, 11)
    exact = 2.0
    tr, si = [], []
    for n in ns:
        x = np.linspace(0, np.pi, n + 1); y = np.sin(x); dx = np.pi / n
        tr.append(abs(dx * (y.sum() - (y[0] + y[-1]) / 2) - exact))
        si.append(abs(dx / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()) - exact))
    axs[1].loglog(ns, tr, "o-", color=BLUE, lw=1.2, ms=4, label="trapezoid")
    axs[1].loglog(ns, si, "s-", color=GREEN, lw=1.2, ms=4, label="Simpson")
    axs[1].set_xlabel("intervals $n$"); axs[1].set_ylabel(r"error in $\int_0^\pi \sin x\,dx$"); axs[1].legend(fontsize=9.5)
    save(fig, "fig08_numerical_errors")


# 9. Gradient descent --------------------------------------------------------------
def fig_gd():
    f = lambda x, y: x**2 + 5 * y**2
    X, Y = np.meshgrid(np.linspace(-3.2, 3.2, 200), np.linspace(-2, 2, 200))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.contour(X, Y, f(X, Y), levels=[0.5, 2, 5, 10, 18, 28], colors=GREY, linewidths=0.8)
    for lr, c in ((0.05, BLUE), (0.18, RED)):
        p = np.array([-3.0, 1.5]); path = [p.copy()]
        for _ in range(25):
            p = p - lr * np.array([2 * p[0], 10 * p[1]]); path.append(p.copy())
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], "o-", color=c, ms=3, lw=1.2, label=f"learning rate {lr}")
    ax.plot([0], [0], "*", color=INK, ms=12)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.set_aspect("equal"); ax.legend(fontsize=9.5, loc="upper right")
    save(fig, "fig09_gradient_descent")


# Elevator figures ------------------------------------------------------------------
def load():
    d = np.genfromtxt(DATA / "elevator_accel.csv", delimiter=",", skip_header=1)
    return d[:, 0], d[:, 3]


def fig_elevator_raw():
    t, az = load()
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.plot(t, az, color=BLUE, lw=0.7)
    ax.axhline(9.81, color=RED, ls="--", lw=1.2, label="9.81 (textbook $g$)")
    ax.axhline(az[t < 3].mean(), color=GREEN, lw=1.2, label=f"still-phone mean {az[t < 3].mean():.3f}")
    ax.axvspan(0, 3, color=GREEN, alpha=0.08); ax.axvspan(t[-1] - 3, t[-1], color=GREEN, alpha=0.08)
    ax.set_xlabel("time $t$ (s)"); ax.set_ylabel("$a_z$ (m/s$^2$)"); ax.legend(fontsize=9.5, loc="upper right")
    save(fig, "fig10_elevator_raw")


def fig_elevator_integrated():
    t, az = load()
    g0, g1 = az[t < 3].mean(), az[t > t[-1] - 3].mean()
    ta, tb = 1.5, t[-1] - 1.5
    fixes = {
        "subtract 9.81": az - 9.81,
        "subtract start mean": az - g0,
        "subtract bias line": az - (g0 + (g1 - g0) * (t - ta) / (tb - ta)),
    }
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0))
    for (lab, a), c in zip(fixes.items(), (RED, BLUE, GREEN)):
        v = cumulative_trapezoid(a, t, initial=0)
        z = cumulative_trapezoid(v, t, initial=0)
        axs[0].plot(t, v, color=c, lw=1.3, label=lab)
        axs[1].plot(t, z, color=c, lw=1.3, label=f"{z[-1]:.1f} m")
    axs[0].set_ylim(-0.2, 5.2); axs[0].set_xlabel("$t$ (s)"); axs[0].set_ylabel("velocity (m/s)"); axs[0].legend(fontsize=8.5, loc="upper left")
    axs[1].set_xlabel("$t$ (s)"); axs[1].set_ylabel("height (m)"); axs[1].legend(fontsize=8.5, loc="upper left")
    save(fig, "fig11_elevator_integrated")


def fig_elevator_jerk():
    t, az = load()
    a = az - az[t < 3].mean()
    j_raw = np.gradient(a, t)
    tu = np.arange(t[0], t[-1], 0.01)
    j_s = savgol_filter(np.interp(tu, t, a), 51, 2, deriv=1, delta=0.01)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.plot(t, j_raw, color=GREY, lw=0.5, label="np.gradient on raw data")
    ax.plot(tu, j_s, color=RED, lw=1.6, label="Savitzky-Golay derivative")
    ax.set_ylim(-6, 6); ax.set_xlabel("$t$ (s)"); ax.set_ylabel("jerk (m/s$^3$)")
    ax.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    save(fig, "fig12_elevator_jerk")


def fig_min_jerk():
    D, T = 36.0, 17.7
    t = np.linspace(0, T, 800)
    tau = t / T
    x = D * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
    v = D / T * (30 * tau**2 - 60 * tau**3 + 30 * tau**4)
    acc = D / T**2 * (60 * tau - 180 * tau**2 + 120 * tau**3)
    A, J, tj, ta, tc = 1.0, 1.25, 0.8, 1.7, 11.1
    t1 = 2 * tj + ta

    def bump(s):
        return np.where(s < 0, 0, np.where(s < tj, J * s, np.where(s < tj + ta, A, np.where(s < t1, A - J * (s - tj - ta), 0))))
    a_s = bump(t) - bump(t - t1 - tc)
    v_s = cumulative_trapezoid(a_s, t, initial=0)
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0))
    axs[0].plot(t, v_s, color=BLUE, label="S-curve (real elevator)")
    axs[0].plot(t, v, color=RED, ls="--", label="minimum jerk")
    axs[0].set_xlabel("$t$ (s)"); axs[0].set_ylabel("velocity (m/s)")
    fig.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.52, 1.04), ncol=2)
    axs[1].plot(t, a_s, color=BLUE); axs[1].plot(t, acc, color=RED, ls="--")
    axs[1].set_xlabel("$t$ (s)"); axs[1].set_ylabel("acceleration (m/s$^2$)")
    save(fig, "fig13_min_jerk")


if __name__ == "__main__":
    for fn in (fig_secant, fig_continuity, fig_sketch, fig_linear_newton, fig_riemann, fig_density,
               fig_taylor, fig_numerics, fig_gd, fig_elevator_raw, fig_elevator_integrated,
               fig_elevator_jerk, fig_min_jerk):
        fn()
