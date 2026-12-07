# CalculusPE — The "Pro Enough" Guide to Calculus

A friendly, practical, zero-gatekeeping introduction to calculus for students and young engineers: intuition first, then the math, a worked example, and Python (NumPy + SymPy) to check it.

## Files in This Repository

- **[`pro-enough-calculus-guide.md`](pro-enough-calculus-guide.md)** — Full Markdown source (math, figures, Mermaid diagrams, exercises).
- **[`pro-enough-calculus-guide.html`](pro-enough-calculus-guide.html)** — Standalone, offline, print-ready HTML handout.
- **[`pro-enough-calculus-guide.pdf`](pro-enough-calculus-guide.pdf)** — Ready-to-share PDF version.
- **[`figures/`](figures/)** — SVG figures and `make_figures.py`, the script that regenerates them.
- **[`data/`](data/)** — The sample elevator ride (`elevator_accel.csv`, `elevator_pressure.csv`) and `make_elevator_data.py`, which generates it.

## What's Inside

1. **Part 1: Foundations** — Why calculus (90-second history: Archimedes, Newton, Leibniz, Cauchy, Weierstrass), setting up Python with `uv`, NumPy, SymPy and SciPy, functions, rates of change, limits, continuity, the IVT and bisection, and epsilon-delta (lightly).
2. **Part 2: The Derivative** — Slope and rate, the power/product/quotient/chain rules, implicit differentiation, exp/log/trig derivatives, curve sketching, linear approximation, Newton's method, optimization, related rates, and L'Hôpital's rule.
3. **Part 3: The Integral** — Riemann sums, the Fundamental Theorem, substitution, integration by parts, partial fractions, tables and CAS, area, volume, work, average value, probability densities, and improper integrals.
4. **Part 4: Series, Numerics and More Dimensions** — Sequences and series, Taylor series and why computers love them, finite differences and their errors, trapezoid and Simpson, partial derivatives, gradients, and gradient descent (and how it trains ML models).
5. **Part 5: Ride the Elevator** — A running project: record (or generate) a phone accelerometer trace of an elevator ride, integrate to velocity and height, beat noise and drift, differentiate to find jerk, fit an S-curve model, estimate the building's height three ways (including the barometer), and derive the minimum-jerk ride with SymPy.
6. **Part 6: When Things Go Wrong** — The "My answer is wrong, now what?" playbook (units, signs, limiting cases, estimates, numeric checks) and where calculus goes next.
7. **Appendix A:** Formula cheat sheet (limits, derivatives, integrals, series, numerics, Python one-liners, Greek letters).
8. **Appendix B:** A–Z glossary.
9. **Appendix C:** Where to learn more (books, courses, YouTube, communities).
10. **Appendix D:** Answers to every Try It Yourself problem.

## Try the Code

```bash
uv run --no-project --with numpy python data/make_elevator_data.py
uv run --no-project --with numpy --with matplotlib --with scipy --with sympy python figures/make_figures.py
```

## Build

```bash
~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py pro-enough-calculus-guide.md
```

Writes the `.html` and `.pdf` next to the Markdown (math rendered by MathJax, diagrams by Mermaid, both at build time).

## Read It Online

The latest edition of this guide, and the rest of the series, is free at **[proenough.com/guides](https://proenough.com/guides/)**.

## Suggest a Change

Corrections and improvements are welcome. [Open an issue](../../issues/new/choose) to flag a mistake, or send a pull request that edits `pro-enough-calculus-guide.md` (the HTML and PDF are rebuilt after merging). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the details.

## License

© 2026 Sam Posten, ProEnough LLC. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see [`LICENSE`](LICENSE)). You're free to read, print, share, and adapt it, including for classes and workshops, as long as you credit "Sam Posten, ProEnough LLC (proenough.com)" and share adapted versions under the same license.
