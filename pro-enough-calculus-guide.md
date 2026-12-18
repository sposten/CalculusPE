# The "Pro Enough" Guide to Calculus

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! If you're a student or an early-career engineer, calculus probably reached you in one of two ways: as a wall of symbols you had to survive for an exam, or as the thing everyone says you "need" for physics, machine learning, graphics, robotics and finance without anyone quite showing you why. This guide is here to fix the second problem and make the first one a lot less scary.

Calculus is the mathematics of change. Anything that moves, grows, cools, fills, drains, speeds up or wears out is described by calculus, and so is every program that trains a neural network, simulates a game world, prices an option or steers a drone. Under the notation there are really only two ideas: the **derivative** (how fast is this changing *right now*?) and the **integral** (how much has piled up *so far*?). The Fundamental Theorem of Calculus says those two ideas undo each other. That's the whole plot; everything else is technique.

You don't need to be a mathematician to use it well. You need to be **Pro Enough**: able to read the notation without flinching, set a problem up from words, grind through the standard cases by hand, check your answer with a computer, and smell when a result is nonsense. That last skill matters more than any trick, and we'll practice it constantly. Where this guide gives you the engineer's version of an idea instead of the full proof, it says so and points to where the proof lives.

The layout follows how you'll actually learn it. **Part 1** sets up your tools and builds functions, rates and limits. **Part 2** is the derivative and everything it's good for: rules, curve sketching, approximation, optimization, related rates and L'Hôpital. **Part 3** is the integral: Riemann sums, the Fundamental Theorem, techniques, and applications from volume to probability. **Part 4** covers series, Taylor polynomials, numerical methods, and a first taste of several variables with gradients and gradient descent. **Part 5** is one running project, **"Ride the Elevator"**: you'll take accelerometer data from a phone riding an elevator (a realistic sample file is included if you don't have a phone handy), integrate it into velocity and height, fight noise and drift, differentiate it, fit a model, estimate the building's height, and design a smoother ride. **Part 6** is the "My answer is wrong, now what?" playbook and a map of where to go next. The appendices are a formula sheet, a glossary, a reading list, and answers to every exercise.

**Prerequisites:** high-school algebra (factoring, exponents, solving equations, graphing lines). Trigonometry helps a lot from Part 2 on; *The "Pro Enough" Guide to Trigonometry* is the companion that covers it.

*Last updated: December 2026. The mathematics here doesn't change, but Python library versions, phone sensor apps and their export formats do, so double-check install commands and CSV column names against the current documentation.*

---

## Part 1: Foundations: Functions, Rates and Limits

### 1. Why Calculus? (And the 90-Second History Lesson)

#### Why You'll Actually Use It

Here is a short, honest list of places calculus shows up in an engineer's week:

- **Physics and engineering:** velocity is the derivative of position; distance is the integral of speed. Every game-engine or flight-controller simulation is a loop adding up tiny changes.
- **Machine learning:** training nudges millions of numbers in the direction that lowers an error. That direction is a gradient, a bundle of derivatives.
- **Signals and sensors:** turning an accelerometer trace into a position is integration done numerically.
- **Graphics and money:** smooth curves, lighting, compound interest and probability all lean on it.

You'll rarely do a page of symbolic integration at work, but you'll constantly set integrals and derivatives up, estimate them, and check a computer's answer.

#### The 90-Second Origin Story

1. **Around 250 BC, Archimedes** found the area of a parabolic segment by filling it with ever-smaller triangles and showing the total could only be one value. That "squeeze it with pieces that get smaller and smaller" move is the ancestor of the integral.
2. **The 1660s, Isaac Newton** worked out his "method of fluxions" to describe motion and gravity: how quantities flow and change in time. He used it in his physics but was slow to publish the method itself.
3. **1684–1686, Gottfried Wilhelm Leibniz** independently published his version (differential calculus in 1684, integrals in 1686), with the notation we still use: $\dv{y}{x}$ for derivatives and the stretched S, $\int$, for "sum." His notation won because it is easy to calculate with.
4. **The priority fight** between Newton's and Leibniz's camps was bitter and lasted decades. Today both get credit: they discovered the same thing, from different directions.
5. **The 1800s, Cauchy and then Weierstrass** made it rigorous. Early calculus used "infinitely small" quantities that nobody could define cleanly; they replaced them with **limits** and the precise $\varepsilon$-$\delta$ language you'll meet in Section 6.

The two big ideas and how they connect fit in one picture. The arrows going right are derivatives; the arrows going left are integrals. Part 5 walks this exact chain with real data.

```mermaid
flowchart LR
    X["Position x(t)"] -- "derivative" --> V["Velocity v(t)"]
    V -- "derivative" --> A["Acceleration a(t)"]
    A -- "derivative" --> J["Jerk j(t)"]
    J -. "integral" .-> A
    A -. "integral" .-> V
    V -. "integral" .-> X
```

> **Try It Yourself (3 mins):** You drive 120 km in 1.5 hours. What was your average speed? Now name one moment when your speedometer almost certainly read *more* than that average, and one when it read less. The gap between "average over a trip" and "reading at an instant" is exactly what Part 2 is about.

### 2. Setting Up Your Calculus Lab

Calculus by hand builds understanding; calculus by computer catches your mistakes. You want both from day one, so take ten minutes to set up a small lab.

#### The Tools and What Each Is For

| Tool | What it does | Use it for |
| :--- | :--- | :--- |
| **Python 3** | The language that glues it together | Every code example in this guide |
| **NumPy** | Fast arrays of numbers | Numeric work: sampling functions, data, sums |
| **SymPy** | Symbolic math (a free computer algebra system, CAS) | Exact derivatives, integrals, limits, series |
| **SciPy** | Scientific routines built on NumPy | Numerical integration, curve fitting, optimization |
| **matplotlib** | Plotting | Seeing what your function actually looks like |
| **Desmos / GeoGebra** | Free graphing in the browser | Quick "what does this look like" sketches |
| **Wolfram Alpha** | Free web answer engine | Checking a hand calculation in seconds |

#### One Command to Get Going

If you don't have a terminal you're comfortable with yet, *The "Pro Enough" New User's Guide to Linux* covers that. The easiest way to get Python plus libraries without fighting your system is **`uv`**, a fast Python package and project manager. Install it once (see `docs.astral.sh/uv`), then:

```bash
# Run any script with the libraries it needs, no virtual-env fuss:
uv run --no-project --with numpy --with scipy --with sympy --with matplotlib python my_script.py

# Or open a Jupyter notebook in your browser with the same libraries:
uv run --no-project --with jupyterlab --with numpy --with scipy --with sympy --with matplotlib jupyter lab
```

A notebook is ideal for this guide: one cell per example, and plots appear inline.

#### Your First Symbolic and Numeric Check

```python
import numpy as np
import sympy as sp

x = sp.symbols("x")
f = x**3 - 3*x
print("f'(x) =", sp.diff(f, x))                # derivative, exactly
print("integral =", sp.integrate(f, (x, 0, 2)))  # definite integral, exactly

xs = np.linspace(0, 2, 5)                        # 5 evenly spaced points
print("samples:", xs**3 - 3*xs)
```

```text
f'(x) = 3*x**2 - 3
integral = -2
samples: [ 0.    -1.375 -2.    -1.125  2.   ]
```

**SymPy** gives exact answers in symbols; **NumPy** gives numbers at points. Use SymPy to check algebra and NumPy for data, which never comes as a formula.

> [!TIP]
> **Work each example by hand first, then check with SymPy.** A disagreement means a mistake or a misunderstanding; both are worth finding.

> **Try It Yourself (5 mins):** Install `uv`, run the code above, then change `f` to `sp.sin(x)**2` and print `sp.diff(f, x)`. SymPy prints `2*sin(x)*cos(x)`. Ask it for `sp.simplify(sp.diff(f, x) - sp.sin(2*x))` and explain the result using a double-angle identity.

### 3. Functions: The Machines Calculus Works On

#### The Idea

A **function** is a machine: put in an input, get exactly one output. We write $f(x)$ for "the output of $f$ when the input is $x$." The set of allowed inputs is the **domain**; the set of outputs it can produce is the **range**. Calculus studies how the output responds when you nudge the input.

Real functions you'll meet in this guide:

- Distance a dropped ball has fallen: $s(t) = 4.9t^2$ meters after $t$ seconds (using $g \approx 9.8\ \text{m/s}^2$).
- Money with continuous growth: $A(t) = A_0 e^{rt}$.
- Phone accelerometer: $a(t)$, known only at sampled times, with noise. No formula at all.

That last kind is common in engineering, and it's why we'll learn numerical calculus alongside the symbolic kind.

#### The Families Worth Knowing by Sight

| Family | Example | Shape and behavior |
| :--- | :--- | :--- |
| Linear | $f(x) = 2x + 1$ | Straight line; constant rate of change |
| Polynomial | $x^3 - 3x$ | Smooth hills and valleys; ends go to $\pm\infty$ |
| Rational | $1/x$, $\dfrac{x^2-1}{x-1}$ | Can blow up or have holes where the denominator is 0 |
| Exponential | $e^x$, $2^x$ | Rate of growth proportional to size |
| Logarithmic | $\ln x$ | Inverse of $e^x$; grows ever more slowly |
| Trigonometric | $\sin x$, $\cos x$ | Repeats every $2\pi$; models anything periodic |

#### Building New Functions from Old

Three operations come up constantly, and each gets its own derivative rule in Part 2:

- **Arithmetic:** $f + g$, $f \cdot g$, $f / g$.
- **Composition:** $f(g(x))$, "feed the output of $g$ into $f$." For example $\sin(x^2)$ is $\sin$ applied after squaring.
- **Inverses:** $f^{-1}$ undoes $f$. $\ln$ undoes $\exp$; $\arcsin$ undoes $\sin$ on a restricted domain.

#### Worked Example: Decomposing a Function

Write $h(x) = \sqrt{1 + x^2}$ as a composition.

1. What happens to $x$ first? It's squared and 1 is added: let $g(x) = 1 + x^2$.
2. What happens to that result? A square root: let $f(u) = \sqrt{u}$.
3. So $h(x) = f(g(x))$. The domain is all real $x$, since $1 + x^2 \ge 1 > 0$ and the square root is always defined. The range is $[1, \infty)$.

Spotting the "inside" and "outside" functions like this is exactly the skill the chain rule (Section 9) needs. Also check the extremes: for big $\abs{x}$ the 1 hardly matters, so $h(x) \approx \abs{x}$, and a quick plot should confirm it.

> **Try It Yourself (5 mins):** (a) Write $k(x) = e^{\sin x}$ as $f(g(x))$; name $f$ and $g$. (b) What is the domain of $\ln(x - 2)$? (c) Plot both in Desmos and check your domain answer by eye.

### 4. Rates of Change: From Average to Instant

#### The Idea

The **average rate of change** of $f$ between $x = a$ and $x = a + h$ is rise over run:

$$
\frac{\Delta f}{\Delta x} = \frac{f(a+h) - f(a)}{h}
$$

On a graph, that's the slope of the **secant line** through two points of the curve. For position, it's average velocity. It's a fine number, but it can't tell you what's happening *at* one moment. To get that, shrink $h$ and watch where the slope goes.

![Three secant lines through the point (1, 1) on y equals x squared, with steps h of 1.5, 0.8 and 0.3, getting closer to the red tangent line of slope 2.](figures/fig01_secant_tangent.svg)

*Figure 1. As the second point slides toward the first ($h \to 0$), the secant slopes 3.5, 2.8, 2.3 close in on the tangent slope, 2.*

#### Worked Example: A Dropped Ball

A ball dropped from rest has fallen $s(t) = 4.9t^2$ meters after $t$ seconds. How fast is it moving at exactly $t = 1$ s?

1. Average velocity from $t = 1$ to $t = 1 + h$:
$$
\frac{4.9(1+h)^2 - 4.9}{h} = \frac{4.9(2h + h^2)}{h} = 9.8 + 4.9h
$$
2. Plug in shrinking steps: $h = 1$ gives $14.7$; $h = 0.1$ gives $10.29$; $h = 0.01$ gives $9.849$.
3. As $h$ shrinks toward 0, the average velocity heads to $9.8$. So the **instantaneous velocity** at $t = 1$ is $9.8\ \text{m/s}$.

The algebra in step 1 is the trick: we cancelled the $h$ in the denominator *before* letting $h$ go to zero. Plugging $h = 0$ straight into the original fraction gives $0/0$, which means nothing. Making "heads toward" precise is the job of the limit, next section.

```python
s = lambda t: 4.9 * t**2
for h in [1, 0.1, 0.01, 0.001, 1e-6]:
    print(f"h = {h:<8} average velocity = {(s(1 + h) - s(1)) / h:.6f}")
```

```text
h = 1        average velocity = 14.700000
h = 0.1      average velocity = 10.290000
h = 0.01     average velocity = 9.849000
h = 0.001    average velocity = 9.804900
h = 1e-06    average velocity = 9.800005
```

> [!NOTE]
> **Units are free error-checking.** A rate of change always has units of "output per input": meters per second, dollars per year, degrees per meter. If your rate comes out in the wrong units, the setup is wrong.

> **Try It Yourself (5 mins):** A cup of coffee's temperature is $T(t) = 20 + 70e^{-0.1t}$ °C after $t$ minutes. Compute the average rate of change from $t = 0$ to $t = 10$ by hand (use $e^{-1} \approx 0.368$). Then compute the average rate over $[0, h]$ in Python for $h = 1, 0.1, 0.001$ and guess the instantaneous rate at $t = 0$. What are the units?

### 5. Limits: What a Function Is Heading Toward

#### The Idea

The **limit** of $f(x)$ as $x$ approaches $a$ is the value $f(x)$ gets arbitrarily close to when $x$ gets close to $a$, *without caring what happens at $a$ itself*:

$$
\lim_{x \to a} f(x) = L
$$

Analogy: walking toward a door in the dark, the limit is where you're clearly headed; whether there's a floor tile at the door ($f(a)$ defined) is a separate question.

#### Worked Example 1: A Hole in the Graph

Find $\displaystyle\lim_{x \to 1} \frac{x^2 - 1}{x - 1}$.

1. Plugging in $x = 1$ gives $0/0$: undefined, so we need to work.
2. Factor the top: $x^2 - 1 = (x-1)(x+1)$.
3. For $x \ne 1$, cancel: $\dfrac{(x-1)(x+1)}{x-1} = x + 1$.
4. As $x \to 1$, $x + 1 \to 2$. So the limit is **2**, even though the function itself is undefined at $x = 1$.

#### Worked Example 2: The Famous One

$\displaystyle\lim_{x \to 0} \frac{\sin x}{x} = 1$ (with $x$ in radians). No algebra cancels here; the standard proof squeezes the fraction between $\cos x$ and $1$ using areas in the unit circle (the **squeeze theorem**). Numerically: $\sin(0.1)/0.1 = 0.99833$, $\sin(0.01)/0.01 = 0.9999833$. This limit is why radians are the natural unit in calculus: it's what makes the derivative of $\sin x$ come out as plain $\cos x$ in Section 10.

#### One-Sided and Infinite Limits

- **One-sided:** $\lim_{x \to 0^-}$ approaches from the left, $\lim_{x \to 0^+}$ from the right. The two-sided limit exists only if both one-sided limits exist and agree.
- **Infinite:** $\lim_{x \to 0^+} 1/x = +\infty$ means "grows without bound." It's a description, not a number; the limit technically does not exist.
- **At infinity:** $\lim_{x \to \infty} \dfrac{3x^2 + 1}{x^2 - 5} = 3$: divide top and bottom by $x^2$ and the small terms vanish.

#### Letting SymPy Check You

```python
import sympy as sp

x = sp.symbols("x")
print(sp.limit((x**2 - 1) / (x - 1), x, 1))
print(sp.limit(sp.sin(x) / x, x, 0))
print(sp.limit(1 / x, x, 0, dir="+"), sp.limit(1 / x, x, 0, dir="-"))
print(sp.limit((3*x**2 + 1) / (x**2 - 5), x, sp.oo))
print(sp.limit((1 + 1/x)**x, x, sp.oo))
```

```text
2
1
oo -oo
3
E
```

That last one, $(1 + 1/n)^n \to e \approx 2.71828$, is where the number $e$ comes from: compounding interest more and more often.

#### A Strategy for Evaluating Limits

```mermaid
flowchart TD
    S["Plug in x = a"] --> Q{"Got a real number?"}
    Q -- "yes, and f is continuous there" --> Done["That's the limit"]
    Q -- "nonzero / 0" --> Inf["Check each side: likely +inf, -inf, or no limit"]
    Q -- "0/0 or inf/inf" --> Alg["Factor, cancel, rationalize, or divide by top power"]
    Alg --> Still{"Still stuck?"}
    Still -- "yes" --> LH["L'Hopital's rule (Section 15) or a known limit"]
    Still -- "no" --> Done
```

> **Try It Yourself (8 mins):** By hand, find (a) $\displaystyle\lim_{x \to 2} \frac{x^2 - 4}{x - 2}$, (b) $\displaystyle\lim_{x \to \infty} \frac{5x - 2}{2x + 7}$, (c) $\displaystyle\lim_{x \to 0} \frac{\sqrt{x+9} - 3}{x}$ (multiply top and bottom by $\sqrt{x+9}+3$). Check all three with `sp.limit`.

### 6. Continuity, and Limits Made Precise

#### Continuity: No Lifting the Pencil

A function is **continuous** at $a$ if three things hold: $f(a)$ is defined, $\lim_{x\to a} f(x)$ exists, and they're equal. Informally: you can draw the graph through that point without lifting your pencil. Polynomials, $e^x$, $\sin$ and $\cos$ are continuous everywhere; rational functions, logs and $\tan$ are continuous wherever they're defined.

There are three classic ways to fail:

![Three panels: a line with an open circle at x equals 1 (a hole), a step function jumping from 0 to 1 at x equals 0, and the curve 1 over x blowing up at x equals 0.](figures/fig02_continuity.svg)

*Figure 2. A removable hole, a jump, and a blow-up (vertical asymptote).*

#### Why Continuity Pays Off: The Intermediate Value Theorem

**Intermediate Value Theorem (IVT):** if $f$ is continuous on $[a, b]$ and $N$ is any value between $f(a)$ and $f(b)$, then $f(c) = N$ for some $c$ in $[a, b]$. A continuous path from below a line to above it must cross the line.

*Worked example:* does $x^3 - x - 1 = 0$ have a solution between 1 and 2? $f(1) = -1 < 0$ and $f(2) = 5 > 0$, and $f$ is a polynomial, so it's continuous; by the IVT, yes. Halving the interval repeatedly and keeping the half where the sign changes is the **bisection method**, a root finder that cannot fail on a continuous function:

```python
f = lambda x: x**3 - x - 1
a, b = 1.0, 2.0
for _ in range(40):
    m = (a + b) / 2
    a, b = (a, m) if f(a) * f(m) <= 0 else (m, b)
print(round((a + b) / 2, 10))
```

```text
1.3247179572
```

#### The Precise Definition (Lightly)

"Gets arbitrarily close" is vague. Cauchy and Weierstrass turned it into a challenge game:

$$
\lim_{x\to a} f(x) = L \quad\text{means}\quad
\begin{aligned}
&\text{for every } \varepsilon > 0 \text{ there is a } \delta > 0 \text{ so that}\\
&0 < \abs{x - a} < \delta \implies \abs{f(x) - L} < \varepsilon
\end{aligned}
$$

Read it as a game between a skeptic and you. The skeptic names a tolerance $\varepsilon$ ("get $f(x)$ within 0.001 of $L$"). You must reply with a $\delta$ ("fine: keep $x$ within $\delta$ of $a$, not equal to it"). If you can always win, whatever $\varepsilon$ the skeptic picks, the limit is $L$.

*Worked example:* prove $\lim_{x\to 3}(2x + 1) = 7$.

1. We need $\abs{(2x+1) - 7} < \varepsilon$, i.e. $\abs{2x - 6} < \varepsilon$, i.e. $2\abs{x - 3} < \varepsilon$.
2. That holds whenever $\abs{x - 3} < \varepsilon/2$.
3. So choose $\delta = \varepsilon / 2$. For any $\varepsilon$ the skeptic names, this $\delta$ wins. Done.

That's the flavor. For a straight line, $\delta$ is just $\varepsilon$ divided by the slope; for curvy functions, the bookkeeping gets fiddlier, and that's what a real analysis course is for (Appendix C). As an engineer you mostly need the *idea*: a limit is a promise that you can get as close as anyone demands.

> [!NOTE]
> **The engineer's reading of $\varepsilon$-$\delta$** is a tolerance spec. "Hold the output within $\pm\varepsilon$" is the requirement; "hold the input within $\pm\delta$" is the manufacturing tolerance that guarantees it. Same logic as machining a part.

> **Try It Yourself (8 mins):** (a) For $\lim_{x\to 2}(5x - 4) = 6$, what $\delta$ works for a given $\varepsilon$? (b) Use the IVT to show $\cos x = x$ has a solution in $[0, 1]$ (look at $f(x) = \cos x - x$). (c) Adapt the bisection code to find it to 8 decimal places.

## Part 2: The Derivative and What It's Good For

### 7. The Derivative: Slope and Rate in One Idea

#### The Idea

Section 4 found the ball's speed at $t = 1$ by shrinking an average rate. Do that at *every* point and you get a new function, the **derivative**:

$$
f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}
$$

It has two readings, and fluent people switch between them without noticing:

- **Geometric:** $f'(a)$ is the slope of the tangent line to the graph at $x = a$. Zoom in far enough on a smooth curve and it looks straight; the derivative is the slope of that straight bit.
- **Physical:** $f'(a)$ is the instantaneous rate of change of the output per unit of input. If $s(t)$ is position, $s'(t)$ is velocity; if $C(q)$ is the cost of making $q$ widgets, $C'(q)$ is the cost of one more widget.

#### Notation Zoo

Same thing, different hats: $f'(x)$ (Lagrange), $\dv{f}{x}$ or $\dv{y}{x}$ (Leibniz), $\dot{x}$ for a time derivative (Newton, still common in physics), and $D_x f$. The second derivative is $f''(x)$ or $\dv[2]{f}{x}$. Leibniz's version *looks* like a fraction ("tiny change in $y$ over tiny change in $x$"), which makes the chain rule and substitution nearly automatic.

#### Worked Example 1: $f(x) = x^2$ from the Definition

$$
\begin{aligned}
f'(x) &= \lim_{h\to 0}\frac{(x+h)^2 - x^2}{h}
       = \lim_{h\to 0}\frac{2xh + h^2}{h}\\
      &= \lim_{h\to 0}(2x + h) = 2x
\end{aligned}
$$

At $x = 1$ the slope is 2, matching Figure 1.

#### Worked Example 2: $f(x) = 1/x$

$$
\begin{aligned}
\frac{1}{h}\left(\frac{1}{x+h} - \frac{1}{x}\right)
  &= \frac{1}{h}\cdot\frac{x - (x+h)}{x(x+h)}
   = \frac{-1}{x(x+h)}
   \;\xrightarrow{h\to 0}\; -\frac{1}{x^2}
\end{aligned}
$$

Sanity check: $1/x$ is decreasing for $x > 0$, and $-1/x^2$ is negative. Good.

#### The Tangent Line

Once you have the slope, the tangent line at $x = a$ is point-slope form:

$$
y = f(a) + f'(a)(x - a)
$$

For $f(x) = x^2$ at $a = 1$: $y = 1 + 2(x - 1) = 2x - 1$.

#### When There Is No Derivative

A function is **differentiable** at $a$ if that limit exists. Differentiable implies continuous, but not the other way around. $f(x) = \abs{x}$ is continuous at 0 but has a corner there: the slope is $-1$ from the left and $+1$ from the right, so no single tangent exists. Corners, jumps and vertical tangents (like $\sqrt[3]{x}$ at 0) are where derivatives fail.

```python
import sympy as sp

x, h = sp.symbols("x h")
f = lambda u: 1 / u
print(sp.limit((f(x + h) - f(x)) / h, h, 0))     # the definition, done by SymPy
print(sp.diff(1 / x, x))                          # the shortcut
```

```text
-1/x**2
-1/x**2
```

> **Try It Yourself (6 mins):** Use the definition to find the derivative of $f(x) = 3x^2 - 5x$, then write the tangent line at $x = 2$. Check with `sp.diff`, and graph the curve and your tangent in Desmos to see that they kiss at $x = 2$.

### 8. The Basic Rules: Power, Sum, Product, Quotient

#### Why Rules?

Nobody computes derivatives from the limit definition day to day. A handful of rules, each proved once from the definition, cover every function you can build from the families in Section 3. Learn these until they're reflexes.

| Rule | Formula | In words |
| :--- | :--- | :--- |
| Constant | $\dv{x}c = 0$ | Flat line, zero slope |
| Power | $\dv{x}x^n = n x^{n-1}$ | Bring the power down, drop it by one (any real $n$) |
| Constant multiple | $(c f)' = c f'$ | Constants ride along |
| Sum | $(f + g)' = f' + g'$ | Differentiate term by term |
| Product | $(fg)' = f'g + fg'$ | "First prime second plus first second prime" |
| Quotient | $\left(\dfrac{f}{g}\right)' = \dfrac{f'g - fg'}{g^2}$ | "Low d-high minus high d-low, over low squared" |

The power rule works for negative and fractional powers too, so rewrite roots and reciprocals as powers first: $\sqrt{x} = x^{1/2}$ has derivative $\tfrac{1}{2}x^{-1/2}$, and $1/x^3 = x^{-3}$ has derivative $-3x^{-4}$.

#### Why the Product Rule Looks Like That

Picture a rectangle with sides $f$ and $g$; its area is $fg$. Nudge $x$ a little: one side grows by $\Delta f$, the other by $\Delta g$. The new area gains a strip $\Delta f \cdot g$ along one edge, a strip $f \cdot \Delta g$ along the other, and a tiny corner $\Delta f\,\Delta g$. Divide by $\Delta x$ and shrink: the strips become $f'g + fg'$ and the corner, being a product of two small things, vanishes. That picture *is* the proof.

#### Worked Example: Product Rule, Checked Two Ways

Differentiate $p(x) = (x^2 + 1)(x^3 - 2x)$.

1. Product rule with $f = x^2 + 1$, $g = x^3 - 2x$, $f' = 2x$, $g' = 3x^2 - 2$:
$$
\begin{aligned}
p'(x) &= 2x(x^3 - 2x) + (x^2 + 1)(3x^2 - 2)\\
      &= 2x^4 - 4x^2 + 3x^4 + x^2 - 2 = 5x^4 - 3x^2 - 2
\end{aligned}
$$
2. Check by expanding first: $p(x) = x^5 - x^3 - 2x$, so $p'(x) = 5x^4 - 3x^2 - 2$. Same answer.

#### Worked Example: Quotient Rule

$$
\dv{x}\,\frac{x}{x^2 + 1}
 = \frac{1\cdot(x^2+1) - x\cdot 2x}{(x^2+1)^2}
 = \frac{1 - x^2}{(x^2+1)^2}
$$

The derivative is zero at $x = \pm 1$, which is where $x/(x^2+1)$ peaks at $\pm\tfrac12$. You'll use that idea constantly in Section 11.

```python
import sympy as sp

x = sp.symbols("x")
print(sp.expand(sp.diff((x**2 + 1) * (x**3 - 2*x), x)))
print(sp.factor(sp.diff(x / (x**2 + 1), x)))
```

```text
5*x**4 - 3*x**2 - 2
-(x - 1)*(x + 1)/(x**2 + 1)**2
```

SymPy writes $1 - x^2$ as $-(x-1)(x+1)$. Same thing; learning to recognize equivalent forms is half the battle when you check your work with a CAS.

> [!CAUTION]
> **The derivative of a product is not the product of the derivatives.** $(x \cdot x)' = 2x$, but $(x)'(x)' = 1$. The same goes for quotients. This is the single most common slip in first-year calculus.

> **Try It Yourself (8 mins):** Differentiate by hand: (a) $4x^5 - 3\sqrt{x} + 7$, (b) $(2x + 1)(x^2 - x)$, (c) $\dfrac{x^2}{x - 3}$. Check each with `sp.diff`, and if SymPy's form looks different, use `sp.simplify(yours - sympys)` to see whether the difference is 0.

### 9. The Chain Rule (and Implicit Differentiation)

#### The Idea

Most real functions are compositions: $\sin(\omega t)$, $e^{-kt}$, $\sqrt{1 + x^2}$. The **chain rule** says rates multiply through a chain:

$$
\dv{x}\, f(g(x)) = f'(g(x)) \cdot g'(x)
\qquad\text{or}\qquad
\dv{y}{x} = \dv{y}{u}\cdot\dv{u}{x}
$$

Analogy: gears. If gear $u$ turns 3 times for each turn of $x$, and gear $y$ turns 2 times for each turn of $u$, then $y$ turns $2 \times 3 = 6$ times per turn of $x$. Leibniz notation makes it look like fractions cancelling, which is a fine way to remember it (not a proof).

#### Worked Examples

1. $\dv{x}\sqrt{1 + x^2}$. Outside: $\sqrt{u}$, derivative $\tfrac{1}{2\sqrt{u}}$. Inside: $u = 1 + x^2$, derivative $2x$. Multiply: $\dfrac{2x}{2\sqrt{1+x^2}} = \dfrac{x}{\sqrt{1 + x^2}}$.
2. $\dv{x}\sin(x^2) = \cos(x^2)\cdot 2x$.
3. $\dv{x}(3x + 1)^{10} = 10(3x+1)^9 \cdot 3 = 30(3x+1)^9$. (Expanding the tenth power first would take all afternoon.)
4. Chains can be longer: $\dv{x}\, e^{\sin(2x)} = e^{\sin(2x)}\cdot\cos(2x)\cdot 2$. Peel the layers from the outside in, multiplying as you go.

#### Implicit Differentiation

Some curves aren't written as $y = f(x)$. The circle $x^2 + y^2 = 25$ is the classic. You don't need to solve for $y$: treat $y$ as some unknown function of $x$, differentiate both sides, and use the chain rule on every $y$ term (the derivative of $y^2$ is $2y\,y'$).

$$
\begin{aligned}
2x + 2y\,y' &= 0\\
y' &= -\frac{x}{y}
\end{aligned}
$$

At the point $(3, 4)$ the slope is $-3/4$, and the tangent line is $y = 4 - \tfrac34(x - 3)$. Sanity check with geometry: the radius to $(3,4)$ has slope $4/3$, and a tangent to a circle is perpendicular to the radius, so its slope should be $-3/4$. It is.

```python
import sympy as sp

x, y = sp.symbols("x y")
print(sp.idiff(x**2 + y**2 - 25, y, x))          # implicit dy/dx
print(sp.diff(sp.exp(sp.sin(2*x)), x))
```

```text
-x/y
2*exp(sin(2*x))*cos(2*x)
```

> [!TIP]
> **Forgetting the inner derivative** is the classic chain-rule bug. A quick unit check catches it: $\sin(\omega t)$ must have a derivative with units of "per second", and only $\omega\cos(\omega t)$ does.

> **Try It Yourself (8 mins):** (a) Differentiate $\cos(5x^2 + 1)$ and $e^{-x^2/2}$. (b) For the curve $x^2 + xy + y^2 = 7$, find $\dv{y}{x}$ implicitly (the $xy$ term needs the product rule) and evaluate it at $(1, 2)$. Check with `sp.idiff`.

### 10. Derivatives of Exponentials, Logs and Trig Functions

#### Why These Matter

Exponentials describe growth and decay, logs undo them, and trig functions describe anything that oscillates. Together with polynomials they make up almost every formula you'll see in physics and engineering. Their derivatives are short and worth memorizing:

| Function | Derivative | Note |
| :--- | :--- | :--- |
| $e^x$ | $e^x$ | Its own derivative: that's what makes $e$ special |
| $a^x$ | $a^x \ln a$ | Since $a^x = e^{x\ln a}$, chain rule |
| $\ln x$ | $1/x$ | For $x > 0$; $\ln\abs{x}$ has the same derivative for $x\neq 0$ |
| $\log_a x$ | $\dfrac{1}{x\ln a}$ | Change of base |
| $\sin x$ | $\cos x$ | $x$ in **radians** |
| $\cos x$ | $-\sin x$ | Note the minus |
| $\tan x$ | $\sec^2 x$ | Quotient rule on $\sin/\cos$ |
| $\arctan x$ | $\dfrac{1}{1+x^2}$ | Shows up in integrals later |

#### Where They Come From (the Short Version)

- **$e^x$.** Using the definition, $\dv{x}e^x = e^x \cdot \lim_{h\to0}\frac{e^h - 1}{h}$. The number $e \approx 2.71828$ is exactly the base for which that limit is 1. For base 2 the limit is $\ln 2 \approx 0.693$; for base 10 it's $\ln 10 \approx 2.303$.
- **$\ln x$.** If $y = \ln x$ then $e^y = x$. Differentiate implicitly: $e^y y' = 1$, so $y' = 1/e^y = 1/x$.
- **$\sin x$.** The definition needs $\lim_{h\to0}\frac{\sin h}{h} = 1$ (Section 5), true only in radians; degrees add a factor of $\pi/180$ everywhere.

#### Worked Example 1: Cooling Coffee

$T(t) = 20 + 70e^{-0.1t}$. By the chain rule, $T'(t) = 70 \cdot e^{-0.1t}\cdot(-0.1) = -7e^{-0.1t}$ °C per minute. At $t = 0$ the coffee cools at 7 °C/min; at $t = 10$, at $7e^{-1} \approx 2.6$ °C/min. Notice $T'(t) = -0.1\,(T - 20)$: the cooling rate is proportional to how much hotter the coffee is than the room. That's Newton's law of cooling, and it's your first **differential equation**.

#### Worked Example 2: Logarithmic Differentiation

What's the derivative of $y = x^x$ (for $x > 0$)? Neither the power rule (exponent isn't constant) nor the exponential rule (base isn't constant) applies. Take logs first:

$$
\begin{aligned}
\ln y &= x \ln x\\
\frac{y'}{y} &= \ln x + x\cdot\frac{1}{x} = \ln x + 1\\
y' &= x^x(\ln x + 1)
\end{aligned}
$$

```python
import sympy as sp

x, t = sp.symbols("x t", positive=True)
print(sp.diff(20 + 70*sp.exp(-t/10), t))
print(sp.simplify(sp.diff(x**x, x)))
print(sp.diff(sp.tan(x), x))
```

```text
-7*exp(-t/10)
x**x*(log(x) + 1)
tan(x)**2 + 1
```

SymPy writes $\ln$ as `log` and gives $\tan^2 x + 1$, which equals $\sec^2 x$ by the Pythagorean identity.

> **Try It Yourself (8 mins):** Differentiate (a) $x^2 e^{-x}$, (b) $\ln(x^2 + 1)$, (c) $\sin x\cos x$, (d) $2^{3x}$. For (a), find where the derivative is zero. For (c), compare your answer with $\cos 2x$.

### 11. Reading a Graph with Derivatives: Curve Sketching

#### The Idea

The first derivative tells you which way the function is going; the second tells you how it's bending.

- $f' > 0$: increasing. $f' < 0$: decreasing. $f' = 0$ (or undefined): a **critical point**, a candidate for a peak or valley.
- $f'' > 0$: **concave up** (bending like a cup; slopes increasing). $f'' < 0$: concave down (like a cap).
- Where concavity changes is an **inflection point**.

In motion terms: velocity is $s'$, acceleration is $s''$. Positive velocity with negative acceleration means moving forward while slowing down, like a car braking for a light.

#### Worked Example: Sketch $f(x) = x^3 - 3x$

1. **Derivative:** $f'(x) = 3x^2 - 3 = 3(x-1)(x+1)$. Zero at $x = \pm 1$.
2. **Sign of $f'$:** positive for $x < -1$, negative on $(-1, 1)$, positive for $x > 1$. So: up, down, up.
3. **Classify:** up-then-down at $x = -1$ is a **local maximum**, $f(-1) = 2$. Down-then-up at $x = 1$ is a **local minimum**, $f(1) = -2$. (This is the **first derivative test**.)
4. **Second derivative:** $f''(x) = 6x$. At $x = -1$, $f'' = -6 < 0$ (concave down, consistent with a max); at $x = 1$, $f'' = 6 > 0$ (a min). That's the **second derivative test**: quicker, but it says nothing when $f'' = 0$.
5. **Inflection:** $f''$ changes sign at $x = 0$, so $(0, 0)$ is an inflection point.
6. **Ends:** the $x^3$ term dominates, so $f \to -\infty$ on the left and $+\infty$ on the right.

![Three stacked plots sharing an x-axis: f of x equals x cubed minus 3x with its local max at x equals minus 1 and local min at x equals 1, its derivative 3x squared minus 3 crossing zero at plus and minus 1, and the second derivative 6x crossing zero at 0.](figures/fig03_f_fp_fpp.svg)

*Figure 3. Peaks and valleys of $f$ line up with zeros of $f'$; the inflection point lines up with the zero of $f''$.*

#### Let the Computer Find the Critical Points

```python
import sympy as sp

x = sp.symbols("x")
f = x**3 - 3*x
crit = sp.solve(sp.diff(f, x), x)
for c in crit:
    print(c, "f =", f.subs(x, c), "f'' =", sp.diff(f, x, 2).subs(x, c))
print("inflection:", sp.solve(sp.diff(f, x, 2), x))
```

```text
-1 f = 2 f'' = -6
1 f = -2 f'' = 6
inflection: [0]
```

> [!WARNING]
> **$f'(a) = 0$ doesn't guarantee a peak or valley.** $f(x) = x^3$ has $f'(0) = 0$ but just flattens out and keeps climbing. Always check the sign change (or the second derivative) before calling it a max or min.

> **Try It Yourself (10 mins):** Sketch $g(x) = x^4 - 4x^3$ by hand: find critical points, classify them, find inflection points, and describe the ends. Then plot it with matplotlib and confirm. (Hint: one critical point is *not* an extremum.)

### 12. Linear Approximation and Newton's Method

#### The Idea

Zoom in on a smooth curve and it looks like its tangent line. So near $x = a$ you can swap a hard function for an easy line:

$$
f(x) \approx f(a) + f'(a)(x - a)
$$

This **linear approximation** (or **linearization**) is how engineers think about small changes: "if the input moves by $\Delta x$, the output moves by about $f'(a)\,\Delta x$." It's behind error propagation, small-angle physics, and the way control systems treat a nonlinear plant near its operating point.

#### Worked Example: $\sqrt{4.1}$ Without a Calculator

Take $f(x) = \sqrt{x}$, $a = 4$ (a nearby perfect square). Then $f(4) = 2$, $f'(x) = \frac{1}{2\sqrt{x}}$, $f'(4) = \frac14$.

$$
\sqrt{4.1} \approx 2 + \tfrac14(0.1) = 2.025
$$

The true value is $2.024846\ldots$, so the error is about $0.00015$. How big should it be? The curve bends away from the tangent at a rate set by $f''$, and the error is about $\tfrac12 f''(a)(\Delta x)^2 = \tfrac12\cdot(-\tfrac{1}{32})(0.01) \approx -0.000156$. That's the first hint of Taylor series (Section 25).

The famous physics version: near $\theta = 0$, $\sin\theta \approx \theta$ (because $\sin 0 = 0$ and $\cos 0 = 1$). That's the small-angle approximation that turns the pendulum equation into something solvable.

#### Newton's Method: Use the Line to Find a Root

To solve $f(x) = 0$, guess $x_0$, follow the tangent line down to where *it* hits zero, and use that as the next guess:

$$
x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}
$$

![Left: the square root curve and its tangent line at x equals 4. Right: Newton's method on x squared minus 2 starting at 3, with three tangent steps landing at 1.8333, 1.4621 and 1.4150.](figures/fig04_linear_newton.svg)

*Figure 4. Left: the tangent line hugs $\sqrt{x}$ near 4. Right: three Newton steps toward $\sqrt{2}$.*

#### Worked Example: $\sqrt 2$

Solve $x^2 - 2 = 0$, so $f'(x) = 2x$ and the update is $x_{n+1} = x_n - \frac{x_n^2 - 2}{2x_n}$. From $x_0 = 3$: $x_1 = 3 - \frac{7}{6} = 1.8333$, $x_2 \approx 1.4621$, $x_3 \approx 1.4150$, and then it really takes off (the last error, about $10^{-16}$, is just the limit of double-precision arithmetic):

```python
x = 3.0
for n in range(1, 7):
    x = x - (x**2 - 2) / (2 * x)
    print(n, f"{x:.15f}", f"error {abs(x - 2**0.5):.1e}")
```

```text
1 1.833333333333333 error 4.2e-01
2 1.462121212121212 error 4.8e-02
3 1.414998429894803 error 7.8e-04
4 1.414213780047198 error 2.2e-07
5 1.414213562373112 error 1.7e-14
6 1.414213562373095 error 2.2e-16
```

Look at the error: once close, the number of correct digits roughly **doubles each step** (quadratic convergence). That's why Newton's method, or a close cousin, is inside so many solvers.

> [!CAUTION]
> **Newton's method can fail.** A guess where $f'(x_n) \approx 0$ shoots you off to infinity; some functions make it bounce forever; a bad start can converge to a different root. Production code usually combines it with something safe like bisection (Section 6). SciPy's `scipy.optimize.brentq` and `root_scalar` do that for you.

> **Try It Yourself (8 mins):** (a) Use a linear approximation to estimate $\sqrt[3]{8.3}$ and $e^{0.05}$, then compare with a calculator. (b) Use Newton's method by hand for two steps to solve $\cos x = x$ starting at $x_0 = 1$, then finish in Python. Compare with your bisection answer from Section 6. How many steps did each method need?

### 13. Optimization: Finding the Best

#### Why It Matters

"Cheapest," "strongest," "fastest," "least material," "lowest error": engineering is full of optimization. When the thing you care about is a smooth function of one variable, the best value hides where the derivative is zero or at the edge of the allowed range.

#### The Recipe

1. **Sketch** and name the variables.
2. **Write the objective** to minimize or maximize.
3. **Use the constraint** to reduce it to one variable.
4. **Find the domain** of sensible values.
5. **Find critical points** ($f' = 0$) and check the **endpoints**. On a closed interval, a continuous function's max and min are among these (the **Extreme Value Theorem** guarantees they exist).
6. **Sanity-check** the answer against the real world.

#### Worked Example: The Cheapest Soda Can

Design a closed cylinder holding $V = 330\ \text{cm}^3$ using the least metal (surface area).

1. Radius $r$, height $h$.
2. Objective: area $A = 2\pi r^2 + 2\pi r h$ (two lids plus the side).
3. Constraint: $\pi r^2 h = 330$, so $h = \dfrac{330}{\pi r^2}$. Substitute:
$$
A(r) = 2\pi r^2 + \frac{660}{r}
$$
4. Domain: $r > 0$. As $r \to 0$ the can is a tall straw and $A \to \infty$; as $r \to \infty$ it's a pancake and $A \to \infty$. So a minimum exists in between.
5. Derivative:
$$
A'(r) = 4\pi r - \frac{660}{r^2} = 0
\;\Longrightarrow\; r^3 = \frac{165}{\pi}
\;\Longrightarrow\; r \approx 3.74\ \text{cm}
$$
Then $h = 330/(\pi r^2) \approx 7.49$ cm, and the area is about $264\ \text{cm}^2$. And $A''(r) = 4\pi + 1320/r^3 > 0$, so it's a minimum.
6. **Sanity check:** the optimum has $h = 2r$ exactly (try proving it: substitute $r^3 = 165/\pi$ into $h$). Real cans are taller and thinner, because lids use thicker metal and cans must fit hands and machines. The math is right; the *model* left things out.

```python
import numpy as np
from scipy.optimize import minimize_scalar

A = lambda r: 2*np.pi*r**2 + 660/r
res = minimize_scalar(A, bounds=(0.5, 10), method="bounded")
r = res.x
print(f"r = {r:.3f} cm, h = {330/(np.pi*r**2):.3f} cm, A = {res.fun:.1f} cm^2")
```

```text
r = 3.745 cm, h = 7.490 cm, A = 264.4 cm^2
```

> [!TIP]
> **Endpoints matter.** If the domain is a closed interval (a fence can't be longer than the wire you own), the best answer may sit at an end where $f' \ne 0$. Always evaluate the endpoints too.

> **Try It Yourself (10 mins):** From a 30 cm × 30 cm sheet of cardboard you cut equal squares of side $x$ from each corner and fold up the sides to make an open box. Find the $x$ that maximizes the volume. State the domain, check the endpoints, and confirm with `minimize_scalar` (minimize the negative volume).

### 14. Related Rates

#### The Idea

When two quantities are linked by an equation and both change in time, their rates are linked too. Differentiate the equation with respect to time $t$ (chain rule on everything), then plug in the numbers at the instant you care about.

#### The Recipe

1. Sketch; label everything that changes with a letter (not a number).
2. Write the equation that links them.
3. Differentiate both sides with respect to $t$.
4. **Only now** substitute the known values at the moment in question, and solve for the unknown rate.

The classic mistake is plugging in numbers before differentiating, which turns a changing quantity into a constant whose derivative is zero.

#### Worked Example: The Sliding Ladder

A 5 m ladder leans against a wall. Its foot slides away from the wall at 0.5 m/s. How fast is the top sliding down when the foot is 3 m from the wall?

1. Let $x$ = distance of the foot from the wall, $y$ = height of the top. Know: $\dot{x} = 0.5$ m/s. Want: $\dot{y}$ when $x = 3$.
2. Pythagoras: $x^2 + y^2 = 25$.
3. Differentiate in $t$: $2x\dot{x} + 2y\dot{y} = 0$, so $\dot{y} = -\dfrac{x\dot{x}}{y}$.
4. When $x = 3$, $y = 4$:
$$
\dot{y} = -\frac{3 \times 0.5}{4} = -0.375\ \text{m/s}
$$

The minus sign means the top moves down. Units check: m · (m/s) / m = m/s.

Limiting cases: near the wall ($x \to 0$) the top barely moves; as $y \to 0$, $\dot y$ blows up, the model's way of saying the top leaves the wall. Good models tell you where they break.

```python
import sympy as sp

t = sp.symbols("t")
x, y = sp.Function("x")(t), sp.Function("y")(t)
eq = sp.diff(x**2 + y**2 - 25, t)
ydot = sp.solve(eq, sp.diff(y, t))[0]
print(ydot)
print(ydot.subs({sp.diff(x, t): 0.5}).subs({x: 3, y: 4}))
```

```text
-x(t)*Derivative(x(t), t)/y(t)
-0.375000000000000
```

> **Try It Yourself (10 mins):** A spherical balloon is inflated at $100\ \text{cm}^3/\text{s}$. How fast is its radius growing when $r = 10$ cm? ($V = \tfrac43\pi r^3$.) Then: an elevator rises at 2.5 m/s past a window; you stand 20 m from the shaft at the same height as the window. How fast is the distance between you and the elevator changing when it's 15 m above the window?

### 15. L'Hôpital's Rule: Taming 0/0

#### The Idea

Some limits come out as $\frac{0}{0}$ or $\frac{\infty}{\infty}$, which is a race between top and bottom. **L'Hôpital's rule** says: if $\lim f(x)/g(x)$ is one of those forms, and the derivatives behave (they exist near $a$ and $g' \ne 0$ there), then

$$
\lim_{x\to a}\frac{f(x)}{g(x)} = \lim_{x\to a}\frac{f'(x)}{g'(x)}
$$

provided the right-hand limit exists. Intuition: near $a$, both $f$ and $g$ look like their tangent lines, $f'(a)(x-a)$ and $g'(a)(x-a)$, and the $(x-a)$ cancels.

#### Worked Examples

1. $\displaystyle\lim_{x\to0}\frac{\sin x}{x}$: it's $\frac00$, so it equals $\lim_{x\to0}\frac{\cos x}{1} = 1$. (A fine check, though circular as a proof.)
2. $\displaystyle\lim_{x\to0}\frac{e^x - 1 - x}{x^2}$: $\frac00$. Once: $\frac{e^x - 1}{2x}$, still $\frac00$. Twice: $\frac{e^x}{2} \to \frac12$.
3. $\displaystyle\lim_{x\to0^+} x\ln x$: it's $0\cdot(-\infty)$. Rewrite as a fraction, $\frac{\ln x}{1/x}$, which is $\frac{-\infty}{\infty}$. Differentiate: $\frac{1/x}{-1/x^2} = -x \to 0$.
4. **Growth ranking.** $\displaystyle\lim_{x\to\infty}\frac{x^{3}}{e^x}$: apply the rule three times to get $\frac{6}{e^x} \to 0$. Exponentials beat any power, and any positive power beats a logarithm. Memorize the ladder (for $p > 0$): $\ln x \ll x^p \ll e^x \ll x!$. It's the same ladder computer scientists use for algorithm running times.

```python
import sympy as sp

x = sp.symbols("x")
print(sp.limit((sp.exp(x) - 1 - x) / x**2, x, 0))
print(sp.limit(x * sp.log(x), x, 0, dir="+"))
print(sp.limit(x**3 / sp.exp(x), x, sp.oo))
```

```text
1/2
0
0
```

> [!WARNING]
> **Only use it on $\frac00$ or $\frac{\infty}{\infty}$.** $\lim_{x\to0}\frac{x+1}{x+2} = \frac12$ by plugging in; blindly differentiating gives $\frac11 = 1$, which is wrong. Check the form first, every time.

> **Try It Yourself (8 mins):** Evaluate (a) $\displaystyle\lim_{x\to0}\frac{1-\cos x}{x^2}$, (b) $\displaystyle\lim_{x\to\infty}\frac{\ln x}{\sqrt{x}}$, (c) $\displaystyle\lim_{x\to\infty}x^{1/x}$ (take logs first). Check each with `sp.limit`.

## Part 3: The Integral

### 16. The Integral as Accumulated Area: Riemann Sums

#### The Idea

The integral asks the reverse of the derivative: "given the rate at every moment, how much has piled up?" At constant speed, distance is speed × time, a rectangle's area on a speed-time graph. When speed changes, chop time into thin slices, treat speed as constant on each, add the rectangles, and make the slices thinner. In the limit you get the exact area under the curve. That limit is the **definite integral**:

$$
\int_a^b f(x)\,dx = \lim_{n\to\infty}\sum_{i=1}^{n} f(x_i^*)\,\Delta x,
\qquad \Delta x = \frac{b-a}{n}
$$

The $\int$ is a stretched S for "sum," $f(x)\,dx$ is "height times a tiny width," and $a$, $b$ are the limits of integration. The sum before taking the limit is a **Riemann sum**. Where you sample each slice ($x_i^*$ at its left edge, right edge or midpoint) changes the sum but not the limit.

![Three panels showing y equals x squared on 0 to 2 covered by six rectangles: left-endpoint rectangles total 2.037, midpoint rectangles total 2.648, right-endpoint rectangles total 3.370.](figures/fig05_riemann.svg)

*Figure 5. Left, midpoint and right Riemann sums for $\int_0^2 x^2\,dx$ with six slices. The exact answer is $8/3 \approx 2.667$.*

#### Worked Example: $\int_0^2 x^2\,dx$ by Brute Force

With $n$ right-endpoint slices, $\Delta x = 2/n$ and $x_i = 2i/n$:

$$
\begin{aligned}
\sum_{i=1}^{n}\left(\frac{2i}{n}\right)^2\frac{2}{n}
 &= \frac{8}{n^3}\sum_{i=1}^{n} i^2
  = \frac{8}{n^3}\cdot\frac{n(n+1)(2n+1)}{6}\\
 &\xrightarrow{n\to\infty} \frac{8\cdot 2}{6} = \frac{8}{3}
\end{aligned}
$$

That works, but needing a formula for $\sum i^2$ every time would be miserable. The next section shows the shortcut that made calculus famous.

#### Signed Area and Units

Area *below* the axis counts as negative: $\int_0^{2\pi}\sin x\,dx = 0$ because the hump and the dip cancel. And the integral's units are (units of $f$) × (units of $x$): integrate velocity in m/s over time in s and you get meters. Integrate acceleration and you get velocity. That's precisely what Part 5 does with the elevator.

```python
import numpy as np

f = lambda x: x**2
for n in [6, 60, 600, 6000]:
    dx = 2 / n
    left = np.arange(n) * dx
    print(n, f"left {np.sum(f(left))*dx:.5f}  mid {np.sum(f(left + dx/2))*dx:.5f}"
             f"  right {np.sum(f(left + dx))*dx:.5f}")
```

```text
6 left 2.03704  mid 2.64815  right 3.37037
60 left 2.60037  mid 2.66648  right 2.73370
600 left 2.66000  mid 2.66666  right 2.67334
6000 left 2.66600  mid 2.66667  right 2.66733
```

The midpoint sum is far more accurate for the same work. Remember that for Section 27.

> **Try It Yourself (8 mins):** A car's speed (m/s) is logged every 2 s: 0, 4, 9, 13, 15, 16. Estimate the distance covered in those 10 s with left and right sums by hand. Which is an underestimate, and why? Then compute both in NumPy.

### 17. The Fundamental Theorem of Calculus

#### The Big Reveal

This theorem turns integration from brute-force summing into algebra.

**Part 1.** If $f$ is continuous and you define the accumulation function $A(x) = \int_a^x f(t)\,dt$, then

$$
A'(x) = f(x)
$$

The rate at which area accumulates is the height of the curve at the right edge. Picture pushing the right edge a tiny $dx$: you add a sliver of area about $f(x)\,dx$, so $dA/dx = f(x)$.

**Part 2.** If $F$ is any **antiderivative** of $f$ (meaning $F' = f$), then

$$
\int_a^b f(x)\,dx = F(b) - F(a)
$$

To find an area, find a function whose derivative is your integrand, and subtract its values at the ends. Integration and differentiation are inverse operations, which is the "two ideas undo each other" promise from the welcome.

#### Antiderivatives to Know

Every derivative rule read backward is an integral rule. The **indefinite integral** $\int f(x)\,dx$ means "all antiderivatives," written with a **constant of integration** $+C$ because constants differentiate to zero.

| $\int f(x)\,dx$ | Result |
| :--- | :--- |
| $\int x^n\,dx$ ($n \ne -1$) | $\dfrac{x^{n+1}}{n+1} + C$ |
| $\int \frac{1}{x}\,dx$ | $\ln\abs{x} + C$ |
| $\int e^{x}\,dx$ | $e^{x} + C$ |
| $\int \sin x\,dx$ | $-\cos x + C$ |
| $\int \cos x\,dx$ | $\sin x + C$ |
| $\int \frac{1}{1+x^2}\,dx$ | $\arctan x + C$ |

#### Worked Examples

1. $\displaystyle\int_0^2 x^2\,dx = \left[\frac{x^3}{3}\right]_0^2 = \frac{8}{3} - 0 = \frac83.$ One line, versus the whole Riemann-sum derivation.
2. $\displaystyle\int_0^\pi \sin x\,dx = \big[-\cos x\big]_0^\pi = (-(-1)) - (-1) = 2.$
3. **Falling ball, backward.** The velocity of a dropped ball is $v(t) = 9.8t$ m/s. Distance in the first 2 s:
$$
\int_0^2 9.8t\,dt = \big[4.9t^2\big]_0^2 = 19.6\ \text{m}
$$
That's $s(2)$ from Section 4: integrating the velocity recovers the position. The $+C$ is the starting position, which is why to reconstruct a path from sensor data you must know where you started (and how fast you were going). Hold that thought for Section 32.

```python
import sympy as sp

x, t = sp.symbols("x t")
print(sp.integrate(x**2, x))                  # indefinite (SymPy omits the + C)
print(sp.integrate(sp.sin(x), (x, 0, sp.pi)))
X = sp.symbols("X")
A = sp.integrate(sp.cos(t), (t, 0, X))        # accumulation function
print(A, "->", sp.diff(A, X))                 # FTC part 1: A' = integrand
```

```text
x**3/3
2
sin(X) -> cos(X)
```

> [!IMPORTANT]
> **Don't drop the $+C$** on indefinite integrals (definite ones don't need it). In physics, $C$ is real information: an initial position, velocity or temperature.

> **Try It Yourself (8 mins):** Compute by hand: (a) $\int_1^4 \sqrt{x}\,dx$, (b) $\int_0^1 (3x^2 - 2x + 1)\,dx$, (c) $\int_1^e \frac{1}{x}\,dx$. Then find $\dv{x}\int_0^{x} e^{-t^2}\,dt$ without integrating anything.

### 18. Substitution: The Chain Rule Backward

#### The Idea

The chain rule says $\dv{x}F(g(x)) = F'(g(x))\,g'(x)$. So when an integrand looks like *(something of an inner function) × (the inner function's derivative)*, you can integrate it by renaming the inside. That's **$u$-substitution**:

$$
\int f(g(x))\,g'(x)\,dx = \int f(u)\,du, \qquad u = g(x),\; du = g'(x)\,dx
$$

The tell: you can spot an "inside" function whose derivative also appears (up to a constant) as a factor.

#### Worked Example 1

$\int 2x\cos(x^2)\,dx$. Let $u = x^2$, so $du = 2x\,dx$. Then
$$
\int\cos u\,du = \sin u + C = \sin(x^2) + C
$$
Check by differentiating: $\cos(x^2)\cdot 2x$. Correct.

#### Worked Example 2: Fix-Up Constants and New Limits

$\displaystyle\int_0^1 \frac{x}{1+x^2}\,dx$. Let $u = 1 + x^2$, $du = 2x\,dx$, so $x\,dx = \tfrac12 du$. Change the limits too: $x = 0 \to u = 1$, $x = 1 \to u = 2$.

$$
\int_1^2 \frac{1}{2u}\,du = \tfrac12\big[\ln u\big]_1^2 = \tfrac12\ln 2 \approx 0.3466
$$

Changing the limits means you never have to switch back to $x$.

#### Worked Example 3: A Physics Shape

Charging a capacitor: the current is $I(t) = I_0 e^{-t/\tau}$. The total charge delivered is
$$
Q = \int_0^\infty I_0 e^{-t/\tau}\,dt = I_0\tau\big[-e^{-t/\tau}\big]_0^\infty = I_0\tau
$$
using $u = -t/\tau$ (and an improper integral, Section 23). The time constant $\tau$ times the starting current: a result electronics people use without thinking about it.

```python
import sympy as sp

x = sp.symbols("x")
t, tau, I0 = sp.symbols("t tau I0", positive=True)
print(sp.integrate(2*x*sp.cos(x**2), x))
print(sp.integrate(x / (1 + x**2), (x, 0, 1)), "=", sp.N(sp.log(2) / 2, 4))
print(sp.integrate(I0 * sp.exp(-t / tau), (t, 0, sp.oo)))
```

```text
sin(x**2)
log(2)/2 = 0.3466
I0*tau
```

> **Try It Yourself (8 mins):** Integrate (a) $\int (3x+1)^5\,dx$, (b) $\int \sin x\cos^3 x\,dx$, (c) $\int_0^{2} x e^{-x^2}\,dx$. Differentiate your indefinite answers to check them, then confirm (c) numerically with `scipy.integrate.quad`.

### 19. Integration by Parts: The Product Rule Backward

#### The Idea

Integrate both sides of the product rule $(uv)' = u'v + uv'$ and rearrange:

$$
\int u\,dv = uv - \int v\,du
$$

You trade one integral for another that is, hopefully, easier. The art is choosing $u$: pick something that gets *simpler* when differentiated, and let $dv$ be something you can integrate. A popular mnemonic for choosing $u$, in order of preference, is **LIATE**: Logarithms, Inverse trig, Algebraic (powers of $x$), Trig, Exponentials. It's a heuristic, not a law.

#### Worked Example 1: $\int x e^x\,dx$

$u = x$ (gets simpler), $dv = e^x\,dx$. So $du = dx$, $v = e^x$:
$$
\int x e^x\,dx = x e^x - \int e^x\,dx = (x - 1)e^x + C
$$

#### Worked Example 2: $\int \ln x\,dx$

There's no obvious product, so make one: $u = \ln x$, $dv = 1\,dx$. Then $du = \frac1x dx$, $v = x$:
$$
\int\ln x\,dx = x\ln x - \int x\cdot\frac{1}{x}\,dx = x\ln x - x + C
$$

#### Worked Example 3: A Definite One

$$
\begin{aligned}
\int_0^\pi x\sin x\,dx
 &= \big[-x\cos x\big]_0^\pi + \int_0^\pi\cos x\,dx\\
 &= (-\pi\cdot(-1) - 0) + \big[\sin x\big]_0^\pi = \pi
\end{aligned}
$$

using $u = x$, $dv = \sin x\,dx$, $v = -\cos x$.

```python
import sympy as sp

x = sp.symbols("x")
print(sp.integrate(x * sp.exp(x), x))
print(sp.integrate(sp.log(x), x))
print(sp.integrate(x * sp.sin(x), (x, 0, sp.pi)))
print(sp.integrate(sp.exp(x) * sp.cos(x), x))
```

```text
(x - 1)*exp(x)
x*log(x) - x
pi
exp(x)*sin(x)/2 + exp(x)*cos(x)/2
```

For the last one, parts twice brings the original integral back, so you solve for it like an unknown.

> **Try It Yourself (10 mins):** Integrate by parts: (a) $\int x\cos x\,dx$, (b) $\int x^2 e^x\,dx$ (parts twice), (c) $\int e^x\sin x\,dx$ (parts twice, then solve for the integral). Check each with SymPy.

### 20. Partial Fractions, Tables, and Letting the Computer Do It

#### Partial Fractions

A rational function (a polynomial over a polynomial) can be split into simple pieces you already know how to integrate. If the denominator factors into distinct linear terms:

$$
\frac{3x+5}{(x+1)(x+3)} = \frac{A}{x+1} + \frac{B}{x+3}
$$

Multiply through: $3x + 5 = A(x+3) + B(x+1)$. Set $x = -1$: $2 = 2A$, so $A = 1$. Set $x = -3$: $-4 = -2B$, so $B = 2$. Therefore

$$
\int\frac{3x+5}{(x+1)(x+3)}\,dx = \ln\abs{x+1} + 2\ln\abs{x+3} + C
$$

Repeated factors and irreducible quadratics need a few more terms (a quadratic piece leads to an $\arctan$), and if the top's degree is not lower than the bottom's, do polynomial long division first. This technique matters later: it's how Laplace transforms get inverted in control systems (the Differential Equations guide covers that).

#### Choosing a Technique

```mermaid
flowchart TD
    S["Integral to do"] --> B{"Basic table form?"}
    B -- yes --> D["Write the antiderivative"]
    B -- no --> U{"Inner function with its derivative as a factor?"}
    U -- yes --> Sub["u-substitution (Section 18)"]
    U -- no --> P{"Product of different kinds, like x times e^x?"}
    P -- yes --> Parts["By parts (Section 19)"]
    P -- no --> R{"Polynomial over polynomial?"}
    R -- yes --> PF["Partial fractions"]
    R -- no --> CAS["Table, SymPy, or numerical (Section 27)"]
```

#### Tables and CAS

Professionals look integrals up: in printed tables, or with a **computer algebra system** (CAS) like SymPy, Mathematica, Maxima or Wolfram Alpha. Your job is the setup and recognizing a sensible answer.

```python
import sympy as sp

x = sp.symbols("x")
print(sp.apart((3*x + 5) / ((x + 1) * (x + 3))))       # partial fractions
print(sp.integrate((3*x + 5) / ((x + 1) * (x + 3)), x))
print(sp.integrate(1 / (x**2 + 4), x))
print(sp.integrate(sp.exp(-x**2), x))                    # no elementary answer
```

```text
2/(x + 3) + 1/(x + 1)
log(x + 1) + 2*log(x + 3)
atan(x/2)/2
sqrt(pi)*erf(x)/2
```

That last line is important. $\int e^{-x^2}\,dx$, the integral behind the bell curve, has **no formula in elementary functions**; it's been proven impossible. So mathematicians gave the answer a name, the **error function** $\operatorname{erf}$, and computers evaluate it numerically. Lots of real integrals are like this, which is why numerical integration (Section 27) is a core skill rather than a fallback.

> [!NOTE]
> **SymPy leaves out $\abs{\cdot}$ in logs** (it works over complex numbers, where $\log$ of a negative is defined). When you write the answer for real $x$, put the absolute values back: $\ln\abs{x+1}$.

> **Try It Yourself (10 mins):** (a) Decompose and integrate $\displaystyle\int\frac{1}{x^2 - 1}\,dx$ by hand. (b) Use `sp.apart` to check, then integrate $\displaystyle\int\frac{x^2+1}{x(x-1)^2}\,dx$ with SymPy and read off how a repeated factor shows up. (c) Look up $\int\sec x\,dx$ in a table or Wolfram Alpha and verify it by differentiating.

### 21. Area and Volume

#### The Pattern

Every application of integration follows one pattern: **slice, approximate one slice, add, take the limit**. Write the quantity for a thin slice of thickness $dx$, then integrate. If you can do that step, you can derive formulas instead of memorizing them.

#### Area Between Curves

The slice is a thin vertical strip of height (top − bottom) and width $dx$:

$$
\text{Area} = \int_a^b \big(f_{\text{top}}(x) - f_{\text{bottom}}(x)\big)\,dx
$$

*Worked example:* the area between $y = x$ and $y = x^2$. They meet where $x = x^2$, at $x = 0$ and $x = 1$, and on $[0,1]$ the line is on top (check $x = 0.5$: $0.5 > 0.25$).
$$
\int_0^1 (x - x^2)\,dx = \left[\frac{x^2}{2} - \frac{x^3}{3}\right]_0^1 = \frac12 - \frac13 = \frac16
$$

#### Volume by Slicing (Disks)

Spin a curve $y = f(x)$ around the $x$-axis. Each slice is a thin disk of radius $f(x)$ and thickness $dx$, volume $\pi f(x)^2\,dx$:

$$
V = \pi\int_a^b f(x)^2\,dx
$$

*Worked example: the volume of a sphere.* A sphere of radius $r$ is the circle $y = \sqrt{r^2 - x^2}$ spun around the $x$-axis, for $x$ from $-r$ to $r$:
$$
\begin{aligned}
V &= \pi\int_{-r}^{r}(r^2 - x^2)\,dx
   = \pi\left[r^2x - \frac{x^3}{3}\right]_{-r}^{r}\\
  &= \pi\left(\frac{2r^3}{3} + \frac{2r^3}{3}\right) = \frac43\pi r^3
\end{aligned}
$$

The school formula, derived in three lines. (The **shell method**, slicing into cylindrical shells of volume $2\pi x\,f(x)\,dx$, suits spins around the $y$-axis.)

```python
import sympy as sp
from scipy.integrate import quad
import numpy as np

x, r = sp.symbols("x r", positive=True)
print(sp.integrate(x - x**2, (x, 0, 1)))
print(sp.integrate(sp.pi * (r**2 - x**2), (x, -r, r)))
# Numeric check for a bowl: spin y = sqrt(x) for x in [0, 4]
print(quad(lambda u: np.pi * np.sqrt(u)**2, 0, 4)[0], "vs 8*pi =", 8*np.pi)
```

```text
1/6
4*pi*r**3/3
25.132741228718345 vs 8*pi = 25.132741228718345
```

> **Try It Yourself (10 mins):** (a) Find the area enclosed between $y = 4 - x^2$ and $y = 0$. (b) Derive the volume of a cone of height $h$ and base radius $R$ by spinning the line $y = Rx/h$ for $0 \le x \le h$. You should get $\tfrac13\pi R^2 h$. Check with SymPy.

### 22. Work, Average Value and Probability Densities

#### Work

Work is force × distance when the force is constant. When it varies with position, slice the path: $W = \int_a^b F(x)\,dx$.

*Worked example: a spring.* Hooke's law, $F = kx$. Stretching a spring with $k = 200$ N/m from rest to $0.1$ m:
$$
W = \int_0^{0.1} 200x\,dx = 100x^2\Big|_0^{0.1} = 1\ \text{J}
$$

*Worked example: winding up an elevator cable.* A 40 m cable with mass 2 kg/m hangs down a shaft (weight $2 \times 9.8 = 19.6$ N per meter). Winding it onto a drum at the top: the slice at depth $y$ weighs $19.6\,dy$ newtons and must be lifted $y$ meters.
$$
W = \int_0^{40} 19.6\,y\,dy = 9.8\,y^2\Big|_0^{40} = 15\,680\ \text{J}
$$
Sanity check: the whole cable weighs $784$ N, and its center of mass is 20 m down; $784 \times 20 = 15\,680$ J. Same answer, two ways.

#### Average Value

The average of a function over $[a, b]$ is the height of the rectangle with the same area:

$$
\bar{f} = \frac{1}{b-a}\int_a^b f(x)\,dx
$$

The average of $\sin x$ over one hump $[0, \pi]$ is $\frac{2}{\pi} \approx 0.637$. Average velocity over a trip is net displacement over total time, which is exactly this formula with $f = v$ (for total distance, integrate speed $\abs{v}$ instead).

#### Probability Densities

A continuous random quantity (a measurement error, a waiting time) is described by a **probability density function** (PDF) $p(x)$: never negative, total area 1, and the probability of landing in a range is the area over that range:

$$
P(a \le X \le b) = \int_a^b p(x)\,dx, \qquad \int_{-\infty}^{\infty}p(x)\,dx = 1
$$

The **mean** is $\mu = \int x\,p(x)\,dx$, an average weighted by probability. The star of the show is the **normal** (Gaussian) density $p(x) = \frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ (mean 0, standard deviation 1), the shape that sensor noise tends to follow.

![A bell curve with the region between minus 1 and plus 1 shaded, labeled area equals 0.6827.](figures/fig06_density.svg)

*Figure 6. About 68.27% of a normal distribution lies within one standard deviation of the mean.*

```python
import numpy as np
from scipy.integrate import quad

p = lambda x: np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
print("total area:", quad(p, -np.inf, np.inf)[0])
print("P(-1<X<1):", quad(p, -1, 1)[0])
lam = 0.5                                     # waiting times, rate 0.5 per minute
expo = lambda x: lam * np.exp(-lam * x)
print("mean wait:", quad(lambda x: x * expo(x), 0, np.inf)[0], "minutes")
```

```text
total area: 0.9999999999999997
P(-1<X<1): 0.682689492137086
mean wait: 1.9999999999999993 minutes
```

> **Try It Yourself (10 mins):** (a) How much work does it take to stretch the 200 N/m spring from 0.1 m to 0.2 m? (Not the same as from 0 to 0.1.) (b) Find the average value of $x^2$ on $[0, 3]$. (c) For the exponential density $\lambda e^{-\lambda x}$ with $\lambda = 0.5$, find the probability of waiting more than 4 minutes, by hand, then with `quad`.

### 23. Improper Integrals: Infinity, Handled Carefully

#### The Idea

An integral is **improper** when a limit of integration is infinite or the integrand blows up inside the range. You handle it the only way calculus handles infinity: replace it with a finite number and take a limit.

$$
\int_1^\infty f(x)\,dx = \lim_{b\to\infty}\int_1^b f(x)\,dx
$$

If the limit is a finite number the integral **converges**; otherwise it **diverges**.

#### Worked Examples

1. $\displaystyle\int_1^\infty \frac{1}{x^2}\,dx = \lim_{b\to\infty}\left[-\frac1x\right]_1^b = \lim_{b\to\infty}\left(1 - \frac1b\right) = 1.$ An infinitely long region with finite area.
2. $\displaystyle\int_1^\infty \frac{1}{x}\,dx = \lim_{b\to\infty}\ln b = \infty.$ Diverges, even though $1/x \to 0$. Going to zero isn't enough; it has to go fast enough.
3. **The $p$-test:** $\int_1^\infty x^{-p}\,dx$ converges exactly when $p > 1$. And $\int_0^1 x^{-p}\,dx$ converges exactly when $p < 1$: $\int_0^1 \frac{1}{\sqrt x}\,dx = \big[2\sqrt{x}\big]_0^1 = 2$ even though the integrand blows up at 0.
4. **Escape velocity.** The work to lift a mass $m$ from Earth's surface (radius $R$) to infinitely far away against gravity $F = GMm/r^2$:
$$
W = \int_R^\infty \frac{GMm}{r^2}\,dr = \frac{GMm}{R}
$$
Finite! Set $\tfrac12 m v^2 = GMm/R$ and you get $v = \sqrt{2GM/R} \approx 11.2$ km/s, Earth's escape velocity.

```python
import sympy as sp
import numpy as np
from scipy.integrate import quad

x = sp.symbols("x", positive=True)
print(sp.integrate(1 / x**2, (x, 1, sp.oo)), sp.integrate(1 / x, (x, 1, sp.oo)))
print(sp.integrate(sp.exp(-x**2), (x, -sp.oo, sp.oo)))      # the Gaussian integral
G, M, R = 6.674e-11, 5.972e24, 6.371e6                        # SI units, approximate
print(f"escape velocity ~ {np.sqrt(2 * G * M / R) / 1000:.1f} km/s")
```

```text
1 oo
sqrt(pi)
escape velocity ~ 11.2 km/s
```

> [!CAUTION]
> **Numerical integrators can lie on divergent integrals.** `quad(lambda x: 1/x, 1, np.inf)` returns a finite-looking number along with a warning. Decide convergence by reasoning (the $p$-test, comparison with a known integral) before trusting any number.

> **Try It Yourself (8 mins):** Decide whether each converges and find the value if it does: (a) $\int_0^\infty e^{-3x}\,dx$, (b) $\int_1^\infty x^{-1/2}\,dx$, (c) $\int_0^1 \ln x\,dx$ (use Section 19 and a limit). Check with SymPy.

## Part 4: Series, Numerics and More Dimensions

### 24. Sequences and Series: Adding Forever

#### The Idea

A **sequence** is an ordered list $a_1, a_2, a_3, \ldots$; it **converges** if its terms settle toward a limit. A **series** is what you get when you add up a sequence's terms:

$$
\sum_{n=1}^{\infty} a_n = \lim_{N\to\infty}\left(a_1 + a_2 + \cdots + a_N\right)
$$

The running totals are the **partial sums**. If they settle on a number, the series converges to it. This is the machinery behind how calculators compute $\sin$.

#### The Geometric Series: The One You Must Know

Walk halfway to a wall, then half the remaining distance, and so on: $\tfrac12 + \tfrac14 + \tfrac18 + \cdots$. Each partial sum is $1 - \tfrac{1}{2^N}$, which approaches 1. In general, for $\abs{r} < 1$:

$$
\sum_{n=0}^{\infty} a r^n = a + ar + ar^2 + \cdots = \frac{a}{1 - r}
$$

*Proof sketch:* call the partial sum $S_N$. Then $S_N - rS_N = a - ar^{N+1}$, so $S_N = \frac{a(1 - r^{N+1})}{1-r}$, and $r^{N+1} \to 0$ when $\abs{r} < 1$. If $\abs{r} \ge 1$ the series diverges.

*Worked example:* $0.999\ldots = \frac{9}{10} + \frac{9}{100} + \cdots$ is geometric with $a = 0.9$, $r = 0.1$, so it equals $\frac{0.9}{0.9} = 1$. Exactly 1.

#### Terms Going to Zero Isn't Enough

The **harmonic series** $1 + \tfrac12 + \tfrac13 + \tfrac14 + \cdots$ diverges, although its terms shrink to zero. Group the terms ($\tfrac13 + \tfrac14 > \tfrac12$, $\tfrac15 + \cdots + \tfrac18 > \tfrac12$, …) and you get infinitely many halves. It grows like $\ln N$: slowly, but without bound. Meanwhile $\sum 1/n^2$ converges, to $\pi^2/6$ (Euler solved that in the 1730s). This mirrors the $p$-test for integrals in Section 23, and that's no coincidence: the **integral test** says $\sum f(n)$ and $\int_1^\infty f(x)\,dx$ converge or diverge together for positive, decreasing $f$.

#### Quick Convergence Tests

| Test | Use it when | Verdict |
| :--- | :--- | :--- |
| Divergence test | Any series | If $a_n \not\to 0$, diverges. (If $a_n \to 0$: no info) |
| Geometric | $\sum ar^n$ | Converges iff $\abs{r} < 1$ |
| $p$-series | $\sum 1/n^p$ | Converges iff $p > 1$ |
| Ratio test | Factorials, powers | $L = \lim \abs{a_{n+1}/a_n}$: $L<1$ converges, $L>1$ diverges |
| Alternating series | Signs alternate, terms shrink to 0 | Converges; error ≤ first omitted term |

```python
import sympy as sp

n = sp.symbols("n", integer=True, positive=True)
print(sp.summation(sp.Rational(1, 2)**n, (n, 1, sp.oo)))
print(sp.summation(1 / n**2, (n, 1, sp.oo)))
print(sp.summation((-1)**(n + 1) / n, (n, 1, sp.oo)))
print(sum(1 / k for k in range(1, 10**6 + 1)), "after a million harmonic terms")
```

```text
1
pi**2/6
log(2)
14.392726722865724 after a million harmonic terms
```

> **Try It Yourself (8 mins):** (a) A ball dropped from 2 m rebounds to 60% of its previous height each bounce. Find the total vertical distance it travels. (b) Use the ratio test on $\sum \frac{2^n}{n!}$. (c) Write $0.\overline{36}$ as a fraction using a geometric series.

### 25. Taylor Series (and Why Computers Love Them)

#### The Idea

Section 12 matched a function with a line near a point: same value, same slope. Why stop there? Match the curvature too, then the rate of change of curvature, and so on. The polynomial that matches $f$ and its first $n$ derivatives at $x = a$ is the **Taylor polynomial**:

$$
T_n(x) = \sum_{k=0}^{n}\frac{f^{(k)}(a)}{k!}(x-a)^k
$$

Let $n \to \infty$ and you get the **Taylor series**; centered at $a = 0$ it's called a **Maclaurin series** (Brook Taylor published the general idea in 1715; Colin Maclaurin popularized the $a = 0$ case). The $k!$ is there so that differentiating $k$ times gives back exactly $f^{(k)}(a)$.

#### The Series Worth Memorizing

$$
\begin{aligned}
e^x &= 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots\\
\sin x &= x - \frac{x^3}{3!} + \frac{x^5}{5!} - \cdots\\
\cos x &= 1 - \frac{x^2}{2!} + \frac{x^4}{4!} - \cdots\\
\frac{1}{1-x} &= 1 + x + x^2 + \cdots \quad (\abs{x} < 1)\\
\ln(1+x) &= x - \frac{x^2}{2} + \frac{x^3}{3} - \cdots \quad (-1 < x \le 1)
\end{aligned}
$$

The first three converge for every $x$. The last two only work within a **radius of convergence** of 1: the series knows that $\frac{1}{1-x}$ blows up at $x = 1$.

![The sine curve with its Taylor polynomials of degree 1, 3, 5 and 7, each hugging the curve over a wider range around zero before peeling away.](figures/fig07_taylor_sin.svg)

*Figure 7. Each extra term of the sine series extends the range where the polynomial is accurate.*

#### Worked Example: Estimate $e^{0.5}$ and Bound the Error

Using four terms: $1 + 0.5 + \frac{0.25}{2} + \frac{0.125}{6} = 1.6458\overline{3}$. The true value is $1.648721\ldots$, so the error is about $0.0029$.

How could you know the error without the answer? **Taylor's theorem** gives the remainder: for some $c$ between $a$ and $x$,
$$
R_n(x) = \frac{f^{(n+1)}(c)}{(n+1)!}(x-a)^{n+1}
$$
Here $n = 3$, $f^{(4)}(c) = e^c \le e^{0.5} < 2$, so the error is at most $\frac{2}{24}(0.5)^4 \approx 0.0052$. The actual 0.0029 is inside that bound. Error bounds like this are how numerical libraries guarantee accuracy.

#### Why Computers Love Them

A CPU adds and multiplies blindingly fast but has no "sine" circuit, and a polynomial needs only adds and multiplies. So math libraries shrink $x$ into a small range near 0 using periodicity (**range reduction**), then evaluate a short polynomial accurate to the last bit there. Production libraries usually tune the coefficients a little away from the exact Taylor values (**minimax** polynomials spread the error evenly), but the idea starts with Taylor. Physics does the same thing in reverse: "expand to first order" means keep the first Taylor term, which is how $\sin\theta \approx \theta$ and $E \approx mc^2 + \tfrac12 mv^2$ fall out of harder formulas.

One famous bonus: plug $i\theta$ into the series for $e^x$, group real and imaginary terms, and you get **Euler's formula** $e^{i\theta} = \cos\theta + i\sin\theta$, the backbone of signal processing.

```python
import sympy as sp
import math

x = sp.symbols("x")
print(sp.series(sp.sin(x), x, 0, 8))
print(sp.series(sp.log(1 + x), x, 0, 5))

def my_sin(v, terms=12):
    v = math.remainder(v, 2 * math.pi)        # range reduction into [-pi, pi]
    return sum((-1)**k * v**(2*k + 1) / math.factorial(2*k + 1) for k in range(terms))

for v in [0.5, 3.0, 100.0]:
    print(v, my_sin(v), math.sin(v))
```

```text
x - x**3/6 + x**5/120 - x**7/5040 + O(x**8)
x - x**2/2 + x**3/3 - x**4/4 + O(x**5)
0.5 0.479425538604203 0.479425538604203
3.0 0.1411200080598132 0.1411200080598672
100.0 -0.5063656411097555 -0.5063656411097588
```

Twelve terms (up to $x^{23}$), plus range reduction, and our home-made sine agrees with the library to about 12 significant digits, even at $x = 100$. Try `terms=8`: at $x = 3$ it's only good to 6 digits, because a Taylor series is most accurate near its center. Real libraries reduce the range further (to about $\abs{x} \le \pi/4$) so a much shorter polynomial suffices.

> **Try It Yourself (10 mins):** (a) Write the degree-4 Maclaurin polynomial of $\cos x$ and use it to estimate $\cos 0.2$; bound the error. (b) Find the first three nonzero terms of the series for $e^{-x^2}$ by substituting into the $e^x$ series, then integrate term by term to estimate $\int_0^{0.5} e^{-x^2}\,dx$. Compare with `quad`.

### 26. Numerical Differentiation and Its Errors

#### Why It Matters

Data doesn't come with formulas. A sensor gives you numbers at sample times, and you want rates: velocity from position, jerk from acceleration. **Finite differences** approximate the derivative using nearby samples.

$$
\begin{aligned}
\text{forward:}&\quad f'(x) \approx \frac{f(x+h) - f(x)}{h}\\
\text{central:}&\quad f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}\\
\text{second:}&\quad f''(x) \approx \frac{f(x+h) - 2f(x) + f(x-h)}{h^2}
\end{aligned}
$$

#### Two Kinds of Error, Pulling in Opposite Directions

**Truncation error** comes from the approximation itself. Taylor expand: $f(x+h) = f(x) + hf'(x) + \tfrac{h^2}{2}f''(x) + \cdots$, so the forward difference is off by about $\tfrac{h}{2}f''$: error proportional to $h$, written $O(h)$. In the central difference the $h^2$ terms cancel by symmetry, leaving error $O(h^2)$. Halve $h$ and the central error drops by 4.

**Round-off error** comes from the computer. Doubles carry about 16 significant digits (machine epsilon $\varepsilon \approx 2.2\times10^{-16}$). Subtracting two nearly equal numbers wipes out most of those digits, and dividing by a tiny $h$ magnifies what's left, giving an error of roughly $\varepsilon/h$.

Make $h$ smaller and truncation shrinks while round-off grows. The total error has a V shape with a sweet spot: around $h \approx \sqrt{\varepsilon} \approx 10^{-8}$ for the forward difference, and around $h \approx \varepsilon^{1/3} \approx 10^{-5}$ for central.

![Two log-log plots. Left: the error of forward and central difference estimates of the derivative of sine at 1 versus step size, both V-shaped, with the central difference reaching about ten to the minus 11 near h equals ten to the minus 5. Right: error of trapezoid and Simpson rules versus number of intervals, with Simpson falling much faster.](figures/fig08_numerical_errors.svg)

*Figure 8. Left: smaller steps help until round-off takes over. Right: the trapezoid error falls like $1/n^2$, Simpson's like $1/n^4$ (Section 27).*

```python
import numpy as np

x0, exact = 1.0, np.cos(1.0)
for h in [1e-1, 1e-3, 1e-5, 1e-8, 1e-11]:
    fwd = (np.sin(x0 + h) - np.sin(x0)) / h
    cen = (np.sin(x0 + h) - np.sin(x0 - h)) / (2 * h)
    print(f"h={h:.0e}  forward err {abs(fwd-exact):.1e}  central err {abs(cen-exact):.1e}")
```

```text
h=1e-01  forward err 4.3e-02  central err 9.0e-04
h=1e-03  forward err 4.2e-04  central err 9.0e-08
h=1e-05  forward err 4.2e-06  central err 1.1e-11
h=1e-08  forward err 1.4e-08  central err 3.0e-09
h=1e-11  forward err 1.2e-06  central err 1.2e-06
```

#### Real Data Is Worse: Noise

With measured data, $h$ is the sample spacing and the "round-off" is sensor noise, which is millions of times bigger than $\varepsilon$. Differentiating amplifies noise by about $1/h$, so a numerical derivative of raw sensor data is usually garbage. The fix is to smooth first or fit a curve and differentiate that. You'll see this vividly in Section 34. NumPy's `np.gradient(y, t)` uses central differences in the interior and handles uneven spacing.

> [!TIP]
> **Need exact derivatives of code, not data?** **Automatic differentiation** (autodiff, as in PyTorch and JAX) applies the chain rule to every operation, with no truncation error.

> **Try It Yourself (8 mins):** Estimate $f'(2)$ for $f(x) = e^x$ with forward and central differences at $h = 0.1$ and $h = 0.05$. By what factor did each error shrink when you halved $h$? Does that match $O(h)$ and $O(h^2)$?

### 27. Numerical Integration: Trapezoid and Simpson

#### Why It Matters

Integrals with no formula ($e^{-x^2}$), integrands that are data rather than formulas (sensor logs), and integrals inside simulations all have to be done numerically. The workhorses are simple.

#### The Rules

Split $[a, b]$ into $n$ intervals of width $h$, with sample values $y_0, \ldots, y_n$.

- **Trapezoid rule:** join the samples with straight lines and add the trapezoids.
$$
T = h\left(\tfrac12 y_0 + y_1 + \cdots + y_{n-1} + \tfrac12 y_n\right)
$$
- **Simpson's rule** ($n$ even): fit a parabola through each pair of intervals.
$$
S = \frac{h}{3}\left(y_0 + 4y_1 + 2y_2 + 4y_3 + \cdots + 4y_{n-1} + y_n\right)
$$

#### How Big Are the Errors?

$$
E_T = -\frac{(b-a)h^2}{12}f''(\xi), \qquad
E_S = -\frac{(b-a)h^4}{180}f^{(4)}(\xi)
$$

for some $\xi$ in $[a,b]$. Trapezoid error is $O(h^2)$: double $n$ and it drops by 4. Simpson is $O(h^4)$: double $n$ and it drops by 16. The trapezoid error depends on $f''$, which means the rule is *exact* for straight lines, and it overestimates when the curve is concave up. Simpson's is exact for polynomials up to degree 3.

#### Worked Example: $\int_0^\pi \sin x\,dx = 2$ with $n = 4$

$h = \pi/4$, samples $0,\ \tfrac{\sqrt2}{2},\ 1,\ \tfrac{\sqrt2}{2},\ 0$.

- Trapezoid: $\frac{\pi}{4}\left(0 + 0.7071 + 1 + 0.7071 + 0\right) = \frac{\pi}{4}(2.4142) \approx 1.8961$. Error $\approx 0.104$.
- Simpson: $\frac{\pi}{12}\left(0 + 4(0.7071) + 2(1) + 4(0.7071) + 0\right) = \frac{\pi}{12}(7.6569) \approx 2.0046$. Error $\approx 0.0046$.

Same five samples, twenty times more accurate.

```python
import numpy as np
from scipy.integrate import trapezoid, simpson, quad

for n in [4, 8, 16, 32]:
    x = np.linspace(0, np.pi, n + 1)
    y = np.sin(x)
    print(f"n={n:<3} trapezoid err {abs(trapezoid(y, x=x)-2):.2e}   simpson err {abs(simpson(y, x=x)-2):.2e}")
print("quad:", quad(np.sin, 0, np.pi))        # (value, estimated error)
```

```text
n=4   trapezoid err 1.04e-01   simpson err 4.56e-03
n=8   trapezoid err 2.58e-02   simpson err 2.69e-04
n=16  trapezoid err 6.43e-03   simpson err 1.66e-05
n=32  trapezoid err 1.61e-03   simpson err 1.03e-06
quad: (2.0, 2.220446049250313e-14)
```

The ratios are right on schedule: trapezoid errors drop by 4 per doubling, Simpson's by 16.

#### Which to Use

| Situation | Tool |
| :--- | :--- |
| You have a formula | `scipy.integrate.quad` (adaptive; also returns an error estimate) |
| You have samples, want the total | `trapezoid` (robust) or `simpson` (smooth data) |
| You have samples, want the running total | `scipy.integrate.cumulative_trapezoid` |
| Noisy samples | Trapezoid; fancier rules don't beat the noise |

That third row is exactly what turns acceleration samples into velocity in Part 5.

> **Try It Yourself (10 mins):** Estimate $\int_0^1 e^{-x^2}\,dx$ with the trapezoid rule and $n = 4$ by hand (a calculator for the exponentials is fine). Then compute it with `simpson` for $n = 4$ and with `quad`, and compare with $\frac{\sqrt\pi}{2}\operatorname{erf}(1) \approx 0.746824$.

### 28. Partial Derivatives and the Gradient

#### The Idea

Real quantities depend on several inputs (room temperature on $x$, $y$, $z$ and time; a network's error on millions of weights). A **partial derivative** asks how the output changes when you nudge *one* input and hold the others fixed:

$$
\pdv{f}{x} = \lim_{h\to0}\frac{f(x+h, y) - f(x, y)}{h}
$$

Mechanically: treat every other variable as a constant and differentiate as usual. For $f(x, y) = x^2y + \sin y$:

$$
\pdv{f}{x} = 2xy, \qquad \pdv{f}{y} = x^2 + \cos y
$$

#### The Gradient: Which Way Is Uphill?

Stack the partials into a vector and you get the **gradient**:

$$
\nabla f = \left(\pdv{f}{x},\ \pdv{f}{y}\right)
$$

Think of $f(x, y)$ as the height of a hilly landscape. At any spot, $\nabla f$ points in the direction of steepest ascent, and its length is how steep that is. It's always perpendicular to the **level curves** (contour lines on a hiking map). Walking along a contour, height doesn't change; walking along the gradient, it changes fastest. The rate of change in any unit direction $\vb{u}$ is the **directional derivative** $\nabla f\cdot\vb{u}$.

#### Worked Example: A Hill

The height of a hill is $h(x, y) = 100 - x^2 - 2y^2$ meters ($x$, $y$ in hundreds of meters). You stand at $(3, 1)$.

1. $\pdv{h}{x} = -2x = -6$, $\pdv{h}{y} = -4y = -4$. So $\nabla h(3,1) = (-6, -4)$.
2. Steepest climb: head in direction $(-6, -4)$, toward the summit at the origin. The slope that way is $\abs{\nabla h} = \sqrt{36 + 16} \approx 7.2$ m per 100 m.
3. Walking due east, $\vb{u} = (1, 0)$: slope $\nabla h\cdot\vb{u} = -6$, downhill.
4. Along a contour, perpendicular to $(-6,-4)$, e.g. $(4, -6)/\sqrt{52}$: slope $(-24 + 24)/\sqrt{52} = 0$. Flat, as promised.

#### Linear Approximation in Several Variables

The one-variable tangent line becomes a **tangent plane**:
$$
f(x, y) \approx f(a, b) + f_x(a,b)(x - a) + f_y(a,b)(y - b)
$$
Engineers use this constantly for error propagation: if $V = \pi r^2 h$ and $r$, $h$ each have small measurement errors, the error in $V$ is roughly $V_r\,\Delta r + V_h\,\Delta h$.

```python
import sympy as sp

x, y = sp.symbols("x y")
h = 100 - x**2 - 2*y**2
grad = [sp.diff(h, v) for v in (x, y)]
print("grad h =", grad, "at (3,1):", [g.subs({x: 3, y: 1}) for g in grad])
f = x**2 * y + sp.sin(y)
print(sp.diff(f, x), "|", sp.diff(f, y), "| mixed:", sp.diff(f, x, y), sp.diff(f, y, x))
```

```text
grad h = [-2*x, -4*y] at (3,1): [-6, -4]
2*x*y | x**2 + cos(y) | mixed: 2*x 2*x
```

The last line shows a handy fact: for smooth functions the order of mixed partials doesn't matter, $f_{xy} = f_{yx}$.

> **Try It Yourself (10 mins):** For $T(x, y) = 20 + 5e^{-(x^2 + y^2)}$, the temperature on a hot plate: (a) find $\nabla T$ at $(1, 0)$; (b) which direction should an ant at $(1, 0)$ walk to cool down fastest? (c) A cylinder has $r = 5.0 \pm 0.1$ cm and $h = 10.0 \pm 0.2$ cm; estimate the uncertainty in $V = \pi r^2 h$ with the tangent-plane formula.

### 29. Gradient Descent: How Machines Learn by Rolling Downhill

#### The Idea

To find the *bottom* of a landscape when you can't see it, feel which way is downhill, take a step that way, repeat. Downhill is $-\nabla f$, so the update is:

$$
\vb{x}_{k+1} = \vb{x}_k - \eta\,\nabla f(\vb{x}_k)
$$

The step size $\eta$ (eta) is the **learning rate**. Augustin-Louis Cauchy described this method in 1847. Today it (with refinements like momentum and Adam) trains essentially every neural network.

#### Worked Example: A Stretched Bowl

$f(x, y) = x^2 + 5y^2$ has its minimum at $(0, 0)$, with $\nabla f = (2x, 10y)$. Starting at $(-3, 1.5)$ with $\eta = 0.05$:

$$
\begin{aligned}
\nabla f(-3, 1.5) &= (-6,\ 15)\\
(x_1, y_1) &= (-3, 1.5) - 0.05(-6, 15) = (-2.7,\ 0.75)
\end{aligned}
$$

Each step multiplies $x$ by $1 - 2\eta = 0.9$ and $y$ by $1 - 10\eta = 0.5$. The steep direction ($y$) converges fast, the shallow one ($x$) slowly. Now try $\eta = 0.18$: $y$ is multiplied by $1 - 1.8 = -0.8$ each step, so it zig-zags across the valley. Push past $\eta = 0.2$ and $\abs{1 - 10\eta} > 1$: the iteration **diverges**. That's the whole learning-rate story in one example: too small is slow, too big blows up, and the limit is set by the steepest direction.

![Contour ellipses of x squared plus 5 y squared with two descent paths from the point minus 3, 1.5: a smooth curving path for learning rate 0.05 and a zig-zag path for learning rate 0.18, both heading to the minimum at the origin.](figures/fig09_gradient_descent.svg)

*Figure 9. Gradient descent on a stretched bowl. A larger learning rate zig-zags across the steep direction.*

#### Fitting a Line, the Machine-Learning Way

Fit $y \approx wx + b$ to data by minimizing the mean squared error $L(w, b) = \frac{1}{N}\sum (wx_i + b - y_i)^2$. The chain rule gives the gradient:

$$
\pdv{L}{w} = \frac{2}{N}\sum (wx_i + b - y_i)\,x_i,
\qquad
\pdv{L}{b} = \frac{2}{N}\sum (wx_i + b - y_i)
$$

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 5, 50)
y = 2.0 * x + 1.0 + rng.normal(0, 0.5, 50)       # true line: w=2, b=1, plus noise

w, b, eta = 0.0, 0.0, 0.02
for step in range(2001):
    err = w * x + b - y
    gw, gb = 2 * np.mean(err * x), 2 * np.mean(err)
    w, b = w - eta * gw, b - eta * gb
    if step % 500 == 0:
        print(f"step {step:4d}  loss {np.mean(err**2):.4f}  w {w:.3f}  b {b:.3f}")
print("least squares check:", np.polyfit(x, y, 1))
```

```text
step    0  loss 48.6939  w 0.837  b 0.251
step  500  loss 0.2483  w 2.053  b 0.876
step 1000  loss 0.2483  w 2.052  b 0.879
step 1500  loss 0.2483  w 2.052  b 0.879
step 2000  loss 0.2483  w 2.052  b 0.879
least squares check: [2.0523362  0.87873557]
```

#### From Here to Large Language Models

Swap two parameters for billions, the line for a deep network, and squared error for a next-word prediction loss, and you have large language model training. The gradient of the loss with respect to every weight is computed by **backpropagation**, which is the chain rule applied systematically backward through the network, and the update is a refined gradient descent step on a small random batch of data (**stochastic gradient descent**). *The "Pro Enough" Guide to Building LLMs* picks up exactly here.

```mermaid
flowchart LR
    D["Batch of data"] --> F["Forward pass: predictions"]
    F --> L["Loss: how wrong?"]
    L --> B["Backward pass: gradient via chain rule"]
    B --> U["Update: w = w - eta * grad"]
    U --> D
```

> **Try It Yourself (10 mins):** Run the line-fitting code with `eta = 0.001`, `0.02` and `0.15`. Which converges, which crawls, which explodes? Then, on paper, find the largest learning rate for which gradient descent on $f(x) = 3x^2$ converges. (Hint: each step multiplies $x$ by $1 - 6\eta$.)

## Part 5: Ride the Elevator

### 30. The Plan: Turning a Phone into a Physics Lab

#### The Mission

Your phone contains an **accelerometer**, a tiny MEMS chip that measures acceleration along three axes, many times a second. Put the phone flat on the floor of an elevator, record a ride, and you hold $a(t)$: the second derivative of the elevator's height. The next eight sections use nearly every idea in this guide on that ride:

| Question | Calculus tool | Section |
| :--- | :--- | :--- |
| What does the raw signal look like, and what's wrong with it? | Averages, limits, units | 31 |
| How fast did we go, and how high? | Integration (cumulative trapezoid) | 32 |
| Why does the height keep growing after we stopped? | Error accumulation, integrating a constant | 33 |
| How "jerky" was the ride? | Numerical differentiation of noisy data | 34 |
| Can we describe the ride with a few numbers? | Model fitting, least squares | 35 |
| How tall is the building, and how sure are we? | Integration, the barometric derivative, error bars | 36 |
| Could the ride be smoother? | Optimization, polynomials, SymPy | 37 |

```mermaid
flowchart LR
    R["Record a(t) with phyphox"] --> C["Clean: remove gravity and bias"]
    C --> I1["Integrate: v(t)"]
    I1 --> I2["Integrate: height z(t)"]
    C --> D["Differentiate: jerk j(t)"]
    C --> M["Fit a ride model"]
    I2 --> H["Building height"]
    M --> H
    P["Barometer p(t)"] --> H
    M --> O["Design a smoother ride"]
```

#### Recording Your Own Ride

**phyphox** is a free app for Android and iOS from RWTH Aachen University that turns phone sensors into lab instruments, with no ads and no account. To record:

1. Install phyphox and open the **Acceleration with g** experiment. (There's also a built-in **Elevator** experiment that combines the accelerometer with the barometer; use it if your phone has a pressure sensor.)
2. Lay the phone flat, screen up, on the elevator floor. Flat matters: then the $z$-axis points straight up.
3. Press play, then **keep the phone still for at least 3 seconds before the elevator moves** and 3 seconds after it stops. Those still windows are your calibration data, and Section 33 can't work without them.
4. Ride several floors, stop, and use **Export Data → CSV (Comma, decimal point)**.

Be a good neighbor: ride when it isn't busy, don't hold the doors, and guard the phone on the floor.

#### No Phone? Use the Sample Ride

This guide's repository includes a script that generates a realistic ride, with the imperfections a real phone adds: a calibration offset, a slow drift, noise, floor vibration, slightly uneven sample times, and a small tilt. The true height is hidden in the script; try not to peek until Section 36.

```bash
uv run --no-project --with numpy python data/make_elevator_data.py
head -3 data/elevator_accel.csv
```

```text
2674 accel samples over 26.69 s; ride lasts 17.70 s; true climb 36.00 m
"Time (s)","Acceleration x (m/s^2)","Acceleration y (m/s^2)","Acceleration z (m/s^2)","Absolute acceleration (m/s^2)"
0.000000,0.226200,-0.053214,9.908965,9.911689
0.009683,0.303994,-0.026892,9.824537,9.829276
```

(Okay, the script prints the answer when you run it. Cover that line with your thumb.) The format matches a phyphox export: time, three acceleration axes, and the magnitude. A second file, `data/elevator_pressure.csv`, holds barometer readings for Section 36. Column names vary a little between phyphox versions and languages, so the code below picks columns by position.

> **Try It Yourself (5 mins):** Generate the sample data (or record your own), open the CSV in a spreadsheet, and find (a) the time between samples, (b) the typical $z$ value when the phone is still, and (c) roughly when the elevator starts and stops moving. Write down your guesses; Section 31 checks them.

### 31. Look Before You Integrate: Gravity, Bias and Noise

#### Plot It First

The number-one rule of data work: look at the data before you compute anything.

```python
import numpy as np

d = np.genfromtxt("data/elevator_accel.csv", delimiter=",", skip_header=1)
t, az = d[:, 0], d[:, 3]                         # time and z-acceleration
dt = np.diff(t)
print(f"{t.size} samples, dt mean {dt.mean()*1000:.2f} ms, min {dt.min()*1000:.2f}, max {dt.max()*1000:.2f}")
still = t < 3.0
print(f"still: mean {az[still].mean():.4f} m/s^2, std {az[still].std():.4f}")
print(f"overall min {az.min():.2f}, max {az.max():.2f}")
```

```text
2674 samples, dt mean 9.99 ms, min 8.50, max 11.33
still: mean 9.8577 m/s^2, std 0.0353
overall min 8.76, max 10.95
```

![Raw z-acceleration over 27 seconds, hovering near 9.86 with noise, rising to about 10.9 for a few seconds as the elevator speeds up, flat during cruise, then dipping to about 8.8 as it slows; a dashed red line at 9.81 sits visibly below the green still-phone mean.](figures/fig10_elevator_raw.svg)

*Figure 10. The raw $z$-axis signal. Shaded: the still windows at each end. Note the gap between textbook $g$ (red) and what the phone reads when still (green).*

#### Reading the Plot

1. **Gravity is in there.** A phone at rest reads about $+9.8\ \text{m/s}^2$ upward. That's not a bug: an accelerometer measures the push of the floor holding it up (the **specific force**), which is what you'd feel. Speeding up while going up adds to it (you feel heavy); slowing down subtracts (you feel light). So the elevator's own acceleration is $a(t) = a_z(t) - g$.
2. **"$g$" isn't 9.81 here.** The still phone reads 9.8577. Gravity varies a little with place (about 9.78 to 9.83), but most of this gap is **sensor bias**: phone accelerometers are commonly off by a few hundredths of a m/s². You don't need to know the cause; just subtract *whatever the phone reads at rest*.
3. **Noise:** sample-to-sample jitter with standard deviation about $0.035\ \text{m/s}^2$. It looks small next to $9.8$, but it'll matter when we differentiate.
4. **Uneven timing:** samples arrive every 8.5 to 11.3 ms, not exactly 10. Always integrate against the real timestamps, never assume a fixed $\Delta t$.
5. **The ride:** about +1 m/s² for a few seconds, zero while cruising, about −1 m/s², then still. The flat-topped plateaus mean the controller limits acceleration for comfort.

> [!IMPORTANT]
> **Subtract the measured rest value, not 9.81.** The difference looks tiny (0.048 m/s²). Section 33 shows it turns into a 17-meter error in the building's height.

> **Try It Yourself (6 mins):** Using the still windows, estimate the rest reading at the *end* of the recording (last 3 s). Is it the same as at the start? What could change during a 27-second ride? Then compute $\sqrt{a_x^2 + a_y^2 + a_z^2}$ for the still window and compare it with the $z$ reading alone: what does that tell you about tilt?

### 32. Integrating to Velocity and Height

#### The Idea

The Fundamental Theorem (Section 17) says velocity is the integral of acceleration and position is the integral of velocity, *plus starting values*:

$$
v(t) = v(0) + \int_0^t a(s)\,ds,
\qquad
z(t) = z(0) + \int_0^t v(s)\,ds
$$

We started at rest on the ground floor, so $v(0) = 0$ and $z(0) = 0$. Our data is samples, so we use the **cumulative trapezoid rule** (Section 27): the running total of trapezoid areas.

#### Worked Example: The First Few Samples by Hand

Suppose three consecutive samples of $a$ (after removing gravity) are $0.10$, $0.14$ and $0.18\ \text{m/s}^2$, spaced $0.01$ s apart, and $v = 0.50$ m/s at the first one. Then
$$
\begin{aligned}
v_2 &= 0.50 + \tfrac{0.10 + 0.14}{2}(0.01) = 0.5012\ \text{m/s}\\
v_3 &= 0.5012 + \tfrac{0.14 + 0.18}{2}(0.01) = 0.5028\ \text{m/s}
\end{aligned}
$$
That's all `cumulative_trapezoid` does, a few thousand times.

#### In Code

```python
import numpy as np
from scipy.integrate import cumulative_trapezoid

d = np.genfromtxt("data/elevator_accel.csv", delimiter=",", skip_header=1)
t, az = d[:, 0], d[:, 3]

for label, g in [("textbook 9.81", 9.81), ("still-phone mean", az[t < 3].mean())]:
    a = az - g
    v = cumulative_trapezoid(a, t, initial=0)       # v(0) = 0
    z = cumulative_trapezoid(v, t, initial=0)       # z(0) = 0
    print(f"{label:18s} peak v {v.max():.2f} m/s, final v {v[-1]:+.3f} m/s, final height {z[-1]:.1f} m")
```

```text
textbook 9.81      peak v 3.46 m/s, final v +1.431 m/s, final height 54.4 m
still-phone mean   peak v 2.58 m/s, final v +0.158 m/s, final height 37.4 m
```

Two answers, 17 m apart, from the same data. And even the better one says the elevator is still moving upward at 0.16 m/s at the end, when we know it's stopped.

![Two panels. Left: velocity versus time for three corrections; the textbook-g version ramps up and never returns to zero, the start-mean version ends slightly above zero, and the bias-line version returns to zero. Right: height versus time ending at 54.4, 37.4 and 36.1 meters.](figures/fig11_elevator_integrated.svg)

*Figure 11. Velocity and height from three ways of removing gravity. Only one of them gives a velocity that returns to zero when the elevator stops. (The bias-line fix comes in Section 33.)*

#### Sanity Checks You Can Do Right Now

- **Units:** m/s² integrated over s gives m/s; again gives m. Good.
- **Shape:** velocity should be flat during the cruise (zero acceleration) and return to zero at the end. The red curve fails that badly; the blue one fails slightly.
- **Magnitude:** about 2.5 m/s is a typical mid-rise elevator speed; 3.5 m/s would be fast for an 18-second climb.

> **Try It Yourself (8 mins):** Integrate the sample data with `t` replaced by a fake perfectly even grid, `np.arange(len(t)) * 0.01`. How much does the final height change? Then try the left Riemann sum (`np.cumsum(a[:-1] * np.diff(t))`) instead of the trapezoid rule. Which choice matters more here: the integration rule or the timestamps?

### 33. Drift: Why Double Integration Lies, and How to Fix It

#### The Math of Drift

Suppose your acceleration has a tiny constant error $b$ (a bias). Integrate once: the velocity error is $bt$, growing linearly. Integrate again: the position error is

$$
\Delta z(t) = \int_0^t b s\,ds = \tfrac12 b t^2
$$

It grows with the **square** of time. With the textbook value, $b = 9.8577 - 9.81 = 0.0477\ \text{m/s}^2$ over $T = 26.7$ s:

$$
\tfrac12(0.0477)(26.7)^2 \approx 17.0\ \text{m}
$$

That's exactly the gap between 54.4 m and 37.4 m. That's why phones can't track position by integrating for long, and why aircraft **inertial navigation** needs very expensive sensors plus corrections from GPS.

#### Where the Remaining Drift Comes From

The start-mean version still ends with $v = 0.158$ m/s. The rest reading at the end of the recording is about $0.011\ \text{m/s}^2$ higher than at the start: the bias crept during the ride (temperature changes are a common cause). A bias that grows linearly from 0 to $\delta$ over time $T$ leaves a velocity error of about $\delta T/2$; with $\delta = 0.011$ and $T = 26.7$ that's $0.15$ m/s, matching what we saw.

#### Fix 1: Zero-Velocity Update (ZUPT)

We *know* the elevator is stopped at the end, so $v(T)$ should be 0. If you assume the leftover velocity error grew linearly in time, subtract a straight line that removes it:

$$
v_{\text{fixed}}(t) = v(t) - v(T)\,\frac{t}{T}
$$

Foot-mounted trackers use this trick at every footstep.

#### Fix 2: A Bias Line from Both Still Windows

Better, if you have the data: measure the rest reading at the start ($g_0$, centered at $t_a$) and at the end ($g_1$, centered at $t_b$), assume the bias moves in a straight line between them, and subtract that line from the raw signal before integrating:

$$
g(t) = g_0 + (g_1 - g_0)\,\frac{t - t_a}{t_b - t_a}
$$

```python
import numpy as np
from scipy.integrate import cumulative_trapezoid as ctrap

d = np.genfromtxt("data/elevator_accel.csv", delimiter=",", skip_header=1)
t, az = d[:, 0], d[:, 3]
start, end = t < 3.0, t > t[-1] - 3.0
g0, g1 = az[start].mean(), az[end].mean()
ta, tb = t[start].mean(), t[end].mean()

# Fix 1: ZUPT on the start-mean result
v = ctrap(az - g0, t, initial=0)
v_zupt = v - v[-1] * (t - t[0]) / (t[-1] - t[0])
print(f"ZUPT:      final height {ctrap(v_zupt, t, initial=0)[-1]:.2f} m")

# Fix 2: bias line between the two still windows
a = az - (g0 + (g1 - g0) * (t - ta) / (tb - ta))
v = ctrap(a, t, initial=0)
z = ctrap(v, t, initial=0)
print(f"bias line: final height {z[-1]:.2f} m, final velocity {v[-1]:+.3f} m/s")
```

```text
ZUPT:      final height 35.30 m
bias line: final height 36.14 m, final velocity +0.006 m/s
```

The bias-line result passes an independent check: we never forced the final velocity to zero, yet it came out at 0.006 m/s. The ZUPT result *forced* it to zero, and as a consequence it can't use that as evidence; its assumption (a linear velocity error) doesn't match a drifting bias (which makes a quadratic one), so it overcorrects.

> [!TIP]
> **Prefer fixes that leave you a check.** A correction that forces the answer you expect also hides whether your model is right. Keep at least one known fact (here, "the elevator stopped") unused so you can test against it.

> **Try It Yourself (8 mins):** (a) By hand: a bias of $0.01\ \text{m/s}^2$ goes uncorrected for 60 s. How large is the position error? For 10 minutes? (b) In code, vary the still-window length (1 s, 2 s, 3 s) for the bias-line fix. How much does the height change? That spread is one ingredient of the error bar in Section 36.

### 34. Differentiating Noisy Data: Finding the Jerk

#### Why Jerk?

**Jerk** is the rate of change of acceleration, $j = \dv{a}{t}$, in m/s³. Your body tolerates steady acceleration well but notices sudden *changes* in it: jerk is what makes a ride feel abrupt. Elevator makers limit it on purpose, and lift ride-quality measurement standards (such as ISO 8100-34, formerly ISO 18738-1) treat jerk as a key quantity alongside acceleration and vibration.

#### The Naive Way Fails

Section 26 warned that differentiating amplifies noise by about $1/h$. Here's the damage:

```python
import numpy as np
from scipy.signal import savgol_filter

d = np.genfromtxt("data/elevator_accel.csv", delimiter=",", skip_header=1)
t, az = d[:, 0], d[:, 3]
a = az - az[t < 3].mean()

j_raw = np.gradient(a, t)
print(f"raw: jerk std while standing still = {j_raw[t < 3].std():.2f} m/s^3")

tu = np.arange(t[0], t[-1], 0.01)               # resample onto an even 100 Hz grid
au = np.interp(tu, t, a)
for w in [11, 25, 51, 101]:                     # window length in samples
    j = savgol_filter(au, w, 2, deriv=1, delta=0.01)
    ramp = (tu > 4.15) & (tu < 4.65)            # middle of the first jerk ramp
    print(f"window {w/100:.2f} s: still std {j[tu < 3].std():.3f}, ramp jerk {j[ramp].mean():.2f} m/s^3")
```

```text
raw: jerk std while standing still = 2.53 m/s^3
window 0.11 s: still std 0.336, ramp jerk 1.25 m/s^3
window 0.25 s: still std 0.119, ramp jerk 1.24 m/s^3
window 0.51 s: still std 0.041, ramp jerk 1.22 m/s^3
window 1.01 s: still std 0.019, ramp jerk 1.07 m/s^3
```

The raw derivative has noise of 2.5 m/s³ *while the phone is sitting still*, twice the size of the real jerk we're trying to measure. Useless.

#### The Fix: Fit Locally, Then Differentiate the Fit

A **Savitzky–Golay filter** slides a window along the data, fits a low-degree polynomial to the points in the window by least squares, and reports that polynomial's value or derivative at the center. You're differentiating a smooth local model instead of raw noise. (It expects evenly spaced samples, hence the resampling with `np.interp`.)

The window length is a trade-off you can see in the table: too short stays noisy; too long (1 s) smears out the 0.8-second ramp and underestimates it; about 0.5 s cuts the noise 60-fold and keeps the ramp.

The rule of thumb: the window should be shorter than the features you care about and much longer than the noise wiggles.

![Jerk versus time: the raw numerical derivative is a grey band of noise several meters per second cubed wide; the smoothed derivative is a clean red trace with four rectangular pulses of about plus or minus 1.2 at the start and end of each acceleration ramp.](figures/fig12_elevator_jerk.svg)

*Figure 12. Raw finite differences (grey) versus a Savitzky–Golay derivative with a 0.5 s window (red). Four clean jerk pulses appear: the start and end of speeding up, and of slowing down.*

> [!NOTE]
> **Smoothing is a modeling choice, not a free lunch.** Every filter assumes something about what the "real" signal looks like. State your window and method whenever you report a derivative of measured data, so someone else can reproduce it.

> **Try It Yourself (8 mins):** Replace the Savitzky–Golay derivative with a moving average followed by `np.gradient` (try `np.convolve(au, np.ones(51)/51, mode="same")`). Is the result as clean? What happens near the ends of the recording, and why?

### 35. Fitting a Model to the Ride

#### The Idea

Instead of integrating noise, describe the ride with a handful of physical parameters, fit them to the data, and do the calculus on the clean model. The jerk plot tells us the shape: acceleration ramps up linearly (constant jerk $J$), holds at a maximum $A$, ramps down, cruises with zero acceleration for a while, then mirrors that to stop. Engineers call this an **S-curve** (jerk-limited) motion profile. Its parameters:

| Symbol | Meaning |
| :--- | :--- |
| $t_0$ | when motion starts |
| $J$ | jerk during ramps (m/s³) |
| $A$ | peak acceleration (m/s²) |
| $t_a$ | time held at peak acceleration |
| $t_c$ | cruise time at constant speed |

Each ramp lasts $t_j = A/J$. The speed-up phase lasts $t_1 = 2t_j + t_a$.

#### Calculus on the Model

The cruise speed is the area under one acceleration "bump," two triangles and a rectangle:

$$
v_{\max} = 2\cdot\tfrac12 A t_j + A t_a = A\,(t_j + t_a)
$$

By symmetry, the average velocity during the speed-up phase is $v_{\max}/2$, and the same holds for slowing down. So the total climb is

$$
H = 2\cdot\frac{v_{\max}}{2}\,t_1 + v_{\max}\,t_c = v_{\max}\,(t_1 + t_c)
$$

No numerical integration needed, so no drift.

#### Fitting with Least Squares

`scipy.optimize.curve_fit` adjusts the parameters to minimize the sum of squared differences between model and data, the same loss as in Section 29, minimized with a smarter algorithm than plain gradient descent (Levenberg–Marquardt, which uses derivatives of the model to take better steps). It needs a reasonable starting guess, which we read off Figures 10 and 12.

```python
import numpy as np
from scipy.optimize import curve_fit

d = np.genfromtxt("data/elevator_accel.csv", delimiter=",", skip_header=1)
t, az = d[:, 0], d[:, 3]
a = az - az[t < 3].mean()

def ride(t, t0, A, J, ta, tc):
    tj = A / J
    t1 = 2 * tj + ta
    def bump(s):                                  # one speed-up acceleration pulse
        return np.where(s < 0, 0, np.where(s < tj, J * s,
               np.where(s < tj + ta, A, np.where(s < t1, A - J * (s - tj - ta), 0))))
    return bump(t - t0) - bump(t - t0 - t1 - tc)

p, cov = curve_fit(ride, t, a, p0=[4.5, 0.9, 1.0, 1.5, 10.0])
err = np.sqrt(np.diag(cov))
for name, val, e in zip(["t0", "A", "J", "ta", "tc"], p, err):
    print(f"{name:2s} = {val:7.3f} +/- {e:.3f}")
t0, A, J, ta, tc = p
vmax = A * (A / J + ta)
H = vmax * (2 * A / J + ta + tc)
print(f"cruise speed {vmax:.3f} m/s, climb {H:.2f} m")
print(f"residual std {np.std(a - ride(t, *p)):.4f} m/s^2")
```

```text
t0 =   3.998 +/- 0.004
A  =   0.999 +/- 0.002
J  =   1.234 +/- 0.009
ta =   1.688 +/- 0.008
tc =  11.089 +/- 0.008
cruise speed 2.494 m/s, climb 35.91 m
residual std 0.0381 m/s^2
```

#### Is the Fit Any Good?

- **Residuals:** the leftover scatter (0.038 m/s²) is about the same as the noise we measured with the phone sitting still (0.035). The model explains everything except the noise and a little vibration. That's what a good fit looks like.
- **Physics:** peak acceleration of 1.0 m/s² (about a tenth of $g$), jerk about 1.2 m/s³, cruise speed 2.5 m/s. All plausible for a comfortable passenger elevator.
- **Agreement:** the fitted jerk matches Section 34's independent estimate.

> [!CAUTION]
> **The ± numbers from `curve_fit` only count random noise.** They know nothing about the bias we subtracted, a tilted phone, or a slightly wrong model. Real uncertainty is bigger (Section 36).

> **Try It Yourself (10 mins):** Start `curve_fit` from a poor guess, such as `p0=[2, 0.5, 3, 0.5, 5]`. Does it still find the same answer? Then fit a simpler model with no jerk limit (instant jumps to $\pm A$) and compare the residual standard deviation. Which model does the data prefer?

### 36. How Tall Is the Building? Three Answers and an Error Bar

#### A Third, Independent Method: The Barometer

Air pressure drops as you go up, because there's less air above you. In a column of air of density $\rho$, the pressure changes with height according to a derivative, the **hydrostatic equation**:

$$
\dv{p}{z} = -\rho g
$$

Over a building's height, $\rho$ hardly changes, so integrating gives $\Delta p = -\rho g\,\Delta z$, or

$$
\Delta z = -\frac{\Delta p}{\rho g}
$$

With $\rho \approx 1.2\ \text{kg/m}^3$ for indoor air and $g \approx 9.81$, every meter of climb drops the pressure by about 11.8 Pa, or 0.118 hPa. Phone barometers can resolve changes smaller than that.

```python
import numpy as np

p = np.genfromtxt("data/elevator_pressure.csv", delimiter=",", skip_header=1)
tp, P = p[:, 0], p[:, 1]                      # time (s), pressure (hPa)
dp_pa = (P[tp < 3].mean() - P[tp > tp[-1] - 3].mean()) * 100
for rho in (1.15, 1.20, 1.25):                # plausible indoor air densities
    print(f"rho {rho}: climb {dp_pa / (rho * 9.81):.2f} m")
print(f"pressure drop {dp_pa:.1f} Pa")
```

```text
rho 1.15: climb 37.55 m
rho 1.2: climb 35.99 m
rho 1.25: climb 34.55 m
pressure drop 423.7 Pa
```

#### Putting the Answers Side by Side

| Method | Height | Main uncertainty |
| :--- | :--- | :--- |
| Integrate with textbook $g$ | 54.4 m | Wrong; bias makes it drift (Section 33) |
| Integrate, start-window bias only | 37.4 m | Bias drift during the ride |
| Integrate, bias line (Section 33) | 36.1 m | Still-window choice, noise; a few tenths of a meter |
| Fitted S-curve model (Section 35) | 35.9 m | Model shape, bias; a few tenths of a meter |
| Barometer, $\rho = 1.20$ | 36.0 m | Air density: about ±4%, so ±1.5 m |

#### Combining Them Honestly

The good methods cluster within about 0.2 m of each other. That's strong evidence, because the barometer and the accelerometer fail in unrelated ways (drift versus air density and weather). When independent methods agree, you can believe the answer.

A fair report: **the climb was about 36.0 m, give or take roughly 0.5 m**, the error bar set by the spread of the accelerometer methods, with the barometer as an independent check. At a typical 3 to 4 m per floor, that's about 9 to 12 floors; if the building's floors are 3.6 m apart, it's ten.

Now open `data/make_elevator_data.py`: the true climb is 36.0 m. Your answer is right, and more importantly, you knew it was right before you looked.

> [!TIP]
> **Report a number, an uncertainty, and how you got both.** "36.0 ± 0.5 m (accelerometer, bias-corrected; barometer agrees within 0.2 m)" is pro-level. "36.14 m" alone claims a precision you don't have.

> **Try It Yourself (10 mins):** (a) By hand, how big is the pressure difference between the floor and ceiling of a 3 m room, in Pa? (b) Estimate the error in the barometer method if the outdoor pressure drifts by 0.2 hPa during the ride because of weather. (c) Which measurement would you trust for a 100-floor ride lasting a minute, and why? (Think about how each error grows with time and height.)

### 37. Designing a Smoother Ride: Minimum Jerk

#### The Question

You're designing the motion of a lift: move $D = 36$ m in time $T$, starting and ending at rest with zero acceleration. What profile is *smoothest*? Define "smooth" as small total squared jerk:

$$
\text{cost} = \int_0^T \left(\dv[3]{x}{t}\right)^2 dt
$$

This **minimum-jerk** criterion also describes human reaching movements (Flash and Hogan, 1985), which is why robot arms programmed this way look natural.

#### Finding the Optimal Profile

This is optimization over a whole *function*, not a single number, which is the job of the **calculus of variations** (beyond this guide; Appendix C has pointers). Its answer, which we'll take on trust, is that the optimal $x(t)$ satisfies $x^{(6)} = 0$, so it's a polynomial of degree 5. We have six boundary conditions to pin its six coefficients: position, velocity and acceleration at both ends. Let SymPy do the algebra:

```python
import sympy as sp

t, T, D = sp.symbols("t T D", positive=True)
c = sp.symbols("c0:6")
x = sum(c[k] * t**k for k in range(6))
conds = [x.subs(t, 0), sp.diff(x, t).subs(t, 0), sp.diff(x, t, 2).subs(t, 0),
         x.subs(t, T) - D, sp.diff(x, t).subs(t, T), sp.diff(x, t, 2).subs(t, T)]
x_opt = sp.factor(x.subs(sp.solve(conds, c)))
print("x(t) =", x_opt)
print("peak v =", sp.simplify(sp.diff(x_opt, t).subs(t, T/2)))
print("cost   =", sp.simplify(sp.integrate(sp.diff(x_opt, t, 3)**2, (t, 0, T))))
```

```text
x(t) = D*t**3*(10*T**2 - 15*T*t + 6*t**2)/T**5
peak v = 15*D/(8*T)
cost   = 720*D**2/T**5
```

In terms of $\tau = t/T$ (the fraction of the trip completed), that's the famous **minimum-jerk polynomial**:

$$
x(t) = D\left(10\tau^3 - 15\tau^4 + 6\tau^5\right)
$$

Its peak speed is $\tfrac{15}{8}D/T = 1.875\,D/T$ (at the midpoint), and its peak acceleration works out to $\tfrac{10}{\sqrt3}D/T^2 \approx 5.77\,D/T^2$ (at $\tau = \tfrac12 \pm \tfrac{\sqrt3}{6}$).

#### Comparing with the Real Elevator

Use the same distance and trip time as our measured ride, $D = 36$ m and $T = 17.7$ s:

| | Real S-curve | Minimum jerk |
| :--- | :--- | :--- |
| Peak speed | 2.5 m/s | $1.875 \times 36/17.7 \approx 3.81$ m/s |
| Peak acceleration | 1.0 m/s² | $5.77 \times 36/17.7^2 \approx 0.66$ m/s² |
| Jerk cost $\int j^2\,dt$ | $4 J^2 t_j = 4(1.25)^2(0.8) = 5.0$ | $720 D^2/T^5 \approx 0.54$ |

![Two panels comparing the S-curve and the minimum-jerk profile for a 36 meter, 17.7 second trip. Left: velocity, a flat-topped trapezoid peaking at 2.5 meters per second versus a smooth bell peaking near 3.8. Right: acceleration, rectangular-ish pulses of plus and minus 1 versus a smooth wave peaking near 0.66.](figures/fig13_min_jerk.svg)

*Figure 13. The S-curve (blue) versus the minimum-jerk profile (red) for the same trip.*

The minimum-jerk ride is about nine times smoother by this measure, with gentler acceleration. So why don't elevators use it? Look at the peak speed: 3.8 m/s. Real lifts have a **rated speed** set by the motor, the shaft and safety equipment. Add that constraint and redo the optimization:

```python
import numpy as np

D, v_max, a_max = 36.0, 2.5, 1.0
T_speed = 1.875 * D / v_max                    # from peak v = 1.875 D/T <= v_max
T_accel = np.sqrt(10 / np.sqrt(3) * D / a_max) # from peak a = 5.77 D/T^2 <= a_max
T = max(T_speed, T_accel)
print(f"min-jerk needs T >= {T_speed:.1f} s (speed) and >= {T_accel:.1f} s (accel): T = {T:.1f} s")
print(f"cost at that T: {720 * D**2 / T**5:.3f}  vs S-curve 5.0 in 17.7 s")
```

```text
min-jerk needs T >= 27.0 s (speed) and >= 14.4 s (accel): T = 27.0 s
cost at that T: 0.065  vs S-curve 5.0 in 17.7 s
```

Under a 2.5 m/s speed limit, the pure minimum-jerk ride takes 27 s instead of 17.7 s, over 50% longer. The S-curve wins on time because it reaches top speed quickly and *stays* there. That's the real engineering answer: an S-curve with limits on speed, acceleration and jerk is the fastest ride that respects all three comfort limits, and designers make it feel smoother by rounding its corners (limiting the rate of change of jerk, sometimes called **snap**). Optimization is always "best *subject to constraints*," and the constraints are where the engineering lives.

> **Try It Yourself (12 mins):** (a) Verify by hand that $x(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ satisfies $x(0) = 0$, $x(1) = 1$, and that its first and second derivatives vanish at both ends. (b) For an S-curve with $A = 1.0$, $v_{\max} = 2.5$ and $D = 36$, write the trip time as a function of the jerk limit $J$ (use $H = v_{\max}(t_1 + t_c)$) and show that it equals $D/v_{\max} + v_{\max}/A + A/J$. How much time does doubling $J$ from 1.25 to 2.5 save?

## Part 6: When Things Go Wrong, and Where to Go Next

### 38. My Answer Is Wrong, Now What? The Calculus Debugging Playbook

Everyone gets wrong answers; pros *notice* first. Try these roughly in order.

#### 1. Check the Units (Dimensional Analysis)

Every term in an equation must have the same units, and the answer must have the units of the thing you asked for. Derivatives divide units ($\text{m} \to \text{m/s}$); integrals multiply them ($\text{m/s}^2 \cdot \text{s} = \text{m/s}$). If your "volume" comes out in $\text{cm}^2$, a factor is missing. Arguments of $e^x$, $\ln$ and $\sin$ must be dimensionless, which is why it's $e^{-t/\tau}$ and $\sin(\omega t)$.

#### 2. Check the Signs

Is the thing increasing or decreasing? Is the area above or below the axis? A cooling cup must have $T' < 0$; a ladder's top slides *down*. Sign errors from the chain rule ($\cos x \to -\sin x$), from subtraction order ($F(b) - F(a)$, not the reverse) and from "up is positive" conventions are the most common bugs in this guide's subject.

#### 3. Try Limiting and Special Cases

Plug in values where you know the answer. Set the rate to zero, the time to zero, a length to infinity, two parameters equal. Does the sphere formula give 0 for $r = 0$? Does the ladder's top stop moving when the foot is at the wall? Does your probability density integrate to 1? Section 14's ladder analysis and Section 36's three-method comparison are this rule in action.

#### 4. Estimate First (Fermi Check)

Before computing, guess the order of magnitude. A 10-floor building is about 30 to 40 m; an elevator moves a few m/s; a soda can's radius is a few cm. An answer that's off by a factor of 10 from your guess deserves a second look, and the 54 m "building" in Section 32 should have set off this alarm.

#### 5. Check Numerically

Differentiate your antiderivative and compare it with the integrand at a random point. Compare a symbolic derivative with a central difference. Compare a definite integral with `quad`. Thirty seconds of Python catches most algebra slips.

```python
import numpy as np

F = lambda x: x * np.log(x) - x           # claimed antiderivative of ln x
f = np.log
x0, h = 2.7, 1e-5
print((F(x0 + h) - F(x0 - h)) / (2 * h), "vs", f(x0))
```

```text
0.993251773007131 vs 0.9932517730102834
```

#### 6. Hunt the Classic Bugs

| Symptom | Likely cause |
| :--- | :--- |
| Derivative of a product/quotient way off | Multiplied derivatives instead of using the product/quotient rule |
| Chain rule answer missing a factor | Forgot the inner derivative |
| Trig result off by about 57× | Degrees instead of radians |
| Definite integral sign flipped | Subtracted $F(a) - F(b)$, or the curves swapped in an area |
| Substitution gives a weird number | Changed variable but not the limits (or vice versa) |
| Riemann/trapezoid sum off by one slice | $n$ intervals means $n+1$ points; check `linspace` arguments |
| Integrated data drifts | Bias or wrong offset (Section 33) |
| Numerical derivative is noise | Step too small or data noisy (Sections 26 and 34) |
| `quad` gives a number for a divergent integral | Check convergence by reasoning (Section 23) |

#### 7. When Stuck, Simplify

Solve an easier version (a special case, round numbers), then add the complication back.


> **Try It Yourself (8 mins):** Each claim has a bug; find it with one of the checks above. (a) $\int_0^2 3x^2\,dx = 12$. (b) $\dv{x}\sin(3x) = \cos(3x)$. (c) The derivative of $\sin x$ at $x = 30$ is $\cos 30 \approx 0.866$ "because $\cos 30° = 0.866$." (d) A falling ball covers $4.9t^2$ meters in $t$ seconds, so its average speed over the first 2 s is 19.6 m/s.

### 39. Where Calculus Goes Next

You now have the core: limits, derivatives, integrals, the theorem that ties them together, series, numerics, and a first taste of several variables. Here's where each road leads.

- **Differential equations.** Section 10's cooling law, $T' = -k(T - T_{\text{room}})$, was an equation for an unknown *function*. Most laws of physics take that form. *The "Pro Enough" Guide to Differential Equations* is the natural next step and assumes this guide.
- **Multivariable and vector calculus.** Gradients grow into multiple integrals, divergence and curl: the language of fluids and electromagnetism, used in *The "Pro Enough" Guide to Physics*.
- **Linear algebra.** Vectors and matrices handle many variables at once; the Hessian matrix of second derivatives describes a landscape near its minimum.
- **Optimization and machine learning.** Gradient descent, its many refinements, and automatic differentiation. *The "Pro Enough" Guide to Building LLMs* shows how they train real models.
- **Probability and statistics.** Densities, expectations and the normal distribution are all integrals (Section 22).
- **Numerical and real analysis.** Why algorithms converge and how floating point bites; and the proofs this guide skipped.
- **Discrete cousins.** Sums instead of integrals and differences instead of derivatives: *The "Pro Enough" Guide to Discrete Math* covers that side.

The single best habit to keep: whenever you meet a formula, ask "what is changing, with respect to what, and what is piling up?" That question is calculus.

> **Try It Yourself (10 mins):** Record a ride of your own (an elevator, a car pulling away from a light, a bike ride with the phone in a pocket) and run the Part 5 pipeline on it. What broke that didn't break on the sample data? Write down one fix.

## Appendix A: The "Pro Enough" Calculus Cheat Sheet

### Limits

| Fact | Formula |
| :--- | :--- |
| Definition | $\lim_{x\to a}f(x) = L$: for all $\varepsilon>0$ some $\delta>0$ works |
| Key limits | $\lim_{x\to0}\frac{\sin x}{x} = 1$, $\lim_{n\to\infty}(1+\frac1n)^n = e$ |
| Continuity at $a$ | $\lim_{x\to a}f(x) = f(a)$ |
| L'Hôpital ($\frac00$, $\frac\infty\infty$) | $\lim\frac fg = \lim\frac{f'}{g'}$ |
| Growth ladder ($p > 0$) | $\ln x \ll x^p \ll e^x \ll x!$ |

### Derivatives

| Rule | Formula |
| :--- | :--- |
| Definition | $f'(x) = \lim_{h\to0}\frac{f(x+h)-f(x)}{h}$ |
| Power | $(x^n)' = nx^{n-1}$ |
| Product / quotient | $(fg)' = f'g + fg'$; $(f/g)' = (f'g - fg')/g^2$ |
| Chain | $(f(g(x)))' = f'(g(x))\,g'(x)$ |
| Exp / log | $(e^x)' = e^x$, $(a^x)' = a^x\ln a$, $(\ln x)' = 1/x$ |
| Trig | $(\sin x)' = \cos x$, $(\cos x)' = -\sin x$, $(\tan x)' = \sec^2 x$ |
| Inverse trig | $(\arctan x)' = \frac{1}{1+x^2}$, $(\arcsin x)' = \frac{1}{\sqrt{1-x^2}}$ |
| Tangent line | $y = f(a) + f'(a)(x-a)$ |
| Newton's method | $x_{n+1} = x_n - f(x_n)/f'(x_n)$ |

### Integrals

| Rule | Formula |
| :--- | :--- |
| FTC | $\int_a^b f\,dx = F(b) - F(a)$; $\dv{x}\int_a^x f\,dt = f(x)$ |
| Power | $\int x^n\,dx = \frac{x^{n+1}}{n+1} + C$ ($n\ne-1$); $\int\frac1x\,dx = \ln\abs{x}+C$ |
| Exp / trig | $\int e^{kx}dx = \frac1k e^{kx}+C$; $\int\sin x\,dx = -\cos x + C$ |
| Substitution | $\int f(g(x))g'(x)\,dx = \int f(u)\,du$ |
| By parts | $\int u\,dv = uv - \int v\,du$ |
| Area between | $\int_a^b(f_{\text{top}} - f_{\text{bot}})\,dx$ |
| Disk volume | $V = \pi\int_a^b f(x)^2\,dx$ |
| Average value | $\frac{1}{b-a}\int_a^b f\,dx$ |
| $p$-test | $\int_1^\infty x^{-p}dx$ converges iff $p>1$ |

### Series

| Series | Formula |
| :--- | :--- |
| Geometric | $\sum_{n\ge0} ar^n = \frac{a}{1-r}$, $\abs{r}<1$ |
| Taylor | $f(x) = \sum \frac{f^{(k)}(a)}{k!}(x-a)^k$ |
| $e^x$, $\sin x$, $\cos x$ | $\sum\frac{x^n}{n!}$, $\sum\frac{(-1)^k x^{2k+1}}{(2k+1)!}$, $\sum\frac{(-1)^k x^{2k}}{(2k)!}$ |
| $\ln(1+x)$ | $x - \frac{x^2}{2} + \frac{x^3}{3} - \cdots$ |

### Numerics (step $h$)

| Method | Formula | Error |
| :--- | :--- | :--- |
| Forward difference | $\frac{f(x+h)-f(x)}{h}$ | $O(h)$ |
| Central difference | $\frac{f(x+h)-f(x-h)}{2h}$ | $O(h^2)$ |
| Trapezoid | $h(\frac12y_0 + y_1 + \cdots + \frac12y_n)$ | $O(h^2)$ |
| Simpson | $\frac h3(y_0 + 4y_1 + 2y_2 + \cdots + y_n)$ | $O(h^4)$ |
| Gradient descent | $\vb{x} \leftarrow \vb{x} - \eta\nabla f$ | needs small enough $\eta$ |

### Python One-Liners

| Job | Code |
| :--- | :--- |
| Derivative / integral | `sp.diff(f, x)` / `sp.integrate(f, (x, a, b))` |
| Limit / series | `sp.limit(f, x, a)` / `sp.series(f, x, 0, n)` |
| Numeric integral | `scipy.integrate.quad(f, a, b)` |
| Running integral of data | `cumulative_trapezoid(y, t, initial=0)` |
| Derivative of data | `np.gradient(y, t)` or `savgol_filter(y, w, 2, deriv=1, delta=dt)` |
| Minimize / fit | `minimize_scalar(f, bounds=...)` / `curve_fit(model, t, y, p0=...)` |

### Greek Letters in This Guide

| Letter | Name | Used for |
| :--- | :--- | :--- |
| $\Delta$, $\delta$ | delta | A change; the input tolerance in $\varepsilon$-$\delta$ |
| $\varepsilon$ | epsilon | Output tolerance; machine epsilon |
| $\eta$ | eta | Learning rate |
| $\theta$ | theta | An angle |
| $\lambda$ | lambda | Rate of an exponential density |
| $\mu$, $\sigma$ | mu, sigma | Mean, standard deviation |
| $\pi$ | pi | 3.14159… |
| $\rho$ | rho | Density |
| $\tau$ | tau | Time constant; fraction of a trip |
| $\omega$ | omega | Angular frequency |
| $\xi$ | xi | "Some point in between" in error formulas |
| $\nabla$ | nabla | Gradient |

## Appendix B: The "Pro Enough" Glossary

### A
- **Accelerometer:** sensor measuring acceleration (strictly, specific force) along its axes.
- **Antiderivative:** a function $F$ with $F' = f$.
- **Automatic differentiation (autodiff):** computing exact derivatives of a program by applying the chain rule to each operation.
- **Average rate of change:** $\Delta f/\Delta x$ over an interval; slope of a secant.
- **Average value:** $\frac{1}{b-a}\int_a^b f\,dx$.

### B
- **Backpropagation:** the chain rule applied backward through a neural network to get every weight's gradient.
- **Bias (sensor):** a constant offset in a sensor reading.
- **Bisection method:** root finding by repeatedly halving an interval where the sign changes.

### C
- **CAS (Computer Algebra System):** software doing exact symbolic math (SymPy, Mathematica, Maxima).
- **Calculus of variations:** optimizing over functions rather than numbers.
- **Chain rule:** derivative of a composition: $f'(g(x))\,g'(x)$.
- **Concave up / down:** bending like a cup ($f''>0$) or a cap ($f''<0$).
- **Constant of integration ($C$):** the arbitrary constant in an indefinite integral; physically, an initial value.
- **Continuous:** no breaks; $\lim_{x\to a}f(x) = f(a)$.
- **Converge / diverge:** settle on a finite value / fail to.
- **Critical point:** where $f' = 0$ or is undefined.
- **CSV (Comma-Separated Values):** plain-text table format.
- **Cumulative trapezoid:** running total of trapezoid-rule areas.

### D
- **Definite integral:** $\int_a^b f\,dx$, a number (signed area).
- **Derivative:** instantaneous rate of change; slope of the tangent.
- **Desmos:** free browser graphing calculator.
- **Differentiable:** has a derivative at that point.
- **Differential equation:** an equation involving an unknown function and its derivatives.
- **Dimensional analysis:** checking that units match.
- **Directional derivative:** rate of change in a given direction, $\nabla f\cdot\vb{u}$.
- **Disk method:** volume of revolution from thin disks.
- **Domain:** allowed inputs of a function.
- **Drift:** error that grows over time, e.g. from integrating a bias.

### E
- **$e$:** Euler's number, about 2.71828; the base whose exponential is its own derivative.
- **Epsilon-delta ($\varepsilon$-$\delta$):** the precise definition of a limit.
- **erf (error function):** named non-elementary integral of $e^{-x^2}$.
- **Euler's formula:** $e^{i\theta} = \cos\theta + i\sin\theta$.
- **Extreme Value Theorem:** a continuous function on a closed interval has a max and a min.
- **Elementary function:** one built from powers, roots, exp, log and trig by arithmetic and composition.

### F
- **Finite difference:** derivative estimate from nearby samples.
- **Fermi estimate:** a quick order-of-magnitude guess used to sanity-check answers.
- **First / second derivative test:** classify critical points by a sign change of $f'$ / the sign of $f''$.
- **Function:** rule giving exactly one output per input.
- **FTC (Fundamental Theorem of Calculus):** differentiation and integration are inverses.

### G
- **$g$:** gravitational acceleration, about 9.8 m/s² near Earth's surface.
- **GeoGebra:** free graphing and geometry app.
- **Geometric series:** $\sum ar^n$; sums to $a/(1-r)$ when $\abs{r}<1$.
- **Gradient ($\nabla f$):** vector of partial derivatives; points uphill.
- **Gradient descent:** minimize by stepping along $-\nabla f$.

### H
- **Harmonic series:** $\sum 1/n$; diverges.
- **Hessian:** matrix of second partial derivatives.
- **Hydrostatic equation:** $dp/dz = -\rho g$.

### I
- **Implicit differentiation:** differentiating an equation without solving for $y$.
- **Improper integral:** infinite limit or unbounded integrand, defined by a limit.
- **Indefinite integral:** $\int f\,dx$, the family of antiderivatives.
- **Inertial navigation:** tracking position by integrating accelerations and rotations.
- **Inflection point:** where concavity changes.
- **Instantaneous rate of change:** the derivative.
- **Integral test:** $\sum f(n)$ and $\int f\,dx$ converge together (positive decreasing $f$).
- **Integration by parts:** $\int u\,dv = uv - \int v\,du$.
- **ISO 8100-34 (formerly ISO 18738-1):** international standard for measuring lift (elevator) ride quality.
- **IVT (Intermediate Value Theorem):** a continuous function takes every value between its endpoint values.

### J
- **Jerk:** rate of change of acceleration, m/s³.
- **Jupyter:** browser notebooks mixing code, output and notes.

### L
- **Learning rate ($\eta$):** step size in gradient descent.
- **Least squares:** fitting by minimizing the sum of squared residuals.
- **Level curve:** set where $f(x,y)$ is constant.
- **Levenberg–Marquardt:** curve-fitting algorithm used by `curve_fit`.
- **L'Hôpital's rule:** $\frac00$ or $\frac\infty\infty$ limits via $f'/g'$.
- **LIATE:** heuristic for choosing $u$ in integration by parts.
- **Limit:** the value a function approaches.
- **Linear approximation (linearization):** tangent-line estimate $f(a) + f'(a)(x-a)$.
- **Local max / min:** highest / lowest point nearby.

### M
- **Machine epsilon:** spacing of doubles near 1, about $2.2\times10^{-16}$.
- **Maclaurin series:** Taylor series at 0.
- **matplotlib:** Python plotting library.
- **MEMS (Micro-Electro-Mechanical Systems):** tiny machined sensors such as phone accelerometers.
- **Minimax polynomial:** polynomial approximation minimizing worst-case error.
- **Minimum-jerk trajectory:** motion minimizing $\int j^2\,dt$; the quintic $10\tau^3 - 15\tau^4 + 6\tau^5$.
- **MSE (Mean Squared Error):** average squared residual.

### N
- **Newton's method:** root finding by following tangent lines.
- **Normal (Gaussian) distribution:** the bell-curve density.
- **NumPy:** Python numeric array library.
- **Numerical integration / differentiation:** computing integrals / derivatives from numbers.

### O
- **$O(h^n)$ (big-O):** error shrinks like $h^n$.
- **Optimization:** finding a best value, usually under constraints.

### P
- **Partial derivative:** derivative in one variable, others held fixed.
- **Partial fractions:** splitting a rational function into simple pieces.
- **Partial sum:** sum of a series' first $N$ terms.
- **PDF (Probability Density Function):** $p(x)\ge0$, total area 1, probabilities are areas.
- **phyphox:** free phone-sensor lab app from RWTH Aachen University.
- **Power rule:** $(x^n)' = nx^{n-1}$.
- **Product / quotient rule:** derivatives of products / quotients.
- **$p$-test:** convergence test for $\int x^{-p}$ and $\sum n^{-p}$.

### Q
- **Quadratic convergence:** correct digits roughly double each step (Newton's method).

### R
- **Radian:** angle unit where arc length equals radius × angle; required for the clean trig derivatives.
- **Radius of convergence:** distance from the center within which a power series converges.
- **Range:** outputs a function produces.
- **Range reduction:** shrinking an argument into a small interval before evaluating a polynomial.
- **Rated speed:** an elevator's designed maximum speed.
- **Ratio test:** convergence from $\lim\abs{a_{n+1}/a_n}$.
- **Related rates:** linked quantities' time derivatives.
- **Remainder (Taylor):** the error of a Taylor polynomial.
- **Residual:** data minus model.
- **Riemann sum:** sum of rectangle areas approximating an integral.
- **Round-off error:** error from finite-precision arithmetic.

### S
- **S-curve profile:** jerk-limited motion: ramp, hold, ramp acceleration.
- **Savitzky–Golay filter:** smoothing (or differentiating) by local polynomial least squares.
- **SciPy:** Python scientific routines.
- **Secant line:** line through two points of a curve.
- **Sequence / series:** an ordered list / the sum of its terms.
- **Shell method:** volume of revolution from cylindrical shells.
- **Simpson's rule:** parabola-based numerical integration.
- **Snap:** rate of change of jerk.
- **Specific force:** what an accelerometer measures: acceleration minus gravity.
- **Squeeze theorem:** a function trapped between two with the same limit shares it.
- **Stochastic gradient descent (SGD):** gradient descent on random data batches.
- **Substitution ($u$-substitution):** the chain rule run backward.
- **SymPy:** Python computer algebra system.

### T
- **Tangent line / plane:** best linear approximation at a point.
- **Taylor polynomial / series:** polynomial matching a function's derivatives at a point.
- **Time constant ($\tau$):** decay scale in $e^{-t/\tau}$.
- **Trapezoid rule:** numerical integration with straight segments.
- **Truncation error:** error from cutting off an approximation.

### U
- **uv:** fast Python package and project manager.

### V
- **Vertical asymptote:** where a function blows up.

### W
- **Wolfram Alpha:** free web answer engine with symbolic math.
- **Work:** $\int F\,dx$, in joules.

### Z
- **ZUPT (Zero-Velocity Update):** resetting velocity drift when the sensor is known to be still.

## Appendix C: Where to Learn More

### Books
- **Gilbert Strang, *Calculus* (MIT OpenCourseWare, free):** a full textbook by a legendary teacher, free online.
- **Silvanus P. Thompson, *Calculus Made Easy*:** the 1910 classic that made calculus friendly; still delightful, and the original is in the public domain.
- **James Stewart, *Calculus: Early Transcendentals*:** the standard university text, with endless practice problems.
- **Michael Spivak, *Calculus*:** the rigorous route, for when you want the proofs.
- **Steven Strogatz, *Infinite Powers*:** a popular-science story of calculus and why it matters.
- **Jake VanderPlas, *Python Data Science Handbook* (O'Reilly, free online):** NumPy and matplotlib in depth.

### Courses and Sites
- **MIT OpenCourseWare 18.01 and 18.02:** single and multivariable calculus with lectures and problem sets.
- **Khan Academy:** free calculus courses with practice and instant feedback.
- **Paul's Online Math Notes (tutorial.math.lamar.edu):** clear notes and worked examples for Calculus I–III.
- **Desmos, GeoGebra, Wolfram Alpha:** graph and check.
- **SymPy, NumPy and SciPy documentation:** tutorials plus every function used here.
- **phyphox.org:** experiment ideas and documentation for the app in Part 5.

### YouTube
- **3Blue1Brown, "Essence of Calculus":** the best visual intuition for derivatives, integrals and the FTC anywhere.
- **Professor Leonard:** full-length university calculus lectures.

### Communities and Practice
- **Math Stack Exchange:** ask well-formed questions; search first, it's probably been answered.
- **r/learnmath and r/calculus:** friendly help for learners.
- **Project Euler:** math-plus-programming problems that reward clever sums and series.

## Appendix D: Answers to the Try It Yourself Problems

**§1.** 80 km/h. Above average on an open highway, below it at a red light.

**§2.** `simplify` returns 0, because $2\sin x\cos x = \sin 2x$.

**§3.** (a) $f(u) = e^u$, $g(x) = \sin x$. (b) $x > 2$.

**§4.** $7(e^{-1} - 1) \approx -4.42$ °C/min; the instantaneous rate at $t = 0$ is $-7$ °C/min.

**§5.** (a) 4, (b) $5/2$, (c) $1/6$.

**§6.** (a) $\delta = \varepsilon/5$. (b) $f(0) = 1 > 0$, $f(1) = \cos 1 - 1 < 0$. (c) $0.73908513$.

**§7.** $f'(x) = 6x - 5$; tangent at 2: $y = 7x - 12$.

**§8.** (a) $20x^4 - \frac{3}{2\sqrt x}$, (b) $6x^2 - 2x - 1$, (c) $\frac{x^2 - 6x}{(x-3)^2}$.

**§9.** (a) $-10x\sin(5x^2+1)$; $-xe^{-x^2/2}$. (b) $y' = -\frac{2x+y}{x+2y}$; at $(1,2)$: $-\tfrac45$.

**§10.** (a) $(2x - x^2)e^{-x}$, zero at $x = 0, 2$. (b) $\frac{2x}{x^2+1}$. (c) $\cos^2x - \sin^2x = \cos 2x$. (d) $3\ln2\cdot2^{3x}$.

**§11.** $g' = 4x^2(x - 3)$: $x = 0$ is not an extremum; $x = 3$ is the minimum, $g(3) = -27$. Inflections at $x = 0$ and $x = 2$; $g \to +\infty$ at both ends.

**§12.** (a) $\sqrt[3]{8.3} \approx 2.025$ (true 2.0247); $e^{0.05} \approx 1.05$ (true 1.0513). (b) $x_1 \approx 0.7504$, $x_2 \approx 0.7391$; root $0.7390851$. Newton needs about 4 steps; bisection about 27 for 8 decimals.

**§13.** $V = x(30 - 2x)^2$ on $[0, 15]$; $V' = (30-2x)(30-6x)$; $x = 5$ cm, $V = 2000\ \text{cm}^3$ (endpoints give 0).

**§14.** $\dot r = \frac{100}{4\pi(10)^2} \approx 0.080$ cm/s. Elevator: $d = 25$ m, $\dot d = \frac{15 \times 2.5}{25} = 1.5$ m/s.

**§15.** (a) $\tfrac12$, (b) 0, (c) 1.

**§16.** Left: 82 m; right: 114 m. Speed is increasing, so left underestimates.

**§17.** (a) $\tfrac{14}{3}$, (b) 1, (c) 1; the derivative is $e^{-x^2}$ (FTC part 1).

**§18.** (a) $\frac{(3x+1)^6}{18} + C$, (b) $-\frac{\cos^4x}{4} + C$, (c) $\tfrac12(1 - e^{-4}) \approx 0.4908$.

**§19.** (a) $x\sin x + \cos x + C$, (b) $(x^2 - 2x + 2)e^x + C$, (c) $\tfrac12e^x(\sin x - \cos x) + C$.

**§20.** (a) $\tfrac12\ln\abs{\frac{x-1}{x+1}} + C$. (b) $\frac1x + \frac{2}{(x-1)^2}$, integral $\ln\abs{x} - \frac{2}{x-1} + C$: the repeated factor gives a $1/(x-1)^2$ term and a non-log answer. (c) $\ln\abs{\sec x + \tan x} + C$.

**§21.** (a) $\tfrac{32}{3}$. (b) $\pi\int_0^h \frac{R^2x^2}{h^2}dx = \tfrac13\pi R^2h$.

**§22.** (a) 3 J. (b) 3. (c) $e^{-2} \approx 0.135$.

**§23.** (a) $\tfrac13$, (b) diverges, (c) $-1$.

**§24.** (a) $2 + 2\cdot\frac{1.2}{1 - 0.6} = 8$ m. (b) ratio $\frac{2}{n+1} \to 0$: converges. (c) $\tfrac{36}{99} = \tfrac{4}{11}$.

**§25.** (a) $1 - \frac{x^2}{2} + \frac{x^4}{24}$; $\cos0.2 \approx 0.9800667$, error $\le \frac{0.2^6}{720} \approx 9\times10^{-8}$. (b) $1 - x^2 + \frac{x^4}{2}$; integral $\approx 0.46146$ vs `quad` 0.46128.

**§26.** Forward errors 0.382, 0.188 (halved: $O(h)$). Central 0.0123, 0.0031 (quartered: $O(h^2)$).

**§27.** Trapezoid 0.74298; Simpson 0.74686; `quad` 0.746824.

**§28.** (a) $\nabla T = -10e^{-(x^2+y^2)}(x, y)$; at $(1,0)$: $(-3.68, 0)$. (b) Along $-\nabla T$: the $+x$ direction, away from the center. (c) $\Delta V \approx 2\pi rh\,\Delta r + \pi r^2\Delta h \approx 31.4 + 15.7 \approx 47\ \text{cm}^3$ on $V \approx 785\ \text{cm}^3$.

**§29.** 0.001 crawls ($b$ still 0.78 after 2000 steps), 0.02 converges, 0.15 explodes (the limit here is about 0.10). For $3x^2$: $\abs{1 - 6\eta} < 1$, so $\eta < \tfrac13$.

**§30.** About 10 ms; about 9.86 m/s²; moving from about 4 s to about 21.7 s.

**§31.** End rest reading 9.869, about 0.011 higher than at the start (bias drift). The 3-axis magnitude (9.861) slightly exceeds $a_z$, showing a small tilt.

**§32.** A fake even grid gives 37.51 m vs 37.41 m; the left Riemann sum gives 37.42 m. Here the timestamps matter more, and the gravity offset matters most of all.

**§33.** (a) 18 m after 60 s; 1800 m after 10 min. (b) 1 s: 36.15 m; 2 s: 35.89 m; 3 s: 36.14 m, a spread of about 0.25 m.

**§34.** Ramp jerk about 1.20 m/s³ with still noise about 0.06 m/s³: decent, a bit noisier than Savitzky–Golay. `mode="same"` treats missing samples beyond the ends as zeros, distorting the first and last 0.25 s; it's mild here only because $a \approx 0$ when still.

**§35.** From the poor guess it still finds the same parameters. The jump model fits much worse (residual about 0.29 m/s² vs 0.038), and `curve_fit` barely moves it: models with jumps have zero derivatives with respect to timing parameters, so derivative-based fitters get stuck.

**§36.** (a) About 35 Pa. (b) 20 Pa ÷ 11.8 Pa/m ≈ 1.7 m. (c) The barometer: accelerometer drift grows like $t^2$, while barometer error grows only slowly with height (density and weather).

**§37.** (a) $x(1) = 10 - 15 + 6 = 1$; $x' = 30\tau^2(1-\tau)^2$ and $x'' = 60\tau(1-\tau)(1-2\tau)$ vanish at 0 and 1. (b) $T = 14.4 + 2.5 + 1/J$: 17.7 s at $J = 1.25$, 17.3 s at $J = 2.5$; saves 0.4 s.

**§38.** (a) It's 8 (units/estimate: $x^3$ from 0 to 2). (b) Missing inner factor: $3\cos3x$. (c) Radians: $\cos(30\ \text{rad}) \approx 0.154$. (d) 19.6 is the distance in meters, not a speed; the average speed is $19.6/2 = 9.8$ m/s (19.6 m/s is the speed *at* $t = 2$).

**§39.** Open-ended. Common surprises: the phone isn't flat (use the magnitude column or rotate axes), there's no still window (record one next time), or the sample rate changes mid-recording (always integrate against real timestamps).
