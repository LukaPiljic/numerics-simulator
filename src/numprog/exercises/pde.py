"""Practice exercises for Modelling, time integration and PDEs (chapters 13-17).

Every generator takes a seed and returns an Exercise; GENERATORS maps each
chapter to its exercises in display order (see numprog.exercises).
"""

import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _frac,
    _ftex,
    _pr,
    _show,
    _tex_mat,
)
from numprog.part2.ch13_modelling import models as mdl
from numprog.part2.ch14_time_integration import time_integration as ti
from numprog.part2.ch14_time_integration import wave as wv
from numprog.part2.ch15_finite_volumes import conservation as cl
from numprog.part2.ch15_finite_volumes import systems as sy
from numprog.part2.ch16_finite_elements import fem, fem_p2
from numprog.part2.ch17_flow import flow as fl
from numprog.part2.ch17_flow import lbm

# --------------------------------------------------------------------------
# Chapter 13: Modelling and simulation
# --------------------------------------------------------------------------


def _par(x: object) -> str:
    """_show with parentheses around negative numbers (for 'a − (−b)')."""
    text = _show(x)
    return f"({text})" if text.startswith("-") else text


def _ftex_par(x: object) -> str:
    """_ftex with parentheses around negative numbers."""
    text = _ftex(x)
    return f"\\left({text}\\right)" if text.startswith("-") else text


def _quo(a: object, b: object) -> str:
    """The quotient a / b in LaTeX, fractions in it written with a slash."""
    return f"\\frac{{{_show(a)}}}{{{_show(b)}}}"


def equilibrium_type_exercise(seed: int) -> Exercise:
    """Classify a planar equilibrium from its Jacobian (trace, determinant)."""
    rng = np.random.default_rng(seed)
    kinds = ["saddle", "node", "focus", "centre"]
    want = kinds[seed % 4]
    while True:
        J = rng.integers(-4, 5, size=(2, 2))
        name, _ = mdl.classify_equilibrium(J)
        if name.split()[-1] == want:
            break
    tau = int(J[0, 0] + J[1, 1])
    delta = int(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
    kind = name.split()[-1]
    attracts = "yes" if name.startswith("stable") else "no"
    return Exercise(
        kind="equilibrium_type_exercise",
        title="What kind of equilibrium?",
        question="The linear planar system $y' = J y$ has an equilibrium at the "
        f"origin, with $$J = {_tex_mat(J.tolist())}.$$ Give the trace and "
        "determinant of $J$, the type of the equilibrium (saddle, node, focus or "
        "centre) and whether nearby solutions are attracted to it (yes or no).",
        fields=(
            Field("tau", "trace τ", Fraction(tau)),
            Field("delta", "determinant δ", Fraction(delta)),
            Field(
                "type",
                "type",
                kind,
                "choice",
                options=("saddle", "node", "focus", "centre"),
            ),  # fmt: skip
            Field(
                "attracts",
                "attracting?",
                attracts,
                "choice",
                mistakes=(
                    (
                        "yes",
                        "A centre is surrounded by closed orbits: "
                        "solutions circle forever, they are not attracted.",
                    ),
                )
                if kind == "centre"
                else (),
                options=("yes", "no"),
            ),
        ),
        steps=(
            f"$\\tau = {J[0, 0]} + {_par(int(J[1, 1]))} = {tau}$, "
            f"$\\delta = {J[0, 0]} \\cdot {_par(int(J[1, 1]))} - "
            f"{_par(int(J[0, 1]))} \\cdot {_par(int(J[1, 0]))} = {delta}$. "
            "The eigenvalues are $$\\frac{\\tau \\pm "
            "\\sqrt{\\tau^2 - 4\\delta}}{2}.$$",
            {
                "saddle": "$\\delta < 0$: real eigenvalues of opposite sign, a saddle "
                "(attracting along one direction, repelling along the other).",
                "node": "$\\delta > 0$ and $\\tau^2 - 4\\delta = "
                f"{tau * tau - 4 * delta} \\ge 0$: two real "
                "eigenvalues of the same sign, a node.",
                "focus": "$\\delta > 0$ and $\\tau^2 - 4\\delta = "
                f"{tau * tau - 4 * delta} < 0$: complex "
                "eigenvalues, solutions spiral, a focus.",
                "centre": "$\\tau = 0$ and $\\delta > 0$: purely imaginary "
                "eigenvalues, closed orbits around the equilibrium, a centre.",
            }[kind],
            "Attracting iff both eigenvalues have negative real part, i.e. "
            f"$\\tau < 0$ and $\\delta > 0$: {attracts}.",
        ),
        seed=seed,
    )


def mm1_metrics_exercise(seed: int) -> Exercise:
    """M/M/1 utilisation, mean number in system and time by Little's law."""
    rng = np.random.default_rng(seed)
    mu = int(rng.choice([4, 5, 6, 10, 12]))
    lam = int(rng.integers(1, mu))
    rho, L, W = (_frac(v) for v in mdl.mm1_theory(lam, mu))
    Lq = L - rho
    return Exercise(
        kind="mm1_metrics_exercise",
        title="An M/M/1 queue",
        question=f"Customers arrive at a single counter as a Poisson stream, "
        f"$\\lambda = {lam}$ per hour; service times are exponential with rate "
        f"$\\mu = {mu}$ per hour. Give the utilisation $\\rho$, the mean number "
        "of customers in the system $L$, the mean time in the system $W$ (hours) "
        "and the mean number waiting in the queue $L_q$.",
        fields=(
            Field("rho", "ρ", rho, mistakes=((Fraction(mu, lam), "ρ = λ/μ."),)),
            Field("L", "L", L, mistakes=((rho / (1 + rho), "L = ρ / (1 − ρ)."),)),
            Field(
                "W",
                "W (hours)",
                W,
                mistakes=((L * lam, "Little: L = λ W, so W = L / λ."),),
            ),  # fmt: skip
            Field(
                "Lq",
                "L_q",
                Lq,
                mistakes=((L, "L counts the customer in service too: L_q = L − ρ."),),
            ),
        ),
        steps=(
            f"$\\rho = \\lambda/\\mu = {lam}/{mu} = {_show(rho)}$: the counter is "
            "busy that fraction of the time (and $\\rho < 1$, so the queue is "
            "stable).",
            "The mean number in the system is $$L = \\frac{\\rho}{1 - \\rho} = "
            f"{_quo(rho, 1 - rho)} = {_ftex(L)}.$$",
            "Little's law $L = \\lambda W$ gives $$W = \\frac{L}{\\lambda} = "
            f"{_quo(L, lam)} = {_ftex(W)} \\text{{ hours}}.$$",
            "In service on average: $\\rho$ customers. Waiting: "
            f"$L_q = L - \\rho = {_show(Lq)}$.",
        ),
        seed=seed,
    )


def sir_threshold_exercise(seed: int) -> Exercise:
    """R0, the herd immunity threshold and whether an outbreak grows (SIR)."""
    rng = np.random.default_rng(seed)
    while True:
        beta = Fraction(int(rng.choice([1, 2, 3, 4, 5, 6])), int(rng.choice([2, 4, 5])))
        gamma = Fraction(1, int(rng.choice([2, 3, 4, 5, 10])))
        R0 = beta / gamma
        if 1 < R0 <= 12:
            break
    S0 = Fraction(int(rng.choice([1, 2, 3, 4, 9])), int(rng.choice([2, 4, 5, 10])))
    S0 = min(S0, Fraction(1))
    threshold = 1 - 1 / R0
    grows = "yes" if R0 * S0 > 1 else "no"
    assert _frac(mdl.sir_r0(float(beta), float(gamma))) == R0
    dI = mdl.sir(float(beta), float(gamma))(0.0, np.array([float(S0), 1e-3, 0.0]))[1]
    assert (dI > 0) == (grows == "yes")
    return Exercise(
        kind="sir_threshold_exercise",
        title="Thresholds of the SIR model",
        question="In the SIR model $S' = -\\beta S I$, $I' = \\beta S I - \\gamma I$, "
        f"$R' = \\gamma I$ (fractions of the population) let "
        f"$\\beta = {_show(beta)}$ and $\\gamma = {_show(gamma)}$ per day. Give the "
        "basic reproduction number $R_0$, the fraction of the population that "
        "must be immune so that an outbreak cannot grow (herd immunity "
        "threshold), and the susceptible fraction at which an epidemic peaks. "
        f"Does a small outbreak grow if a fraction $S(0) = {_show(S0)}$ is "
        "susceptible?",
        fields=(
            Field(
                "R0",
                "R₀",
                R0,
                mistakes=(
                    (gamma / beta, "R₀ = β/γ: infections per case over 1/γ days."),
                ),
            ),
            Field(
                "threshold",
                "herd immunity threshold",
                threshold,
                mistakes=(
                    (
                        1 / R0,
                        "1/R₀ is the susceptible fraction left; the immune "
                        "fraction is 1 − 1/R₀.",
                    ),
                ),
            ),
            Field("peak", "S at the peak of I", 1 / R0),
            Field("grows", "outbreak grows?", grows, "choice", options=("yes", "no")),
        ),
        steps=(
            f"$$R_0 = \\frac{{\\beta}}{{\\gamma}} = {_quo(beta, gamma)} = "
            f"{_ftex(R0)}.$$ One case infects $\\beta$ per day for an average of "
            "$1/\\gamma$ days.",
            "$I$ grows iff $\\beta S - \\gamma > 0$, i.e. $R_0 S > 1$. It cannot "
            f"grow once $S \\le 1/R_0 = {_show(1 / R0)}$, so $1 - 1/R_0 = "
            f"{_show(threshold)}$ must be immune.",
            f"$I' = 0$ when $S = 1/R_0 = {_show(1 / R0)}$: the epidemic peaks there "
            "and declines afterwards, although $S$ keeps falling (overshoot).",
            f"$R_0 S(0) = {_show(R0 * S0)} "
            + (
                "> 1$: the outbreak grows."
                if grows == "yes"
                else "\\le 1$: it dies out."
            ),
        ),
        seed=seed,
        data={"beta": beta, "gamma": gamma, "S0": S0},
    )


# --------------------------------------------------------------------------
# Chapter 14: Time integration II
# --------------------------------------------------------------------------


def lmm_order_exercise(seed: int) -> Exercise:
    """Order conditions of a linear multistep method."""
    rng = np.random.default_rng(seed)
    m = [ti.AB2, ti.AM1, ti.BDF2, ti.AM2][int(rng.integers(4))]
    C = m.order_conditions(4)
    k = m.steps

    def signed(coeffs, sym):
        parts = []
        for j, c in enumerate(coeffs):
            if c == 0:
                continue
            mag = "" if abs(c) == 1 else _ftex(abs(c))
            sign = "-" if c < 0 else "+"
            parts.append(f"{sign} {mag} {sym}_{{{f'n+{j}' if j else 'n'}}}")
        s = " ".join(parts)
        return s[2:] if s.startswith("+ ") else s

    terms, rhs = signed(m.alpha, "y"), signed(m.beta, "f")
    return Exercise(
        kind="lmm_order_exercise",
        title="Order conditions of a multistep method",
        question=f"The {k}-step method with coefficients $\\alpha = "
        f"({', '.join(_show(a) for a in m.alpha)})$ and $\\beta = "
        f"({', '.join(_show(b) for b in m.beta)})$ (index $j = 0, \\dots, {k}$) "
        f"reads $${terms} = h \\left({rhs}\\right).$$ Compute "
        "$$C_q = \\sum_j \\alpha_j \\frac{j^q}{q!} - "
        "\\sum_j \\beta_j \\frac{j^{q-1}}{(q-1)!}$$ for $q = 0, 1, 2, 3$ "
        "($C_0 = \\sum \\alpha_j$) and give the order (if all four vanish, "
        "compute $C_4$ too).",
        fields=(
            *(Field(f"C{q}", f"C{'₀₁₂₃'[q]}", C[q]) for q in range(4)),
            Field("order", "order p", Fraction(m.order)),
        ),
        steps=(
            "$$C_0 = \\sum_j \\alpha_j \\quad\\text{and}\\quad "
            "C_1 = \\sum_j j\\,\\alpha_j - \\sum_j \\beta_j$$ "
            "must vanish for consistency.",
            "$$C_2 = \\frac{1}{2} \\sum_j j^2 \\alpha_j - \\sum_j j\\,\\beta_j, \\quad "
            "C_3 = \\frac{1}{6} \\sum_j j^3 \\alpha_j - "
            "\\frac{1}{2} \\sum_j j^2 \\beta_j.$$ Here "
            f"$(C_0, C_1, C_2, C_3) = ({', '.join(_show(c) for c in C[:4])})$.",
            "The order is the largest $p$ with $C_0 = \\dots = C_p = 0$: "
            + (f"$C_4 = {_show(C[4])} \\ne 0$, so " if m.order == 3 else "")
            + f"$p = {m.order}$ ({m.name}). The local error is "
            "$C_{p+1}\\, h^{p+1}\\, y^{(p+1)}$.",
        ),
        seed=seed,
    )


def bdf2_step_exercise(seed: int) -> Exercise:
    """One BDF2 step for y' = lambda y."""
    rng = np.random.default_rng(seed)
    lam = Fraction(int(rng.choice([-1, -2, -3, -4])))
    h = Fraction(1, int(rng.choice([2, 4])))
    y0, y1 = (Fraction(int(v)) for v in rng.integers(1, 7, size=2))
    y2 = (Fraction(4, 3) * y1 - Fraction(1, 3) * y0) / (1 - Fraction(2, 3) * h * lam)
    return Exercise(
        kind="bdf2_step_exercise",
        title="One BDF2 step",
        question="BDF2 reads $$y_{n+2} - \\frac{4}{3} y_{n+1} + \\frac{1}{3} y_n = "
        "\\frac{2}{3}\\, h f(t_{n+2}, y_{n+2}).$$ "
        f"For $y' = {lam}\\,y$ with "
        f"$h = {_show(h)}$, $y_0 = {y0}$, $y_1 = {y1}$, compute $y_2$.",
        fields=(Field("y2", "y₂", y2),),
        steps=(
            f"$f(t, y) = {lam}\\,y$ is linear, so the implicit equation is linear: "
            "$$\\left(1 - \\frac{2}{3} h \\lambda\\right) y_2 = "
            "\\frac{4}{3} y_1 - \\frac{1}{3} y_0.$$",
            "The factor on the left is "
            f"$$1 - \\frac{{2}}{{3}} \\cdot {_ftex(h)} \\cdot ({lam}) = "
            f"{_ftex(1 - Fraction(2, 3) * h * lam)},$$ and the right side is "
            f"${_show(Fraction(4, 3) * y1 - Fraction(1, 3) * y0)}$.",
            f"$y_2 = {_show(y2)}$. For a nonlinear $f$ this is one Newton solve per "
            "step.",
        ),
        seed=seed,
    )


def amplification_exercise(seed: int) -> Exercise:
    """Amplification factors of explicit Euler, implicit Euler and trapezoid."""
    rng = np.random.default_rng(seed)
    z = Fraction(int(rng.choice([-1, -2, -3, -4, -6, -8])), int(rng.choice([1, 2])))
    ee, ie, tr = 1 + z, 1 / (1 - z), (1 + z / 2) / (1 - z / 2)
    return Exercise(
        kind="amplification_exercise",
        title="Amplification factors",
        question=f"For the test equation $y' = \\lambda y$ with $z = \\lambda h = "
        f"{_show(z)}$, compute the factor $R(z)$ by which one step multiplies "
        "$y$ for explicit Euler, implicit Euler and the trapezoidal rule.",
        fields=(
            Field("ee", "explicit Euler 1 + z", ee),
            Field("ie", "implicit Euler 1/(1 − z)", ie),
            Field("tr", "trapezoid (1 + z/2)/(1 − z/2)", tr),
        ),
        steps=(
            f"Explicit Euler: $R = 1 + z = {_show(ee)}$"
            + (" — $|R| > 1$: unstable." if abs(ee) > 1 else ", stable."),
            f"Implicit Euler: $$R = \\frac{{1}}{{1 - z}} = {_ftex(ie)}.$$ It lies in "
            "$(0, 1)$ for every $z < 0$.",
            f"Trapezoid: $$R = \\frac{{1 + z/2}}{{1 - z/2}} = {_ftex(tr)}.$$ "
            "Here $|R| < 1$ for every "
            "$z < 0$ (A-stable), but $R \\to -1$ as $z \\to -\\infty$: stiff "
            "components are not "
            "damped, they flip sign each step. Implicit Euler and Radau IIA "
            "damp them (L-stable).",
        ),
        seed=seed,
    )


def wave_cfl_exercise(seed: int) -> Exercise:
    """Largest stable leapfrog step for the wave equation in 1D and in d dimensions."""
    rng = np.random.default_rng(seed)
    c = int(rng.choice([1, 2, 3, 4]))
    N = int(rng.choice([n for n in (2, 4, 5, 8, 10, 16) if c * n <= 16]))
    d = int(rng.choice([2, 3]))
    T = int(rng.choice([1, 2, 3]))
    h = Fraction(1, N)
    dt1 = _frac(wv.wave_cfl_limit(c, float(h), 1))
    dtd2 = h * h / (c * c * d)  # = wave_cfl_limit(c, h, d)**2, kept exact
    K = (T * c * N) ** 2 * d  # (T / dt_d)^2, never a square for d = 2, 3
    steps_d = math.isqrt(K) + 1
    return Exercise(
        kind="wave_cfl_exercise",
        title="Time step of the leapfrog wave scheme",
        question="The wave equation $u_{tt} = c^2 \\Delta u$ with "
        f"$c = {c}$ is discretised by central differences in space (grid "
        f"spacing $h = {_show(h)}$ in every direction) and the leapfrog scheme "
        "$$u^{n+1} = 2u^n - u^{n-1} + c^2\\, \\delta t^2\\, \\Delta_h u^n$$ in time. "
        "(a) What is the largest stable $\\delta t$ in 1D? (b) On the same "
        f"spacing in {d} dimensions, give $\\delta t_{{\\max}}^2$ "
        "($\\delta t_{\\max}$ itself is irrational). (c) What is the smallest "
        f"number of stable steps that reaches $t = {T}$ in {d} dimensions?",
        fields=(
            Field(
                "dt1",
                "δt_max in 1D",
                dt1,
                mistakes=(
                    (
                        h * h / (2 * c * c),
                        "That is a heat-equation-type limit. For waves the "
                        "Courant number c δt / h is bounded: δt ≤ h / c.",
                    ),
                ),
            ),
            Field(
                "dtd2",
                f"δt_max² in {d}D",
                dtd2,
                mistakes=(
                    (
                        h * h / (c * c * d * d),
                        f"δt_max = h / (c √d): squaring gives d = {d}, not d².",
                    ),
                ),
            ),
            Field("n", f"steps to reach t = {T} in {d}D", Fraction(steps_d)),
        ),
        steps=(
            "A Fourier mode $e^{ikx}$ turns the scheme into "
            "$$g^2 - \\left(2 - 4\\sigma^2 \\sin^2\\frac{kh}{2}\\right) g + 1 = 0 "
            "\\quad\\text{with}\\quad \\sigma = \\frac{c\\,\\delta t}{h}.$$ "
            "Both roots lie on the unit circle iff "
            "$\\sigma^2 \\sin^2(kh/2) \\le 1$ for every $k$, i.e. $\\sigma \\le 1$.",
            f"In 1D: $$\\delta t_{{\\max}} = \\frac{{h}}{{c}} = {_quo(h, c)} = "
            f"{_ftex(dt1)}.$$",
            "In $d$ dimensions the largest eigenvalue of $-\\Delta_h$ grows to "
            "$4d/h^2$, so $$(c\\,\\delta t)^2 \\cdot \\frac{4d}{h^2} \\le 4.$$ "
            "Hence $$\\delta t_{\\max} = \\frac{h}{c\\sqrt{d}}, \\quad "
            "\\delta t_{\\max}^2 = \\frac{h^2}{c^2 d} = "
            f"\\frac{{{_show(h * h)}}}{{{c * c} \\cdot {d}}} = {_ftex(dtd2)}.$$",
            "Steps: $n \\ge t/\\delta t_{\\max}$, so "
            "$$n^2 \\ge \\frac{t^2}{\\delta t_{\\max}^2} = "
            f"{T}^2 \\cdot {_show(1 / dtd2)} = {K}.$$ "
            f"Since ${steps_d - 1}^2 = {(steps_d - 1) ** 2} < {K} \\le "
            f"{steps_d}^2 = {steps_d**2}$, the answer is $n = {steps_d}$.",
        ),
        seed=seed,
        data={"c": c, "h": h, "d": d, "T": T},
    )


# --------------------------------------------------------------------------
# Chapter 15: Conservation laws and finite volumes
# --------------------------------------------------------------------------


def upwind_step_exercise(seed: int) -> Exercise:
    """One upwind step for linear advection on five periodic cells."""
    rng = np.random.default_rng(seed)
    c = Fraction(int(rng.choice([1, 2, 3])), 4)
    u = [Fraction(int(v)) for v in rng.integers(0, 9, size=5)]
    new = [u[i] - c * (u[i] - u[i - 1]) for i in range(5)]
    return Exercise(
        kind="upwind_step_exercise",
        title="One upwind step",
        question="Linear advection $u_t + a u_x = 0$ with $a > 0$ on five periodic "
        f"cells with averages $u = ({', '.join(str(v) for v in u)})$. One upwind "
        f"step with CFL number $c = a\\,\\delta t/\\delta x = {_show(c)}$: compute "
        "$u_1, u_2, u_3$ (cells numbered 1 to 5) after the step and the new "
        "sum of all five cells.",
        fields=(
            Field("u1", "u₁", new[0]),
            Field("u2", "u₂", new[1]),
            Field("u3", "u₃", new[2]),
            Field("sum", "sum of all cells", sum(new)),
        ),
        steps=(
            "$$u_i \\leftarrow u_i - c\\,(u_i - u_{i-1}).$$ The flux through each "
            "face comes "
            "from the cell upwind of it (on the left for $a > 0$); cell 1's left "
            "neighbour is cell 5 (periodic).",
            f"$$u_1 = {u[0]} - {_ftex(c)} \\cdot ({u[0]} - {u[4]}) = "
            f"{_ftex(new[0])}, \\quad u_2 = {_ftex(new[1])}, \\quad "
            f"u_3 = {_ftex(new[2])}.$$",
            f"The sum stays {_show(sum(u))}: every flux leaves one cell and enters "
            "the next, the finite volume method conserves exactly.",
        ),
        seed=seed,
    )


def cfl_exercise(seed: int) -> Exercise:
    """Largest stable step for Burgers' equation."""
    rng = np.random.default_rng(seed)
    u = rng.integers(-6, 7, size=6).astype(float)
    if not u.any():
        u[0] = 2.0
    N = int(rng.choice([10, 20, 40, 50]))
    cfl = Fraction(int(rng.choice([1, 2])), 2)
    smax = float(np.max(np.abs(u)))
    dx = Fraction(1, N)
    dt = cl.cfl_dt(u, cl.burgers(), float(dx), float(cfl))
    return Exercise(
        kind="cfl_exercise",
        title="The CFL condition",
        question=f"Burgers' equation $u_t + (u^2/2)_x = 0$ on $[0, 1]$ with {N} "
        f"cells. The current cell averages contain the values "
        f"{', '.join(_show(_frac(v)) for v in u)} (and nothing larger in "
        f"magnitude). What is the largest wave speed, and the time step for "
        f"CFL number {_show(cfl)}?",
        fields=(
            Field("s", "max |f′(u)|", _frac(smax)),
            Field("dt", "δt", _frac(dt)),
        ),
        steps=(
            f"The wave speed is $f'(u) = u$, so the largest is $\\max |u| = {smax:g}$.",
            "$$\\delta t = \\mathrm{CFL} \\cdot \\frac{\\delta x}{\\max |f'(u)|} = "
            f"{_ftex(cfl)} \\cdot \\frac{{{_show(dx)}}}{{{smax:g}}} "
            f"= {_ftex(_frac(dt))}.$$ No wave may cross more than a fraction "
            f"{_show(cfl)} of a cell per step. The step changes as the solution does.",
        ),
        seed=seed,
    )


def burgers_riemann_exercise(seed: int) -> Exercise:
    """Shock or rarefaction for a Burgers Riemann problem."""
    rng = np.random.default_rng(seed)
    uL, uR = (int(v) for v in rng.choice([-2, -1, 0, 1, 2, 3], size=2, replace=False))
    xi = Fraction(int(rng.integers(-4, 7)), 2)
    shock = uL > uR
    speed = Fraction(uL + uR, 2) if shock else Fraction(uL)
    if shock and xi == speed:  # u has no value on the shock itself
        xi += Fraction(1, 2)
    value = float(cl.burgers_riemann(uL, uR, np.array([float(xi)]), 1.0)[0])
    return Exercise(
        kind="burgers_riemann_exercise",
        title="Riemann problem for Burgers' equation",
        question=f"Burgers' equation with $u(x, 0) = {uL}$ for $x < 0$ and "
        f"${uR}$ for $x > 0$. Is the solution a shock (answer 1) or a "
        "rarefaction (answer 0)? Give the shock speed (for a rarefaction: the "
        f"speed of the left edge of the fan) and the value $u(x, t)$ at "
        f"$x/t = {_show(xi)}$.",
        fields=(
            Field("shock", "shock (1) or rarefaction (0)", Fraction(int(shock))),
            Field("speed", "shock speed / left fan edge", speed),
            Field("value", f"u at x/t = {_show(xi)}", _frac(value)),
        ),
        steps=(
            f"Characteristics move with speed $u$: left ${uL}$, right ${uR}$. "
            + (
                "The left ones are faster and collide: a shock."
                if shock
                else "The left ones are slower and spread apart: a rarefaction fan."
            ),
            (
                "Rankine–Hugoniot: $$s = \\frac{f(u_L) - f(u_R)}{u_L - u_R} = "
                f"\\frac{{u_L + u_R}}{{2}} = {_ftex(speed)}.$$"
                if shock
                else f"In the fan $u = x/t$ for ${uL} \\le x/t \\le {uR}$; its left "
                f"edge moves with speed ${uL}$."
            ),
            f"At $x/t = {_show(xi)}$: $u = {_show(_frac(value))}$.",
        ),
        seed=seed,
    )


def shallow_water_speeds_exercise(seed: int) -> Exercise:
    """Characteristic speeds u ± √(gh) of a shallow water state."""
    rng = np.random.default_rng(seed)
    g = 10
    while True:
        k = int(rng.integers(1, 7))
        u = int(rng.integers(-6, 7))
        if abs(u) != k:
            break
    h = Fraction(k * k, g)  # depth with sqrt(g h) = k
    hu = h * u
    lam = sy.shallow_water(float(g)).eigen(np.array([[float(h)], [float(hu)]]))
    slow, fast = (_frac(v) for v in lam[:, 0])
    regime = "subcritical" if abs(u) < k else "supercritical"
    return Exercise(
        kind="shallow_water_speeds_exercise",
        title="Wave speeds of shallow water",
        question="The shallow water equations are $$h_t + (hu)_x = 0, \\qquad "
        "(hu)_t + \\left(hu^2 + \\frac{1}{2}\\, g h^2\\right)_x = 0$$ "
        "with $g = 10$. A cell holds "
        f"the conserved state $h = {float(h):g}$, $hu = {float(hu):g}$. Give "
        "the velocity $u$, the gravity wave speed $c = \\sqrt{gh}$, the two "
        "characteristic speeds with their signs (the smaller number first) and "
        "whether the flow is subcritical or supercritical.",
        fields=(
            Field(
                "u",
                "u",
                Fraction(u),
                mistakes=(
                    (hu, "u is the discharge divided by the depth: u = hu / h."),
                ),
            ),
            Field(
                "c",
                "c = √(gh)",
                Fraction(k),
                mistakes=((Fraction(k * k), "c is the square root of g h."),),
            ),
            Field("slow", "smaller speed λ₁", slow),
            Field("fast", "larger speed λ₂", fast),
            Field(
                "regime",
                "regime",
                regime,
                "choice",
                options=("subcritical", "supercritical"),
            ),
        ),
        steps=(
            f"$$u = \\frac{{hu}}{{h}} = \\frac{{{float(hu):g}}}{{{float(h):g}}} = "
            f"{u}, \\qquad c = \\sqrt{{g h}} = \\sqrt{{{g} \\cdot {float(h):g}}} = "
            f"\\sqrt{{{k * k}}} = {k}.$$",
            "In the variables $(h, m = hu)$ the flux is $(m, m^2/h + g h^2/2)$, with "
            "the Jacobian "
            "$$\\begin{pmatrix} 0 & 1 \\\\ gh - u^2 & 2u \\end{pmatrix}.$$ "
            "Its eigenvalues solve "
            "$\\lambda^2 - 2u\\lambda + u^2 - g h = 0$, so $\\lambda = u \\mp c$.",
            f"$\\lambda_1 = {u} - {k} = {_show(slow)}$, "
            f"$\\lambda_2 = {u} + {k} = {_show(fast)}$.",
            f"$|u| {'<' if regime == 'subcritical' else '>'} c$ (Froude number "
            f"$|u|/c = {_show(Fraction(abs(u), k))}$): {regime}. "
            + (
                "The water is at rest: one wave runs to the left, one to the right."
                if u == 0
                else "One wave runs upstream, one downstream."
                if regime == "subcritical"
                else "Both waves run downstream; no information travels upstream."
            ),
        ),
        seed=seed,
        data={"g": g, "h": h, "hu": hu},
    )


# --------------------------------------------------------------------------
# Chapter 16: Finite elements
# --------------------------------------------------------------------------


def local_stiffness_exercise(seed: int) -> Exercise:
    """The P1 stiffness matrix of one triangle."""
    rng = np.random.default_rng(seed)
    a, c = (int(v) for v in rng.integers(1, 5, size=2))
    b = int(rng.integers(0, a + 1))
    V = np.array([[0.0, 0.0], [float(a), 0.0], [float(b), float(c)]])
    K = fem.p1_local_stiffness(V)
    area = Fraction(a * c, 2)
    k = [_frac(K[0, j]) for j in range(3)]
    return Exercise(
        kind="local_stiffness_exercise",
        title="Stiffness matrix of one triangle",
        question=f"P1 elements on the triangle with vertices $P_1 = (0, 0)$, "
        f"$P_2 = ({a}, 0)$, $P_3 = ({b}, {c})$. Compute its area and the first "
        "row of its local stiffness matrix "
        "$$K_{1j} = \\int_T\\, \\nabla\\lambda_1 \\cdot \\nabla\\lambda_j\\,dx, \\quad "
        "j = 1, 2, 3.$$",
        fields=(
            Field("area", "area |T|", area),
            Field(
                "k11",
                "K₁₁",
                k[0],
                mistakes=(
                    (2 * k[0], "∇λ = (b, c)/(2|T|), so K = (bᵢbⱼ + cᵢcⱼ)/(4|T|)."),
                ),
            ),
            Field(
                "k12", "K₁₂", k[1], mistakes=((2 * k[1], "The factor is 1/(4|T|)."),)
            ),
            Field(
                "k13",
                "K₁₃",
                k[2],
                mistakes=(
                    (-k[2], "Check the signs of cᵢ = x_(i+2) − x_(i+1); b₃ = 0 here."),
                ),
            ),
        ),
        steps=(
            "$$|T| = \\frac{1}{2}\\, |\\det(P_2 - P_1,\\, P_3 - P_1)| = "
            f"\\frac{{1}}{{2}} \\cdot {a} \\cdot {c} = {_ftex(area)}.$$",
            "With $b_i = y_{i+1} - y_{i+2}$ and $c_i = x_{i+2} - x_{i+1}$: "
            f"$$\\begin{{aligned}} b &= (0 - {c},\\; {c} - 0,\\; 0 - 0) = "
            f"({-c}, {c}, 0), \\\\ c &= ({b} - {a},\\; 0 - {b},\\; {a} - 0) = "
            f"({b - a}, {-b}, {a}). \\end{{aligned}}$$",
            "$$K_{ij} = \\frac{b_i b_j + c_i c_j}{4\\,|T|},$$ so "
            f"$K_{{11}} = {_show(k[0])}$, $K_{{12}} = {_show(k[1])}$, "
            f"$K_{{13}} = {_show(k[2])}$.",
            f"Check: the row sums to {_show(sum(k))} (constants have no gradient). "
            "An off-diagonal entry is $-\\tfrac{1}{2} \\cot\\theta$ with the "
            "opposite angle $\\theta$, so it is "
            "positive exactly when that angle is obtuse.",
        ),
        seed=seed,
    )


def assemble_1d_exercise(seed: int) -> Exercise:
    """Assemble the 1D stiffness matrix and load vector on three elements."""
    rng = np.random.default_rng(seed)
    N = int(rng.choice([4, 5, 6, 8]))
    while True:
        k1, k2 = (int(v) for v in rng.integers(1, N - 1, size=2))
        if k1 + k2 < N:
            break
    h = [Fraction(k1, N), Fraction(k2, N), Fraction(N - k1 - k2, N)]
    x = np.array([0.0, float(h[0]), float(h[0] + h[1]), 1.0])
    K, _ = fem.fem_matrices_1d(x)
    F = fem.load_vector_1d(x, lambda t: 1.0 + 0 * t)
    Kd = K.to_dense()
    k11, k12, k22 = _frac(Kd[1, 1]), _frac(Kd[1, 2]), _frac(Kd[2, 2])
    f1, f2 = _frac(F[1]), _frac(F[2])
    return Exercise(
        kind="assemble_1d_exercise",
        title="Assembly in 1D",
        question="Solve $-u'' = 1$ on $[0, 1]$ with $u(0) = u(1) = 0$ by P1 "
        f"elements on the nodes $0, {_show(h[0])}, {_show(h[0] + h[1])}, 1$ "
        f"(element lengths {', '.join(_show(v) for v in h)}). Assemble the "
        "2 × 2 stiffness matrix of the two interior nodes and the load vector.",
        fields=(
            Field(
                "k11",
                "K₁₁",
                k11,
                mistakes=((2 / h[0], "Each element adds 1/h_k: K₁₁ = 1/h₁ + 1/h₂."),),
            ),
            Field("k12", "K₁₂", k12, mistakes=((-k12, "Off-diagonals are −1/h."),)),
            Field("k22", "K₂₂", k22),
            Field(
                "f1",
                "F₁",
                f1,
                mistakes=((h[0], "The hat of node 1 lives on two elements."),),
            ),
            Field("f2", "F₂", f2),
        ),
        steps=(
            "Element $k$ of length $h_k$ adds "
            "$$\\frac{1}{h_k} \\begin{pmatrix} 1 & -1 \\\\ -1 & 1 \\end{pmatrix}$$ "
            "to the rows and columns of its two nodes; "
            "the boundary rows are dropped ($u = 0$ there).",
            "$$K_{11} = \\frac{1}{h_1} + \\frac{1}{h_2} = "
            f"{_ftex(k11)}, \\quad K_{{12}} = -\\frac{{1}}{{h_2}} = {_ftex(k12)}, "
            "\\quad K_{22} = \\frac{1}{h_2} + \\frac{1}{h_3} = "
            f"{_ftex(k22)}.$$",
            "For $f = 1$ the load is the area of the hat, "
            "$$F_i = \\int\\, \\varphi_i\\,dx = "
            "\\frac{h_{\\text{left}} + h_{\\text{right}}}{2},$$ "
            f"so $F_1 = {_show(f1)}$, $F_2 = {_show(f2)}$.",
            "On a uniform mesh these rows are $(-1, 2, -1)/h$: finite differences "
            "times $h$. "
            + (
                "This mesh is uniform, so that is what you see here, and the "
                "nodal values of the solution are exact."
                if h[0] == h[1] == h[2]
                else "On this mesh they are not, but the nodal values of the "
                "solution are still exact."
            ),
        ),
        seed=seed,
    )


def mesh_count_exercise(seed: int) -> Exercise:
    """Nodes, triangles and unknowns of a refined square mesh."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 9))
    r = int(rng.integers(1, 3))
    m = fem.square_mesh(n)
    for _ in range(r):
        m = fem.refine_uniform(m)
    nodes, tris, dofs = m.n_nodes, m.n_triangles, len(m.free)
    side = n * 2**r
    return Exercise(
        kind="mesh_count_exercise",
        title="Counting a mesh",
        question=f"The unit square is split into {n} × {n} squares, each cut into "
        f"two triangles along a diagonal. The mesh is refined uniformly "
        f"{'twice' if r == 2 else 'once'} (every triangle into four by its edge "
        "midpoints). How many nodes and triangles does it have, and how many "
        "unknowns for the Poisson problem with zero boundary values?",
        fields=(
            Field(
                "nodes",
                "nodes",
                Fraction(nodes),
                mistakes=(
                    (Fraction(side * side), "A row of k cells has k + 1 nodes."),
                ),
            ),
            Field(
                "tris",
                "triangles",
                Fraction(tris),
                mistakes=(
                    (Fraction(side * side), "Every square holds two triangles."),
                ),
            ),
            Field(
                "dofs",
                "unknowns",
                Fraction(dofs),
                mistakes=((Fraction(nodes), "Boundary nodes are not unknowns."),),
            ),
        ),
        steps=(
            f"Each refinement halves h, so the mesh is the {side} × {side} "
            "square mesh.",
            f"Nodes: ({side} + 1)² = {nodes}; triangles: 2 · {side}² = {tris} "
            f"(= 2 · {n}² · 4{'¹²³'[r - 1]}).",
            f"Unknowns: the interior nodes, ({side} − 1)² = {dofs}. The stiffness "
            "matrix has at most 7 non-zeros per row (a node and its six "
            "neighbours), so it is very sparse.",
        ),
        seed=seed,
    )


_P2_NODES = ("v₀", "v₁", "v₂", "e₀", "e₁", "e₂")


def _p2_stiffness_exact(a: int, b: int, part: str = "xy") -> list[list[Fraction]]:
    """Exact P2 stiffness matrix of the triangle (0, 0), (a, 0), (0, b).

    part "x" or "y" keeps only the products of x- or y-derivatives.

    grad N = sum_i C_i(lambda) grad lambda_i with linear forms C_i; then
    integral (alpha . lambda)(beta . lambda) = |T| / 12 * alpha^T (I + 1 1^T) beta.
    """
    grads = [
        (Fraction(-1, a), Fraction(-1, b)),
        (Fraction(1, a), Fraction(0)),
        (Fraction(0), Fraction(1, b)),
    ]
    use = ("x" in part, "y" in part)
    G = [[sum(gi[m] * gj[m] for m in (0, 1) if use[m]) for gj in grads] for gi in grads]
    area = Fraction(a * b, 2)
    zero = (0, 0, 0)
    C: list[list[tuple[int, ...]]] = []
    for i in range(3):  # vertex: lambda_i (2 lambda_i - 1)
        row = [zero] * 3
        row[i] = tuple(4 * (k == i) - 1 for k in range(3))
        C.append(row)
    for k in range(3):  # edge midpoint opposite v_k: 4 lambda_i lambda_j
        i, j = (k + 1) % 3, (k + 2) % 3
        row = [zero] * 3
        row[i] = tuple(4 * (m == j) for m in range(3))
        row[j] = tuple(4 * (m == i) for m in range(3))
        C.append(row)

    def integral(al: tuple[int, ...], be: tuple[int, ...]) -> Fraction:
        return (
            area
            / 12
            * (sum(x * y for x, y in zip(al, be, strict=True)) + sum(al) * sum(be))
        )

    return [
        [
            sum(
                (
                    G[i][j] * integral(C[p][i], C[q][j])
                    for i in range(3)
                    for j in range(3)
                ),
                Fraction(0),
            )
            for q in range(6)
        ]
        for p in range(6)
    ]


def p2_stiffness_exercise(seed: int) -> Exercise:
    """Entries of the quadratic (P2) stiffness matrix of a right triangle."""
    rng = np.random.default_rng(seed)
    a, b = (int(v) for v in rng.choice([1, 1, 2, 3], size=2))
    K = _p2_stiffness_exact(a, b)
    lib = fem_p2.p2_local_stiffness(np.array([[0.0, 0.0], [a, 0.0], [0.0, b]]))
    assert np.allclose(lib, np.array(K, dtype=float))
    v = int(rng.integers(0, 3))
    e = int(rng.integers(3, 6))
    while True:
        p, q = (int(x) for x in rng.choice(6, size=2, replace=False))
        if K[p][q] != 0 or rng.random() < 0.2:
            break
    names = _P2_NODES
    tex = ("v_0", "v_1", "v_2", "e_0", "e_1", "e_2")
    Kx, Ky = _p2_stiffness_exact(1, 1, "x"), _p2_stiffness_exact(1, 1, "y")
    sx, sy_ = Fraction(b, a), Fraction(a, b)

    def split(i: int, j: int) -> str:
        return (
            f"K({tex[i]}, {tex[j]}) &= {_ftex(sx)} \\cdot {_ftex_par(Kx[i][j])} + "
            f"{_ftex(sy_)} \\cdot {_ftex_par(Ky[i][j])} = {_ftex(K[i][j])}"
        )

    grad2 = (Fraction(1, a * a) if v != 2 else 0) + (
        Fraction(1, b * b) if v != 1 else 0
    )
    shape = (
        "the reference triangle"
        if a == b == 1
        else ("an isosceles right triangle" if a == b else "a right triangle")
    )
    return Exercise(
        kind="p2_stiffness_exercise",
        title="P2 stiffness entries",
        question=f"Quadratic (P2) elements on {shape} with vertices "
        f"$v_0 = (0, 0)$, $v_1 = ({a}, 0)$, $v_2 = (0, {b})$ and the edge "
        "midpoints $e_k$ opposite $v_k$ ($e_0$ halfway between $v_1$ and $v_2$, "
        "and so on). The basis functions are $\\lambda_i(2\\lambda_i - 1)$ at "
        "the vertices and $4\\lambda_i\\lambda_j$ at the midpoints. Compute the "
        "entries $$K_{pq} = \\int_T\\, \\nabla N_p \\cdot \\nabla N_q\\,dx$$ for "
        f"$(p, q) = ({tex[v]}, {tex[v]})$, $({tex[e]}, {tex[e]})$ and "
        f"$({tex[p]}, {tex[q]})$.",
        fields=(
            Field(f"k{v}{v}", f"K({names[v]}, {names[v]})", K[v][v]),
            Field(f"k{e}{e}", f"K({names[e]}, {names[e]})", K[e][e]),
            Field("kpq", f"K({names[p]}, {names[q]})", K[p][q]),
        ),
        steps=(
            "Barycentric gradients: "
            f"$$\\nabla\\lambda_1 = ({_show(Fraction(1, a))}, 0), \\quad "
            f"\\nabla\\lambda_2 = (0, {_show(Fraction(1, b))}), \\quad "
            "\\nabla\\lambda_0 = -\\nabla\\lambda_1 - \\nabla\\lambda_2.$$ "
            f"The area is $|T| = {_show(Fraction(a * b, 2))}$.",
            "Gradients of the basis: $$\\begin{aligned} "
            "\\nabla(\\lambda_i(2\\lambda_i - 1)) &= "
            "(4\\lambda_i - 1)\\, \\nabla\\lambda_i, \\\\ "
            "\\nabla(4\\lambda_i\\lambda_j) &= 4\\lambda_j\\, \\nabla\\lambda_i + "
            "4\\lambda_i\\, \\nabla\\lambda_j. \\end{aligned}$$ "
            "Each is linear, so the integrand is quadratic; integrate with "
            "$$\\int_T\\, \\lambda_i\\lambda_j\\,dx = "
            "\\frac{|T|\\,(1 + \\delta_{ij})}{12}, \\qquad "
            "\\int_T\\, \\lambda_i\\,dx = \\frac{|T|}{3}.$$",
            f"$$K({tex[v]}, {tex[v]}) = |\\nabla\\lambda_{v}|^2\\, "
            f"\\int_T\\, (4\\lambda_{v} - 1)^2\\,dx = {_ftex(grad2)} \\cdot |T| = "
            f"{_ftex(K[v][v])},$$ since "
            "$$\\int_T\\, (4\\lambda - 1)^2\\,dx = |T| \\left("
            "16 \\cdot \\frac{2}{12} - \\frac{8}{3} + 1\\right) = |T|.$$",
            "Shortcut: stretching the reference triangle by $a$ in $x$ and $b$ in "
            "$y$ gives $$K = \\frac{b}{a}\\, K_\\xi + \\frac{a}{b}\\, K_\\eta,$$ "
            "where $K_\\xi$ and $K_\\eta$ hold the "
            "$x$- and $y$-derivative products on the reference triangle: "
            f"$$\\begin{{aligned}} {split(e, e)}, \\\\[9pt] "
            f"{split(p, q)}. \\end{{aligned}}$$",
            "Checks: every row sums to 0 (constants have no gradient), a vertex "
            "never couples to the midpoint opposite it, and the right angle at $v_0$ "
            "decouples $v_1$ from $v_2$."
            + (
                " For legs of equal length the matrix is that of the reference "
                "triangle (in 2D it does not change when the element is scaled): "
                "$$\\frac{1}{6} \\begin{pmatrix} 6 & 1 & 1 & 0 & -4 & -4 \\\\ "
                "1 & 3 & 0 & 0 & 0 & -4 \\\\ 1 & 0 & 3 & 0 & -4 & 0 \\\\ "
                "0 & 0 & 0 & 16 & -8 & -8 \\\\ -4 & 0 & -4 & -8 & 16 & 0 \\\\ "
                "-4 & -4 & 0 & -8 & 0 & 16 \\end{pmatrix}.$$"
                if a == b
                else ""
            ),
        ),
        seed=seed,
        data={"a": a, "b": b, "pairs": ((v, v), (e, e), (p, q))},
    )


# --------------------------------------------------------------------------
# Chapter 17: Incompressible flow and turbulence
# --------------------------------------------------------------------------


def _grid_tex(a: np.ndarray) -> str:
    """Rows of a small array from the top (largest y) down, as a LaTeX matrix."""
    return _tex_mat([[_frac(x) for x in row] for row in a[::-1]])


def discrete_divergence_exercise(seed: int) -> Exercise:
    """Divergence of two cells of a 2 x 2 MAC grid."""
    rng = np.random.default_rng(seed)
    u = rng.integers(-3, 4, size=(2, 3)).astype(float)
    v = rng.integers(-3, 4, size=(3, 2)).astype(float)
    div = fl.divergence(u, v)
    cells = [(0, 0), (1, 1)] if seed % 2 == 0 else [(0, 1), (1, 0)]
    names = {(0, 0): "bottom left", (0, 1): "bottom right", (1, 0): "top left",
             (1, 1): "top right"}  # fmt: skip
    fields = []
    steps = []
    for j, i in cells:
        d = float(div[j, i])
        flux = u[j, i + 1] - u[j, i] + v[j + 1, i] - v[j, i]
        fields.append(
            Field(
                f"d{j}{i}",
                f"div u in the {names[(j, i)]} cell",
                _frac(d),
                mistakes=(
                    (_frac(flux), "Divide the net outflow by h = 1/2, i.e. times 2."),
                    (
                        _frac((u[j, i + 1] - u[j, i] - v[j + 1, i] + v[j, i]) * 2),
                        "Outflow through the top face is +v_top, inflow through "
                        "the bottom face is v_bottom: v_top − v_bottom.",
                    ),
                ),
            )
        )
        steps.append(
            f"{names[(j, i)].capitalize()} cell: east ${_show(_frac(u[j, i + 1]))}$, "
            f"west ${_show(_frac(u[j, i]))}$, north ${_show(_frac(v[j + 1, i]))}$, "
            f"south ${_show(_frac(v[j, i]))}$. The net outflow is "
            f"$$({_show(_frac(u[j, i + 1]))} - {_par(_frac(u[j, i]))}) + "
            f"({_show(_frac(v[j + 1, i]))} - {_par(_frac(v[j, i]))}) = "
            f"{_show(_frac(flux))};$$ divided by $h = 1/2$: ${_show(_frac(d))}$."
        )
    steps.append(
        "A non-zero divergence means the cell gains or loses fluid. In a closed "
        "box (no flow through the walls) the projection step chooses the "
        "pressure that makes every cell's value zero."
    )
    return Exercise(
        kind="discrete_divergence_exercise",
        title="Discrete divergence on a staggered grid",
        question="The unit square is split into 2 × 2 cells ($h = 1/2$). On the "
        "staggered (MAC) grid, $u$ lives on the vertical faces (3 per row) and "
        "$v$ on the horizontal faces (2 per row). From the top row down, "
        f"$$u = {_grid_tex(u)}, \\qquad v = {_grid_tex(v)},$$ each row listed from "
        "left to right. Compute the discrete divergence "
        "$$\\frac{u_e - u_w + v_n - v_s}{h}$$ of the two cells below.",
        fields=tuple(fields),
        steps=tuple(steps),
        seed=seed,
        data={"u": u, "v": v, "cells": tuple(cells)},
    )


def projection_dt_exercise(seed: int) -> Exercise:
    """Time step of the explicit projection method: diffusion and CFL limits."""
    rng = np.random.default_rng(seed)
    Re = int(rng.choice([10, 20, 50, 100, 400]))
    N = int(rng.choice([5, 8, 10, 20]))
    umax = Fraction(int(rng.integers(1, 9)), 2)
    vmax = Fraction(int(rng.integers(1, 9)), 2)
    tau = Fraction(int(rng.choice([1, 2])), 2)
    h = Fraction(1, N)
    diff = Re * h * h / 4
    conv = min(h / umax, h / vmax)
    dt = fl.stable_dt(Re, float(umax), float(vmax), float(h), float(tau))
    return Exercise(
        kind="projection_dt_exercise",
        title="The time step of the projection method",
        question=f"A cavity flow at $Re = {Re}$ on {N} × {N} cells ($h = "
        f"{_show(h)}$) currently has $|u|_{{\\max}} = {_show(umax)}$ and "
        f"$|v|_{{\\max}} = {_show(vmax)}$. Give the diffusion limit, the "
        f"convective (CFL) limit and the time step with safety factor "
        f"$\\tau = {_show(tau)}$.",
        fields=(
            Field(
                "diff",
                "diffusion limit Re h² / 4",
                diff,
                mistakes=(
                    (
                        h * h / (4 * Re),
                        "The viscosity is 1/Re, so the limit h²/(4ν) is Re h²/4: "
                        "higher Re allows larger steps.",
                    ),
                    (h * h / 4, "The viscosity 1/Re enters: Re h²/4."),
                ),
            ),
            Field(
                "conv",
                "CFL limit min(h/|u|ₘₐₓ, h/|v|ₘₐₓ)",
                conv,
                mistakes=((max(h / umax, h / vmax), "Take the smaller of the two."),),
            ),
            Field(
                "dt",
                "δt",
                _frac(dt),
                mistakes=((min(diff, conv), "Multiply by the safety factor τ."),),
            ),
        ),
        steps=(
            "Explicit diffusion with viscosity $\\nu = 1/Re$ needs "
            "$$\\delta t \\le \\frac{h^2}{4\\nu} = \\frac{Re\\, h^2}{4} = "
            f"{Re} \\cdot \\frac{{{_show(h * h)}}}{{4}} = {_ftex(diff)}$$ "
            "(the chapter 2.1 limit of the 5-point Laplacian).",
            f"Convection: $$\\frac{{h}}{{|u|_{{\\max}}}} = {_ftex(h / umax)}, \\qquad "
            f"\\frac{{h}}{{|v|_{{\\max}}}} = {_ftex(h / vmax)},$$ "
            "so no particle crosses a cell if "
            f"$\\delta t \\le {_show(conv)}$.",
            f"$$\\delta t = \\tau \\cdot \\min\\left({_ftex(diff)},\\, "
            f"{_ftex(conv)}\\right) = {_ftex(_frac(dt))}.$$ "
            + (
                "Diffusion decides here: at low $Re$ the viscous limit is the "
                "strict one."
                if diff < conv
                else "Both limits are equal here."
                if diff == conv
                else "Convection decides here, as it does at high $Re$."
            ),
        ),
        seed=seed,
        data={"Re": Re, "N": N, "tau": tau},
    )


def pressure_correction_exercise(seed: int) -> Exercise:
    """The projection on one face: u = F - dt (p_E - p_W) / h."""
    rng = np.random.default_rng(seed)
    N = int(rng.choice([4, 5, 8, 10]))
    dt = Fraction(1, int(rng.choice([10, 20, 50, 100])))
    F = Fraction(int(rng.integers(-6, 7)), 4)
    pW, pE = (Fraction(int(x), 2) for x in rng.integers(-8, 9, size=2))
    if pW == pE:
        pE += 1
    h = Fraction(1, N)
    grad = (pE - pW) / h
    p = np.full((N, N), float(pW))  # N x N cells, so mac_gradient uses h = 1/N
    p[:, 1:] = float(pE)
    u_new = float(F) - float(dt) * float(fl.mac_gradient(p)[0][0, 0])
    return Exercise(
        kind="pressure_correction_exercise",
        title="Projecting one face velocity",
        question=f"On a MAC grid with $h = {_show(h)}$ the tentative velocity on "
        f"the face between two cells is $F = {_show(F)}$. The pressure solve "
        f"gave $p_W = {_show(pW)}$ in the left and $p_E = {_show(pE)}$ in the "
        f"right cell. With $\\delta t = {_show(dt)}$, compute the pressure "
        "gradient on the face and the projected velocity "
        "$$u = F - \\delta t\\, \\frac{\\partial p}{\\partial x}.$$",
        fields=(
            Field(
                "grad",
                "∂p/∂x on the face",
                grad,
                mistakes=((pE - pW, "Divide the difference by h."),),
            ),
            Field(
                "u",
                "projected u",
                _frac(u_new),
                mistakes=(
                    (
                        F + dt * grad,
                        "The fluid is pushed from high to low pressure: "
                        "subtract δt ∂p/∂x.",
                    ),
                ),
            ),
        ),
        steps=(
            "The face lies exactly between the two pressure points, a distance $h$ "
            "apart: $$\\frac{\\partial p}{\\partial x} \\approx "
            "\\frac{p_E - p_W}{h} = "
            f"\\left({_ftex(pE)} - {_ftex_par(pW)}\\right) \\cdot {N} = "
            f"{_ftex(grad)}.$$ No interpolation is needed; that is the point of "
            "the staggered grid.",
            "$$u = F - \\delta t\\, \\frac{\\partial p}{\\partial x} = "
            f"{_ftex(F)} - {_ftex(dt)} \\cdot {_ftex_par(grad)} = "
            f"{_ftex(_frac(u_new))}.$$ Pressure pushes from high to low.",
        ),
        seed=seed,
        data={"N": N, "dt": dt, "F": F, "pW": pW, "pE": pE},
    )


def lbm_units_exercise(seed: int) -> Exercise:
    """Lattice units of a lattice Boltzmann cavity: viscosity, relaxation
    time and steps per convective time."""
    rng = np.random.default_rng(seed)
    while True:  # redraw until every answer is a small fraction
        N = int(rng.choice([10, 16, 20, 32, 64, 128]))
        U = Fraction(1, int(rng.choice([5, 10, 20])))
        Re = int(rng.choice([10, 50, 100, 400, 1000]))
        nu = U * N / Re
        tau = 3 * nu + Fraction(1, 2)
        if tau.denominator <= 1000 and nu.denominator <= 1000:
            break
    assert _frac(lbm.cavity_tau(Re, N, float(U))) == tau
    steps = N / U
    stable = "yes" if tau >= Fraction(lbm.TAU_MIN).limit_denominator(1000) else "no"
    return Exercise(
        kind="lbm_units_exercise",
        title="Lattice units of a lattice Boltzmann run",
        question=f"A lid-driven cavity at $Re = {Re}$ is simulated with D2Q9 "
        f"lattice Boltzmann on {N} × {N} nodes, with lid speed $U = {_show(U)}$ in "
        "lattice units. Give the kinematic viscosity $\\nu$ in lattice units "
        "($Re = U N / \\nu$), the BGK relaxation time $\\tau$, and the number of "
        f"steps per convective time $N/U$. Is $\\tau$ at least the stability margin "
        f"{lbm.TAU_MIN} that `lbm_cavity` demands?",
        fields=(
            Field(
                "nu",
                "ν",
                nu,
                mistakes=(
                    (
                        Fraction(N, Re),
                        "The length scale is N and the velocity "
                        "U: ν = U N / Re, not N / Re.",
                    ),
                ),
            ),  # fmt: skip
            Field(
                "tau",
                "τ",
                tau,
                mistakes=(
                    (
                        nu + Fraction(1, 2),
                        "ν = c_s² (τ − 1/2) with c_s² = 1/3, so τ = 3ν + 1/2.",
                    ),
                    (3 * nu, "Do not forget the 1/2: τ = 3ν + 1/2."),
                ),
            ),  # fmt: skip
            Field(
                "steps",
                "steps per convective time",
                steps,
                mistakes=(
                    (N * U, "A particle at speed U crosses N cells in N / U steps."),
                ),
            ),  # fmt: skip
            Field("stable", "τ ≥ margin?", stable, "choice", options=("yes", "no")),
        ),
        steps=(
            "The viscosity is $$\\nu = \\frac{U N}{Re} = "
            f"\\frac{{{_pr(U)} \\cdot {N}}}{{{Re}}} = {_ftex(nu)}.$$",
            "Chapman–Enskog gives $$\\nu = \\frac{\\tau - 1/2}{3}, "
            "\\quad\\text{so}\\quad \\tau = 3\\nu + \\frac{1}{2} = "
            f"{_ftex(tau)}.$$",
            f"One convective time $L/U$ is $N/U = {_show(steps)}$ steps: particles "
            "move one cell per step, which is why a small $U$ (small Mach number) "
            "costs many steps.",
            f"$\\tau = {float(tau):.4f}$ "
            + ("is above" if stable == "yes" else "is below")
            + f" {lbm.TAU_MIN}: "
            + (
                "`lbm_cavity` accepts the run. The margin is a check, not a "
                "guarantee: at high $Re$ on a coarse grid BGK can still blow up."
                if stable == "yes"
                else "`lbm_cavity` refuses the run, because BGK loses stability as "
                "$\\tau \\to 1/2$. Refine the grid (larger $N$ raises $\\nu$ and "
                "$\\tau$)."
            ),
        ),  # fmt: skip
        seed=seed,
        data={"N": N, "U": U, "Re": Re},
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    13: {
        "what kind of equilibrium?": equilibrium_type_exercise,
        "an M/M/1 queue": mm1_metrics_exercise,
        "thresholds of the SIR model": sir_threshold_exercise,
    },
    14: {
        "order conditions of a multistep method": lmm_order_exercise,
        "one BDF2 step": bdf2_step_exercise,
        "amplification factors": amplification_exercise,
        "time step of the leapfrog wave scheme": wave_cfl_exercise,
    },
    15: {
        "one upwind step": upwind_step_exercise,
        "the CFL condition": cfl_exercise,
        "Riemann problem for Burgers' equation": burgers_riemann_exercise,
        "wave speeds of shallow water": shallow_water_speeds_exercise,
    },
    16: {
        "stiffness matrix of one triangle": local_stiffness_exercise,
        "assembly in 1D": assemble_1d_exercise,
        "counting a mesh": mesh_count_exercise,
        "P2 stiffness entries": p2_stiffness_exercise,
    },
    17: {
        "discrete divergence on a MAC grid": discrete_divergence_exercise,
        "time step of the projection method": projection_dt_exercise,
        "projecting one face velocity": pressure_correction_exercise,
        "lattice Boltzmann in lattice units": lbm_units_exercise,
    },
}
