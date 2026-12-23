"""Tests for numprog.exercises (practice mode)."""

import re
from fractions import Fraction

import numpy as np
import pytest

from numprog import exercises as ex

ALL = [
    (name, gen) for chapter in ex.GENERATORS.values() for name, gen in chapter.items()
]
SEEDS = range(40)


def _typed(f: ex.Field) -> str:
    """How a student would type the correct answer."""
    if f.kind == "permutation":
        return " ".join(map(str, f.answer))
    return f.display


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_correct_answers_pass_and_numbers_are_nice(name, gen) -> None:
    for seed in SEEDS:
        e = gen(seed)
        assert e.fields and e.steps and e.question
        responses = {f.name: _typed(f) for f in e.fields}
        assert all(e.check(responses).values()), (name, seed, responses)
        for f in e.fields:
            if f.kind == "number":
                assert isinstance(f.answer, Fraction)
                assert f.answer.denominator <= 1000, (name, seed, f)
                assert abs(f.answer) < 1e4
        assert "All correct" in e.feedback_markdown(responses)


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_wrong_and_empty_answers(name, gen) -> None:
    e = gen(3)
    assert all(v is None for v in e.check({}).values())
    wrong = {f.name: "12345" for f in e.fields}
    assert not any(e.check(wrong).values())
    assert "Type your answers" in e.feedback_markdown({})


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_generators_are_deterministic_and_vary(name, gen) -> None:
    assert gen(5).question == gen(5).question
    questions = {gen(seed).question for seed in range(12)}
    assert len(questions) >= 4


def test_parse_number_formats() -> None:
    assert ex.parse_number("3/4") == Fraction(3, 4)
    assert ex.parse_number(" -0.75 ") == Fraction(-3, 4)
    assert ex.parse_number("−1,5") == Fraction(-3, 2)
    assert ex.parse_number("1e-3") == Fraction(1, 1000)
    for bad in ("", "abc", "1/0", "3/", "1.2.3"):
        assert ex.parse_number(bad) is None


def test_check_field_kinds() -> None:
    num = ex.Field("x", "x", Fraction(1, 3))
    assert ex.check_field(num, "1/3")
    assert ex.check_field(num, "0.3333")
    assert not ex.check_field(num, "0.33")
    cpx = ex.Field("z", "z", complex(2, -3), "complex")
    for ok in ("2-3i", "2 - 3i", "2-3j"):
        assert ex.check_field(cpx, ok)
    assert ex.check_field(ex.Field("z", "z", complex(0, 1), "complex"), "i")
    assert ex.check_field(ex.Field("z", "z", complex(-4, 0), "complex"), "-4")
    assert not ex.check_field(cpx, "2+3i")
    bits = ex.Field("b", "b", "0101", "bits")
    assert ex.check_field(bits, "01 01") and ex.check_field(bits, "0_1|01")
    hexf = ex.Field("h", "h", "0x41A40000", "hex")
    assert ex.check_field(hexf, "41a40000") and not ex.check_field(hexf, "41A4")
    perm = ex.Field("p", "p", (3, 1, 2), "permutation")
    assert ex.check_field(perm, "3 1 2") and ex.check_field(perm, "3,1,2")
    assert not ex.check_field(perm, "1 2 3") and not ex.check_field(perm, "a b c")


def test_registry() -> None:
    from numprog import chapters

    # every chapter has exercises, in ascending order
    assert list(ex.GENERATORS) == sorted(c.number for c in chapters.CHAPTERS)
    for chapter in ex.GENERATORS:
        assert ex.names(chapter) == list(ex.GENERATORS[chapter])
        assert ex.names(chapter), f"chapter {chapter} has no exercise"
    e = ex.make(ex.names(9)[0], seed=7)
    assert e.seed == 7
    with pytest.raises(KeyError):
        ex.make("nope")


def test_heat_exercises_agree_with_the_library() -> None:
    from numprog.part1.ch06_iterative_methods import iterative as it
    from numprog.part2.ch09_heat_equation import heat

    for seed in range(20):
        e = ex.heat_stability_limit(seed)
        N = e.data["N"]
        dt_max = float(next(f for f in e.fields if f.name == "dt").answer)
        # the Gershgorin step is safe: never above the exact limit
        assert dt_max <= heat.explicit_stability_limit(N)
        lam_max = it.poisson_2d(N).eigenvalue_bounds()[1]
        assert float(e.fields[0].answer) >= lam_max
        # the factors of (c) belong to the bound 8/h^2, which is no eigenvalue
        assert "eigenvalue $\\lambda$ equals the bound from (a)" in e.question
        z = e.data["dt"] * 8 * (N + 1) ** 2
        assert float(e.fields[2].answer) == pytest.approx(1 - z)
        assert float(e.fields[3].answer) == pytest.approx(1 / (1 + z))
        # and the solution calls the step unstable exactly when it is
        unstable = abs(1 - e.data["dt"] * lam_max) > 1
        assert ("unstable" in e.steps[2]) == unstable
    for seed in range(20):
        e = ex.implicit_heat_step(seed)
        N, r = e.data["N"], float(e.data["r"])
        M = (1 + 2 * r) * np.eye(N) - r * (np.eye(N, k=1) + np.eye(N, k=-1))
        u1 = np.array([float(f.answer) for f in e.fields if f.name.startswith("u")])
        u0 = M @ u1
        assert np.allclose(u0, np.round(u0))  # recovers the integer start vector
        assert np.max(np.abs(u1)) <= np.max(np.abs(u0)) + 1e-12  # heat flows out


def test_solution_lists_every_answer() -> None:
    e = ex.implicit_heat_step(1)
    text = e.solution_markdown()
    for f in e.fields:
        assert f.display in text


# --------------------------------------------------------------------------
# Practice mode 2.0: new generators, mistake hints, worksheets
# --------------------------------------------------------------------------


def test_every_chapter_has_at_least_three_exercises() -> None:
    # the README promises at least three per chapter
    for chapter in ex.GENERATORS:
        assert len(ex.names(chapter)) >= 3, chapter


def test_parse_vector_formats() -> None:
    assert ex.parse_vector("1, 0, -1") == [1, 0, -1]
    assert ex.parse_vector(" [1/2; 3/4] ") == [Fraction(1, 2), Fraction(3, 4)]
    assert ex.parse_vector("0.5 −2") == [Fraction(1, 2), -2]
    for bad in ("", "[]", "1, a", "1/0 2"):
        assert ex.parse_vector(bad) is None


def test_vector_fields_compare_entrywise_and_need_the_right_length() -> None:
    f = ex.Field("v", "v", (1, Fraction(1, 2), 0.25), "vector")
    assert f.answer == (1, Fraction(1, 2), Fraction(1, 4))
    assert f.display == "1, 1/2, 1/4"
    assert ex.check_field(f, "1, 0.5, 1/4") and ex.check_field(f, "[1 1/2 0.25]")
    assert not ex.check_field(f, "1 1/2") and not ex.check_field(f, "1 1/2 1/4 0")
    assert not ex.check_field(f, "1 1/2 1/3")
    hinted = ex.Field("v", "v", (0, 2, 5), "vector", mistakes=(((2, 5), "hint"),))
    assert hinted.diagnose("2 5") == "hint" and hinted.diagnose("0 2 5") is None


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_typical_mistakes_are_wrong_and_get_their_hint(name, gen) -> None:
    for seed in range(25):
        e = gen(seed)
        for f in e.fields:
            for value, hint in f.mistakes:
                typed = f._typed(value)
                assert ex.check_field(f, typed) is False, (name, seed, f.name, typed)
                assert f.diagnose(typed) == hint
                feedback = e.feedback_markdown({f.name: typed})
                assert "💡" in feedback and hint in feedback
            # the right answer never triggers a hint
            assert f.diagnose(f.display) is None


def test_choice_fields_accept_aliases_and_case() -> None:
    f = ex.Field("c", "c", "infinity", "choice", options=("zero", "infinity"))
    assert ex.check_field(f, "Infinity") and ex.check_field(f, "inf")
    assert not ex.check_field(f, "zero")
    yes = ex.Field("s", "s", "yes", "choice", options=("yes", "no"))
    assert ex.check_field(yes, " Y ") and not ex.check_field(yes, "no")


def test_worksheet_is_deterministic_and_has_a_solution_page() -> None:
    sheet = ex.worksheet([9, 16], count=6, seed=1)
    assert sheet == ex.worksheet([9, 16], count=6, seed=1)
    assert sheet != ex.worksheet([9, 16], count=6, seed=2)
    head, solutions = sheet.split("# Solutions")
    assert head.count("## Exercise") == 6 and solutions.count("## Exercise") == 6
    assert "page-break-before" in head
    assert "**Answers**" in solutions and "**Answers**" not in head
    # the chapters take turns
    exs = ex.worksheet_exercises([9, 16], 4, seed=0)
    assert [e.kind for e in exs][:2] == [
        "heat_stability_limit",
        "local_stiffness_exercise",
    ]
    with pytest.raises(ValueError):
        ex.worksheet([99])
    with pytest.raises(ValueError):
        ex.worksheet([9], count=0)
    with pytest.raises(ValueError):
        ex.worksheet([9], fmt="pdf")


def test_worksheet_html_keeps_the_script_block_intact() -> None:
    page = ex.worksheet([9, 16], count=4, seed=0, fmt="html")
    assert page.startswith("<!doctype html>")
    body = page.split('id="source">')[1].split("</script>")[0]
    assert "</" not in body  # every "</" is escaped inside the script
    assert "Exercise 4" in body


def test_worksheet_command_line(tmp_path) -> None:
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "numprog.exercises", "--chapter", "15", "--count", "2"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    # the reader sees the position, not the number of the file
    assert out.startswith("# Numerics practice sheet, chapter 2.3\n")
    assert "`numprog worksheet 2.3 --count 2 --seed 0` prints the same sheet" in out
    target = tmp_path / "sheet.html"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "numprog.exercises",
            "--chapter",
            "18",
            "--format",
            "html",
            "-o",
            str(target),
        ],
        check=True,
    )
    assert target.read_text().startswith("<!doctype html>")
    bad = subprocess.run(
        [sys.executable, "-m", "numprog.exercises", "--chapter", "99"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0 and "unknown chapter" in bad.stderr


def test_fem_exercises_agree_with_independent_references() -> None:
    for seed in range(30):
        e = ex.local_stiffness_exercise(seed)
        area, k11, k12, k13 = (float(f.answer) for f in e.fields)
        assert area > 0 and k11 > 0
        assert k11 + k12 + k13 == pytest.approx(0, abs=1e-12)
        e = ex.assemble_1d_exercise(seed)
        k11, k12, k22, f1, f2 = (float(f.answer) for f in e.fields)
        assert k12 < 0 < k11 and k22 > 0 and f1 + f2 < 1
        assert k11 * k22 > k12**2  # SPD
        e = ex.mesh_count_exercise(seed)
        nodes, tris, dofs = (int(f.answer) for f in e.fields)
        side = int(round(np.sqrt(nodes))) - 1
        assert tris == 2 * side**2 and dofs == (side - 1) ** 2


def test_burgers_exercise_never_asks_for_u_on_the_shock() -> None:
    for seed in range(500):
        e = ex.burgers_riemann_exercise(seed)
        shock, speed, value = e.fields
        if shock.answer == 1:
            xi = ex.parse_number(value.label.removeprefix("u at x/t = "))
            assert xi != speed.answer


def test_shallow_water_exercise_at_rest_has_no_upstream() -> None:
    seen = 0
    for seed in range(60):
        e = ex.shallow_water_speeds_exercise(seed)
        if e.fields[0].answer == 0:
            seen += 1
            assert "upstream" not in e.steps[-1]
    assert seen > 0


def test_fem_exercise_hints_and_steps_fit_the_numbers() -> None:
    for seed in range(60):
        e = ex.local_stiffness_exercise(seed)
        a, b, c = (float(v) for v in re.findall(r"= \((\d+), (?:0\)\$, \$P_3 = "
                   r"\((\d+), (\d+))", e.question)[0])  # fmt: skip
        k13 = e.fields[3]
        # b3 = y1 - y2 = 0: only the c's decide the sign of K13
        assert float(k13.answer) == pytest.approx((b - a) * a / (2 * a * c))
        if k13.answer != 0:  # else the wrong sign gives the same number
            assert "x_(i+2) − x_(i+1)" in k13.diagnose(str(-k13.answer))
        e = ex.assemble_1d_exercise(seed)
        lengths = re.search(r"element lengths (.*?)\)", e.question)[1].split(", ")
        uniform = len(set(lengths)) == 1
        assert ("On this mesh they are not" in e.steps[-1]) is not uniform
    assert "This mesh is uniform" in ex.assemble_1d_exercise(19).steps[-1]


def test_sfc_exercises_agree_with_independent_references() -> None:
    from numprog.part1.ch08_hardware import sfc

    for seed in range(30):
        e = ex.hilbert_index_exercise(seed)
        row, col = (
            int(v) for v in e.question.split("cell (")[-1].split(")")[0].split(", ")
        )
        curve = [tuple(c) for c in sfc.hilbert_curve(2)]
        assert int(e.fields[0].answer) == curve.index((row, col))
        z_order = [tuple(c) for c in sfc.morton_curve(2)]
        assert int(e.fields[1].answer) == z_order.index((row, col))
        e = ex.morton_decode_exercise(seed)
        row, col = (
            int(v) for v in e.question.split("cell (")[-1].split(")")[0].split(", ")
        )
        d = int(e.question.split("position ")[-1].split()[0])
        z_order = [tuple(c) for c in sfc.morton_curve(3)]
        m, r, c = (int(f.answer) for f in e.fields)
        assert m == z_order.index((row, col)) and (r, c) == z_order[d]
    # the last three seeds leave a part without any cell
    for seed in (*range(30), 11603, 16364, 27602):
        e = ex.sfc_partition_exercise(seed)
        w = [int(v) for v in e.question.split("the work ")[1].split(". ")[0].split(",")]
        p = int(re.search(r"\$p = (\d+)\$", e.question)[1])
        # the rule of the question, in integers
        parts = [p * (2 * sum(w[:k]) + x) // (2 * sum(w)) for k, x in enumerate(w)]
        load = [sum(x for x, q in zip(w, parts, strict=True) if q == k)
                for k in range(p)]  # fmt: skip
        assert (min(load) == 0) == (seed >= 30)
        cut, largest, imbalance = (f.answer for f in e.fields)
        assert cut == parts.count(0) and largest == max(load)
        assert imbalance == Fraction(p * max(load), sum(w))


def test_hpc_exercises_agree_with_independent_references() -> None:
    from scipy.sparse import csr_matrix

    for seed in range(30):
        e = ex.csr_exercise(seed)
        inner = e.question.split(r"\begin{pmatrix}")[1].split(r"\end{pmatrix}")[0]
        rows = inner.split(r" \\ ")
        M = np.array([[int(v) for v in r.split(" & ")] for r in rows])
        S = csr_matrix(M)
        assert tuple(S.indptr) == e.fields[1].answer
        assert tuple(S.indices) == e.fields[2].answer
        e = ex.fill_in_exercise(seed)
        first, last = (int(f.answer) for f in e.fields)
        n_extra = e.question.count("{") - 4
        assert first == 6 - n_extra and 0 <= last <= 1
        e = ex.reductions_exercise(seed)
        cg, pipe, sstep, _ = (float(f.answer) for f in e.fields)
        assert cg == 2 * pipe and sstep < pipe


def test_fill_in_exercise_states_the_order_its_answers_need() -> None:
    def fill(edges: set, order: list[int]) -> int:
        edges, new = set(edges), 0
        for k, v in enumerate(order):
            rest = [w for w in order[k + 1 :] if frozenset((v, w)) in edges]
            pairs = {frozenset((a, b)) for a in rest for b in rest if a != b}
            new += len(pairs - edges)
            edges |= pairs
        return new

    for seed in range(100):
        e = ex.fill_in_exercise(seed)
        pairs = re.findall(r"\{(\d),(\d)\}", e.question)
        edges = {frozenset((int(a), int(b))) for a, b in pairs}
        hub = int(re.search(r"node (\d) is connected", e.question)[1])
        stated = re.search(r"in the order (\d(?:, \d){3}) in both cases", e.question)
        assert stated is not None, e.question
        others = [int(v) for v in stated[1].split(", ")]
        first, last = (int(f.answer) for f in e.fields)
        assert fill(edges, [hub, *others]) == first
        assert fill(edges, [*others, hub]) == last


def test_allreduce_cost_exercise_counts_whole_doubles() -> None:
    for seed in range(100):
        e = ex.allreduce_cost_exercise(seed)
        p, n, a = (
            int(re.search(pat, e.question)[1])
            for pat in (r"\$p = (\d+)\$", r"n = (\d+)\$", r"alpha = (\d+)\$")
        )
        b = int(re.search(r"beta = (\d+)\$", e.question)[1])
        chunk = -(-n // p)  # the largest chunk sets the time of a step
        ring = 2 * (p - 1) * (a + Fraction(8 * chunk * b, 1000))
        assert e.fields[1].answer == ring, (seed, p, n)
        # the ring sends 2 (p - 1) / p vectors, recursive doubling log2 p
        fewer = 2 * (p - 1) / p < np.log2(p)
        assert ("the ring sends fewer bytes per process" in e.steps[-1]) == fewer


def test_dependence_exercise_names_what_an_illegal_interchange_breaks() -> None:
    seen = set()
    for seed in range(60):
        e = ex.dependence_exercise(seed)
        if e.fields[3].answer == 1:
            continue
        r1 = "i-1" in e.question  # reads an earlier row: a flow dependence
        reason = "used before it is computed" if r1 else "overwritten before it is read"
        assert reason in e.steps[-1], (seed, e.question)
        seen.add(r1)
    assert seen == {True, False}


def test_coalescing_exercise_explains_a_misaligned_start() -> None:
    wrong_count, full, partial = 0, 0, 0
    for seed in range(300):
        e = ex.coalescing_exercise(seed)
        stride, elem, offset = (e.data[k] for k in ("stride", "elem", "offset"))
        segments = elem * (offset + stride * np.arange(32)) // 128
        per_segment = np.unique(segments, return_counts=True)[1]
        step = e.steps[1]
        if per_segment.max() > 1:
            exact = f".$$ {per_segment[0]} consecutive threads share a segment" in step
            assert exact == (per_segment.min() == per_segment.max()), (seed, step)
            full, partial = full + exact, partial + (not exact)
        # 4-byte elements: min(32, stride) is the count of an aligned start
        hint = e.fields[0].diagnose(str(min(32, stride)))
        if elem == 4 and int(e.fields[0].answer) != min(32, stride):
            assert "aligned" in hint and "Count bytes" not in hint
            wrong_count += 1
    assert min(wrong_count, full, partial) > 0


def test_closed_formula_answers_agree_with_the_library() -> None:
    # these generators compute their answers without calling the package
    from numprog.part1.ch05_odes import ode
    from numprog.part2.ch14_time_integration import time_integration as ti
    from numprog.part2.ch15_finite_volumes import conservation as cl
    from numprog.part3.ch20_shared_memory import concurrency as cc

    def number(pattern: str, text: str) -> Fraction:
        return Fraction(re.search(pattern, text)[1])

    def answers(e: ex.Exercise) -> dict:
        return {f.name: f.answer for f in e.fields}

    tableaus = {  # A and b of explicit Euler, implicit Euler and the trapezoid
        "ee": (ode.EULER.A, ode.EULER.b),
        "ie": (ode.IMPLICIT_EULER.A, ode.IMPLICIT_EULER.b),
        "tr": ([[0.0, 0.0], [0.5, 0.5]], [0.5, 0.5]),
    }
    for seed in range(40):
        e = ex.bdf2_step_exercise(seed)
        lam = number(r"y' = (-?\d+)", e.question)
        h = number(r"\$h = ([\d/]+)\$", e.question)
        y0, y1 = (number(rf"y_{k} = (\d+)", e.question) for k in (0, 1))
        lmm = ti.bdf(2)
        y2 = answers(e)["y2"]
        residual = sum(a * y for a, y in zip(lmm.alpha, (y0, y1, y2), strict=True))
        assert residual == h * lmm.beta[2] * lam * y2 and not any(lmm.beta[:2])

        e = ex.amplification_exercise(seed)
        z = float(number(r"h = (-?[\d/]+)\$", e.question))
        for name, (A, b) in tableaus.items():
            factor = np.asarray(ode.stability_function_full(A, b, z)).item()
            assert float(answers(e)[name]) == pytest.approx(factor.real)

        e = ex.upwind_step_exercise(seed)
        u = np.array(re.search(r"u = \(([\d, ]+)\)", e.question)[1].split(","), float)
        c = float(number(r"delta x = ([\d/]+)\$", e.question))
        F = cl.upwind(np.roll(u, 1), u, cl.advection(1.0), c)  # left faces, a = 1
        new = u - c * (np.roll(F, -1) - F)
        got = [float(answers(e)[k]) for k in ("u1", "u2", "u3", "sum")]
        np.testing.assert_allclose(got, [*new[:3], new.sum()], atol=1e-12)

        e = ex.brent_bound_exercise(seed)
        T1, Tinf, p = (
            int(number(pat, e.question))
            for pat in (r"T_1 = (\d+)", r"infty = (\d+)", r"\$p = (\d+)")
        )
        a = answers(e)
        assert float(a["upper"]) == pytest.approx(cc.brent_bound(T1, Tinf, p))
        assert a["lower"] == max(Fraction(T1, p), Tinf)
        assert a["speedup"] == Fraction(T1, Tinf)


def test_flow_exercises_agree_with_independent_references() -> None:
    from numprog.part2.ch17_flow import flow as fl

    for seed in range(20):
        e = ex.discrete_divergence_exercise(seed)
        u, v = e.data["u"], e.data["v"]
        for f, (j, i) in zip(e.fields, e.data["cells"], strict=True):
            assert f.answer == 2 * (u[j, i + 1] - u[j, i] + v[j + 1, i] - v[j, i])
        e = ex.pressure_correction_exercise(seed)
        d = e.data
        grad = (d["pE"] - d["pW"]) * d["N"]
        assert e.fields[0].answer == grad
        assert e.fields[1].answer == d["F"] - d["dt"] * grad
        e = ex.projection_dt_exercise(seed)
        Re, N = e.data["Re"], e.data["N"]
        assert e.fields[0].answer == Fraction(Re, 4 * N * N)
        limit = min(e.fields[0].answer, e.fields[1].answer)
        assert e.fields[2].answer == e.data["tau"] * limit
        step = e.steps[-1]
        diff, conv = e.fields[0].answer, e.fields[1].answer
        assert ("Diffusion decides" in step) == (diff < conv)
        assert ("Convection decides" in step) == (conv < diff)
    assert "Convection decides" not in ex.projection_dt_exercise(51).steps[-1]  # a tie
    # a hand-made divergence: one unit of flow out of the bottom-left cell
    u = np.zeros((2, 3))
    u[0, 1] = 1.0
    assert fl.divergence(u, np.zeros((3, 2)))[0, 0] == 2.0


def test_exercises_added_in_0_3_agree_with_independent_references() -> None:

    from numprog.part2.ch17_flow import lbm

    for seed in range(30):
        e = ex.lbm_units_exercise(seed)
        N, U, Re = e.data["N"], e.data["U"], e.data["Re"]
        nu, tau, steps, stable = (f.answer for f in e.fields)
        assert lbm.viscosity_from_tau(float(tau)) == pytest.approx(float(U) * N / Re)
        assert steps * U == N
        assert stable == ("yes" if float(tau) >= lbm.TAU_MIN else "no")
    runs = [ex.lbm_units_exercise(seed) for seed in range(300)]
    assert {e.fields[-1].answer for e in runs} == {"yes", "no"}
    # the margin is no guarantee: runs with these numbers can blow up
    assert not any("safe" in step for e in runs for step in e.steps)
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError):
        lbm.lbm_cavity(400, N=16, T=10, U=0.1)  # tau = 0.512


def test_phase_2_exercises_agree_with_the_library() -> None:

    from numprog.part2.ch14_time_integration import wave
    from numprog.part2.ch15_finite_volumes import systems
    from numprog.part2.ch16_finite_elements import fem_p2
    from numprog.part3.ch12_particles import pic
    from numprog.part3.ch19_parallel_algorithms import comm as cm
    from numprog.part3.ch20_shared_memory import concurrency as cc
    from numprog.part3.ch20_shared_memory import gpu

    def answers(e):
        return {f.name: f.answer for f in e.fields}

    def floats(v):
        return [float(x) for x in v]

    for seed in range(40):
        # wave equation: dt = h / (c sqrt(d)); n is the first count with n dt >= T
        e = ex.wave_cfl_exercise(seed)
        c, h, d, T = (e.data[k] for k in ("c", "h", "d", "T"))
        a = answers(e)
        assert float(a["dt1"]) == pytest.approx(wave.wave_cfl_limit(c, float(h), 1))
        dt = wave.wave_cfl_limit(c, float(h), d)
        assert float(a["dtd2"]) == pytest.approx(dt**2)
        n = int(a["n"])
        assert (n - 1) * dt < T <= n * dt

        # shallow water: the eigenvalues of the flux Jacobian, u -/+ sqrt(g h)
        e = ex.shallow_water_speeds_exercise(seed)
        a = answers(e)
        U = np.array([[float(e.data["h"])], [float(e.data["hu"])]])
        lam = systems.shallow_water(float(e.data["g"])).eigen(U)[:, 0]
        np.testing.assert_allclose(floats([a["slow"], a["fast"]]), lam, atol=1e-12)
        gh, u = float(e.data["g"] * e.data["h"]), float(a["u"])
        J = np.array([[0.0, 1.0], [gh - u * u, 2 * u]])
        np.testing.assert_allclose(np.sort(np.linalg.eigvals(J).real), lam, atol=1e-9)
        assert (a["regime"] == "subcritical") == (abs(a["u"]) < a["c"])

        # P2 stiffness: the library's element matrix, entry by entry
        e = ex.p2_stiffness_exercise(seed)
        A, B = e.data["a"], e.data["b"]
        K = fem_p2.p2_local_stiffness(np.array([[0.0, 0.0], [A, 0.0], [0.0, B]]))
        for (p, q), f in zip(e.data["pairs"], e.fields, strict=True):
            assert float(f.answer) == pytest.approx(K[p, q], abs=1e-12)

        # CIC: deposit_cic of one particle
        e = ex.cic_weights_exercise(seed)
        a = answers(e)
        ng, L = e.data["ng"], float(e.data["L"])
        rho = pic.deposit_cic([float(e.data["x"])], float(e.data["q"]), ng, L)
        j = int(a["j"])
        assert np.count_nonzero(rho) <= 2
        assert rho[j] == pytest.approx(float(a["left"]))
        assert rho[(j + 1) % ng] == pytest.approx(float(a["right"]))
        assert rho.sum() * L / ng == pytest.approx(e.data["q"])

        # static schedules: loop_schedule(...).iterations(t)
        e = ex.static_chunks_exercise(seed)
        n, p, c, t = (e.data[k] for k in ("n", "p", "c", "t"))
        a = answers(e)
        chunked = cc.loop_schedule(np.ones(n), p, f"static,{c}")
        assert floats(a["chunked"]) == floats(chunked.iterations(t))
        block = cc.loop_schedule(np.ones(n), p, "static").iterations(t)
        assert floats(a["block"]) == floats(block)
        assert int(a["last"]) in [
            th for th, lo, hi in chunked.chunks if lo <= n - 1 < hi
        ]
        # closed forms: chunk i // c goes to thread (i // c) mod p; blocks by divmod
        assert floats(a["chunked"]) == [i for i in range(n) if (i // c) % p == t]
        q, rem = divmod(n, p)
        start = t * q + min(t, rem)
        assert floats(a["block"]) == list(range(start, start + q + (t < rem)))
        assert int(a["last"]) == ((n - 1) // c) % p

        # Cartesian grid: cart_coords and cart_shift on the simulated communicator
        e = ex.cart_neighbours_exercise(seed)
        dims, periods, r = e.data["dims"], e.data["periods"], e.data["rank"]
        a = answers(e)

        def prog(comm, dims=dims, periods=periods):
            grid = comm.cart_create(dims, periods)
            return grid.cart_coords(), grid.cart_shift(0), grid.cart_shift(1)
            yield

        coords, s0, s1 = cm.run_spmd(prog, dims[0] * dims[1]).values[r]
        assert floats(a["coords"]) == floats(coords)
        for got, ref in ((a["dim0"], s0), (a["dim1"], s1)):
            assert floats(got) == [-1.0 if v is None else float(v) for v in ref]

        # coalescing: segments touched by the strided warp
        e = ex.coalescing_exercise(seed)
        a = answers(e)
        addr = gpu.strided_addresses(
            32, e.data["stride"], e.data["elem"], e.data["offset"]
        )
        T = len(np.unique(addr // 128))  # independent of gpu.coalescing
        assert int(a["T"]) == T == gpu.coalescing(addr)[0]
        assert a["eff"] == Fraction(32 * e.data["elem"], 128 * T)

        # occupancy: the library's model with the default limits
        e = ex.occupancy_exercise(seed)
        a = answers(e)
        occ = gpu.occupancy(e.data["tpb"], e.data["regs"], e.data["smem"])
        assert int(a["blocks"]) == occ.blocks_per_sm
        assert int(a["warps"]) == occ.active_warps
        assert float(a["occ"]) == pytest.approx(occ.occupancy)
        assert a["limiter"] == occ.limiter
        # closed form: the smallest of the four per-resource block counts
        tpb, regs, smem = (e.data[k] for k in ("tpb", "regs", "smem"))
        caps = {
            "threads": 2048 // tpb,
            "blocks": 32,
            "registers": 65536 // (regs * tpb),
            "shared memory": 164 * 1024 // smem if smem else 32,
        }
        assert int(a["blocks"]) == min(caps.values())
        assert int(a["warps"]) == int(a["blocks"]) * tpb // 32
        assert a["limiter"] == min(caps, key=caps.get)


def _printed_value(text: str) -> Fraction:
    """The value of a printed term, read from left to right, in exact fractions."""
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", text)
    text = re.sub(r"\\left|\\right", "", text).replace(r"\cdot", "*")
    text = re.sub(r"\)\s*\(", ")*(", text)  # a product without a sign
    text = re.sub(r"(\d+)", r"Fraction(\1)", text)
    text = text.replace("·", "*").replace("−", "-")
    # eval is safe here: the text comes from the package's own generators
    return Fraction(eval(text, {"Fraction": Fraction}))


def test_particle_exercise_steps_are_true_as_printed() -> None:
    edges = 0
    for seed in range(200):
        e = ex.thermostat_exercise(seed)
        lhs, rhs = re.search(
            r"= (1 \+ \\frac\{\d.*) = (\S+)\.\$\$$", e.steps[1]
        ).groups()
        assert _printed_value(lhs) == _printed_value(rhs)

        e = ex.cells_to_check_exercise(seed)
        a = {f.name: f.answer for f in e.fields}
        arg, m = re.search(
            r"= \\left\\lfloor (\S+) \\right\\rfloor = (\d+)\.\$\$", e.steps[0]
        ).groups()
        side = re.search(r"side \$s = L/m = (\S+) \\ge", e.steps[0]).group(1)
        assert _printed_value(arg) // 1 == int(m) == a["m"]
        x, y = re.search(r"at \$\((.*), (.*)\)\$", e.question).groups()
        for name, s, pos in (("column", "x", x), ("row", "y", y)):
            pattern = rf"{name} \$= \\lfloor {s}/s \\rfloor = (\d+)\$[,.]"
            printed = re.search(pattern, e.steps[1]).group(1)
            index = _printed_value(f"({pos}) / ({side})")
            assert index // 1 == int(printed) == a[name[:3]]
            edges += index.denominator == 1
        assert "edge" in e.question
    assert edges > 10  # particles on an edge do occur


def test_fast_summation_exercise_hints_and_steps_fit_the_numbers() -> None:
    interior = no_gain = 0
    for seed in range(300):
        e = ex.fmm_lists_exercise(seed)
        n, row, col = 2 ** e.data["level"], e.data["row"], e.data["col"]
        if 0 < row < n - 1 and 0 < col < n - 1 and e.fields[0].answer != 27:
            interior += 1  # an interior box whose parent touches the border
            assert "parent" in e.fields[0].diagnose("27")

        e = ex.aca_rank_exercise(seed)
        a = {f.name: f.answer for f in e.fields}
        assert ("saves nothing" in e.steps[-1]) == (a["low"] >= a["dense"])
        no_gain += a["low"] >= a["dense"]
    assert interior > 0 and no_gain > 0


def test_further_topics_exercises_agree_with_the_library() -> None:

    from numprog.part2.ch30_dg_spectral import dg, spectral_collocation
    from numprog.part3.ch31_fast_summation import fast_summation as fs

    def answers(e):
        return {f.name: f.answer for f in e.fields}

    def floats(v):
        return np.array([float(x) for x in v])

    for seed in range(40):
        # ch30: DG mass matrix and time step
        e = ex.dg_mass_exercise(seed)
        a, p, h = answers(e), e.data["p"], float(e.data["h"])
        M = dg.dg_mass(p)
        np.testing.assert_allclose(M, np.diag(floats(a["ref"])), atol=1e-13)
        np.testing.assert_allclose(h / 2 * np.diag(M), floats(a["phys"]))
        assert float(a["inv"]) == pytest.approx(1 / (h / 2 * M[p, p]))
        e = ex.dg_time_step_exercise(seed)
        a, p = answers(e), e.data["p"]
        assert float(a["cfl"]) == pytest.approx(dg.dg_cfl(p))
        dt = dg.dg_cfl(p) / e.data["K"] / abs(float(e.data["a"]))
        # the worked quotient, read as arithmetic, is the answer
        assert _printed_value(e.steps[1].split(" = ")[2]) == a["dt"]
        assert float(a["dt"]) == pytest.approx(dt)
        n_steps = int(a["n"])
        assert (n_steps - 1) * dt < float(e.data["T"]) <= n_steps * dt * (1 + 1e-12)

        # ch30: Chebyshev points and differentiation
        e = ex.cheb_points_exercise(seed)
        a, n, lo, hi = answers(e), e.data["n"], e.data["a"], e.data["b"]
        xi = spectral_collocation.cheb_points(n)
        gaps = np.diff(xi)  # for n = 2 the points are equispaced
        clustered = abs(gaps[0]) < 0.9 * np.abs(gaps).max()
        assert ("The points cluster" in e.steps[1]) == clustered
        np.testing.assert_allclose(
            (lo + hi) / 2 + (hi - lo) / 2 * xi, floats(a["pts"]), atol=1e-13
        )
        D = spectral_collocation.cheb_diff_matrix(n)
        assert D[0, 0] * 2 / (hi - lo) == pytest.approx(float(a["d00"]))
        e = ex.cheb_derivative_exercise(seed)
        a, n = answers(e), e.data["n"]
        D = spectral_collocation.cheb_diff_matrix(n)
        v = floats(e.data["v"])
        np.testing.assert_allclose(D @ v, floats(a["dv"]), atol=1e-12)
        assert (D @ D @ v)[0] == pytest.approx(float(a["d2"]), abs=1e-11)

        # ch31: interaction lists and near field
        e = ex.fmm_lists_exercise(seed)
        a, d = answers(e), e.data
        assert len(fs.interaction_list(d["row"], d["col"], d["level"])) == a["m2l"]
        assert len(fs.near_neighbors(d["row"], d["col"], d["level"])) == a["near"]

        # ch31: counts of fmm_potential on a full tree, one particle per leaf
        e = ex.fmm_counts_exercise(seed)
        a, L, p = answers(e), e.data["L"], e.data["p"]
        c = (np.arange(2**L) + 0.5) / 2**L
        X, Y = np.meshgrid(c, c)
        pts = np.column_stack([X.ravel(), Y.ravel()])
        res = fs.fmm_potential(pts, np.ones(len(pts)), p_order=p, levels=L)
        assert res.m2m == res.l2l == int(a["m2m"])
        assert res.p2p == int(a["p2p"])
        assert (p + 1) * sum(4**lev for lev in range(2, L + 1)) == a["coeffs"]

        # ch31: ACA finds the exact rank
        e = ex.aca_rank_exercise(seed)
        a = answers(e)
        blk = fs.aca(np.array(e.data["A"], dtype=float), tol=1e-10)
        assert blk.rank == int(a["k"])
        assert blk.storage == int(a["low"])
        np.testing.assert_allclose(blk.to_dense(), e.data["A"], atol=1e-10)


def test_display_math_stands_in_a_paragraph_of_its_own() -> None:
    # inside a sentence marimo would print the dollar signs of $$...$$
    for name, gen in ALL:
        e = gen(3)
        for text, indent in ((e.question_markdown(), 0), (e.solution_markdown(), 4)):
            lines = text.split("\n")
            for i, line in enumerate(lines):
                if "$$" in line:
                    assert re.fullmatch(r"(    |\d+\. )?\$\$[^$]+\$\$", line), (
                        name,
                        line,
                    )
                    assert not indent or line[0] in " 123456789", (name, line)
                    assert i == 0 or lines[i - 1] == ""
                    assert (lines[i + 1 :] or [""])[0] == ""


def test_a_question_mark_is_not_followed_by_more_punctuation() -> None:
    e = ex.pde.equilibrium_type_exercise(0)
    assert e.title.endswith("?")
    assert "?**" in e.question_markdown() and "?." not in e.question_markdown()
    assert "attracting? **" in e.solution_markdown()
