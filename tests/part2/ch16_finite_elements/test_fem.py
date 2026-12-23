"""Tests for numprog.part2.ch16_finite_elements.fem (chapter 16: finite elements)."""

import numpy as np
import pytest

from numprog import viz
from numprog.part1.ch06_iterative_methods.sparse import CSRMatrix
from numprog.part2.ch16_finite_elements import fem

# --------------------------------------------------------------------------
# 1D
# --------------------------------------------------------------------------


def test_1d_stiffness_on_a_uniform_grid_is_fd_times_h() -> None:
    n = 8
    h = 1 / n
    K, M = fem.fem_matrices_1d(fem.mesh_1d(n))
    inner = K.to_dense()[1:-1, 1:-1]
    fd = (2 * np.eye(n - 1) - np.eye(n - 1, k=1) - np.eye(n - 1, k=-1)) / h**2
    np.testing.assert_allclose(inner, fd * h, atol=1e-12)
    assert M.to_dense().sum() == pytest.approx(1.0)  # mass sums to the length
    np.testing.assert_allclose(K(np.ones(n + 1)), 0, atol=1e-12)


def test_1d_nodal_values_are_exact_on_any_mesh() -> None:
    # f polynomial of degree 3: the 4-point Gauss load is exact
    def f(x):
        return 12 * x**2

    def exact(x):
        return x - x**4  # -u'' = 12 x^2, u(0) = u(1) = 0

    for grading in (1.0, 2.5):
        x = fem.mesh_1d(7, grading)
        np.testing.assert_allclose(fem.solve_poisson_1d(x, f), exact(x), atol=1e-13)
    x = fem.mesh_1d(5)
    u = fem.solve_poisson_1d(x, lambda t: 0 * t, g0=1.0, g1=3.0)
    np.testing.assert_allclose(u, 1 + 2 * x, atol=1e-13)


def test_1d_hat_and_validation() -> None:
    x = fem.mesh_1d(4)
    np.testing.assert_allclose(fem.hat_1d(x, 2, x), [0, 0, 1, 0, 0])
    assert fem.hat_1d(x, 2, 0.625) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        fem.fem_matrices_1d([0.0, 0.5, 0.5, 1.0])
    with pytest.raises(ValueError):
        fem.mesh_1d(0)


# --------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------


def test_square_mesh_counts_boundary_and_labels() -> None:
    m = fem.square_mesh(4)
    assert m.n_nodes == 25 and m.n_triangles == 32
    assert m.boundary.sum() == 16 and len(m.free) == 9
    assert m.areas.sum() == pytest.approx(1.0)
    # the refinement edge v1 - v2 is the hypotenuse, the longest edge
    P = m.points[m.triangles]
    ref = np.linalg.norm(P[:, 1] - P[:, 2], axis=1)
    np.testing.assert_allclose(ref, m.diameters)


def test_l_shape_and_red_refinement() -> None:
    L = fem.l_shape_mesh(2)
    assert L.n_triangles == 24 and L.areas.sum() == pytest.approx(3.0)
    assert not np.any((L.points[:, 0] > 1e-12) & (L.points[:, 1] < -1e-12))
    R = fem.refine_uniform(L)
    assert R.n_triangles == 4 * L.n_triangles
    assert R.areas.sum() == pytest.approx(3.0)
    assert R.h == pytest.approx(L.h / 2)
    # Euler's formula for a disk-like domain: V - E + F = 1
    for mesh in (L, R, fem.square_mesh(3)):
        assert mesh.n_nodes - len(mesh.edges) + mesh.n_triangles == 1


def test_label_longest_edge_puts_the_longest_edge_opposite_v0() -> None:
    P = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [2.0, 1.0]])
    T = np.array([[1, 2, 0], [1, 3, 2]])  # longest edges 1-2 (both)
    out = fem.label_longest_edge(P, T)
    np.testing.assert_array_equal(out, [[0, 1, 2], [3, 2, 1]])  # rotations of T
    np.testing.assert_array_equal(T, [[1, 2, 0], [1, 3, 2]])  # input untouched
    with pytest.raises(ValueError, match="points"):
        fem.label_longest_edge(np.zeros((4, 3)), T)
    with pytest.raises(ValueError, match="tris"):
        fem.label_longest_edge(P, [[0, 1, 4]])


@pytest.mark.parametrize("size", [1.0, 1e-3, 1e-6])
def test_label_longest_edge_does_not_depend_on_the_size(size) -> None:
    P = size * np.array([[0.0, 0.0], [1.0, 0.0], [0.2, 0.5]])
    for t in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
        out = fem.label_longest_edge(P, [t])
        np.testing.assert_array_equal(out, [[2, 0, 1]])  # the edge 0-1 has length 1


@pytest.mark.parametrize("n", [1, 7, 48, 49, 98])
def test_l_shape_solution_vanishes_on_the_re_entrant_edges(n) -> None:
    P = fem.l_shape_mesh(n).points
    u, _ = fem.l_shape_solution()
    for on_edge in (
        (np.abs(P[:, 1]) < 1e-12) & (P[:, 0] > 0),
        (np.abs(P[:, 0]) < 1e-12) & (P[:, 1] < 0),
    ):
        assert on_edge.sum() == n
        np.testing.assert_allclose(u(P[on_edge]), 0.0, atol=1e-12)


def test_mesh_validation() -> None:
    m = fem.square_mesh(8)
    small = fem.Mesh(1e-6 * m.points, m.triangles)  # a square micrometre
    np.testing.assert_allclose(small.areas.sum(), 1e-12)
    for size in (1.0, 1e-6):
        with pytest.raises(ValueError, match="degenerate"):  # three points in a line
            fem.Mesh(size * np.array([[0, 0], [0.1, 0.3], [0.2, 0.6]]), [[0, 1, 2]])
    with pytest.raises(ValueError):
        fem.Mesh(np.zeros((3, 2)), [[0, 1, 2]])  # degenerate
    with pytest.raises(ValueError):
        fem.Mesh([[0, 0], [1, 0], [0, 1], [5, 5]], [[0, 1, 2]])  # unused node


# --------------------------------------------------------------------------
# Elements and assembly
# --------------------------------------------------------------------------


def test_local_stiffness_is_symmetric_with_zero_row_sums_and_cot_formula() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        V = rng.uniform(-1, 1, (3, 2))
        K = fem.p1_local_stiffness(V)
        np.testing.assert_allclose(K, K.T, atol=1e-12)
        np.testing.assert_allclose(K.sum(axis=1), 0, atol=1e-10)
        assert np.all(np.linalg.eigvalsh(K) > -1e-10)
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            a, b = V[i] - V[k], V[j] - V[k]
            cot = (a @ b) / abs(a[0] * b[1] - a[1] * b[0])
            assert K[i, j] == pytest.approx(-cot / 2)
    # the reference triangle
    np.testing.assert_allclose(
        fem.p1_local_stiffness([[0, 0], [1, 0], [0, 1]]),
        [[1, -0.5, -0.5], [-0.5, 0.5, 0], [-0.5, 0, 0.5]],
    )


def test_local_mass_integrates_products_of_barycentrics() -> None:
    V = np.array([[0.0, 0.0], [2.0, 0.0], [0.5, 1.5]])
    M = fem.p1_local_mass(V)
    area = 1.5
    np.testing.assert_allclose(M.sum(), area)
    assert M[0, 0] == pytest.approx(area / 6) and M[0, 1] == pytest.approx(area / 12)


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_triangle_rules_are_exact_to_their_degree(degree) -> None:
    bary, w = fem.TRIANGLE_RULES[degree]
    assert w.sum() == pytest.approx(1.0)
    # integral over the reference triangle of l1^a l2^b = a! b! 2 / (a + b + 2)!
    from math import factorial

    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            exact = factorial(a) * factorial(b) * 2 / factorial(a + b + 2)
            got = 0.5 * np.sum(w * bary[:, 0] ** a * bary[:, 1] ** b) * 2
            assert got == pytest.approx(exact, rel=1e-12), (a, b)


def test_assembled_matrices_match_a_scipy_reference_and_identities() -> None:
    from scipy.sparse import coo_matrix

    m = fem.refine_uniform(fem.l_shape_mesh(2))
    K = fem.stiffness_matrix(m)
    G, area = fem.p1_gradients(m.points, m.triangles)
    local = area[:, None, None] * G @ G.transpose(0, 2, 1)
    rows = np.repeat(m.triangles, 3, axis=1).ravel()
    cols = np.tile(m.triangles, (1, 3)).ravel()
    ref = coo_matrix((local.ravel(), (rows, cols)), shape=K.shape).toarray()
    np.testing.assert_allclose(K.to_dense(), ref, atol=1e-12)
    assert K.is_symmetric()
    np.testing.assert_allclose(K(np.ones(m.n_nodes)), 0, atol=1e-12)
    M = fem.mass_matrix(m)
    assert M.to_dense().sum() == pytest.approx(3.0)
    # K x = 0 for linear functions on interior rows (consistency)
    lin = 2 * m.points[:, 0] - m.points[:, 1]
    np.testing.assert_allclose(K(lin)[m.free], 0, atol=1e-12)
    # the stencil of a uniform square mesh is the 5-point stencil
    sq = fem.square_mesh(8)
    Kff = fem.stiffness_matrix(sq).submatrix(sq.free)
    from numprog.part1.ch06_iterative_methods.sparse import poisson_2d_csr

    np.testing.assert_allclose(
        Kff.to_dense(), poisson_2d_csr(7).to_dense() / 64, atol=1e-12
    )


def test_assemble_checks_dofs() -> None:
    m = fem.square_mesh(2)
    local = np.zeros((m.n_triangles, 3, 3))
    with pytest.raises(ValueError, match="dofs must have shape"):
        fem.assemble(m, local, dofs=m.triangles.ravel())
    with pytest.raises(ValueError, match="n_dofs"):
        fem.assemble(m, local, n_dofs=m.n_nodes - 1)
    with pytest.raises(ValueError, match="n_dofs"):
        fem.assemble(m, local, dofs=m.triangles - 1)


def test_load_vector_integrates_f() -> None:
    m = fem.square_mesh(5)
    F = fem.load_vector(m, lambda X: X[:, 0] * X[:, 1] ** 2)
    assert F.sum() == pytest.approx(1 / 6)  # the hats sum to 1


def test_submatrix() -> None:
    A = CSRMatrix.from_dense(np.arange(16.0).reshape(4, 4))
    np.testing.assert_allclose(A.submatrix([1, 3]).to_dense(), [[5, 7], [13, 15]])
    np.testing.assert_allclose(A.submatrix([0], [2, 1]).to_dense(), [[2, 1]])
    with pytest.raises(ValueError):
        A.submatrix([0, 0])
    with pytest.raises(ValueError):
        A.submatrix([4])


# --------------------------------------------------------------------------
# Solving and convergence
# --------------------------------------------------------------------------


def test_manufactured_solution_converges_with_l2_order_2_and_h1_order_1() -> None:
    u, f, g = fem.sine_solution()
    hs, l2, h1, its = [], [], [], []
    for n in (4, 8, 16, 32):
        m = fem.square_mesh(n)
        r = fem.solve_poisson(m, f)
        hs.append(m.h)
        l2.append(fem.l2_error(m, r.u, u))
        h1.append(fem.h1_error(m, r.u, g))
        its.append(r.iterations)
    assert viz.empirical_order(hs, l2) == pytest.approx(2, abs=0.1)
    assert viz.empirical_order(hs, h1) == pytest.approx(1, abs=0.1)
    # kappa ~ h^-2, so CG needs O(1/h) iterations: about double per refinement
    assert 1.6 < its[-1] / its[-2] < 2.5


def test_linear_solutions_are_reproduced_exactly() -> None:
    def g(X):
        return 1 + 2 * X[:, 0] - 3 * X[:, 1]

    m = fem.refine_uniform(fem.l_shape_mesh(2))
    for solver in fem.SOLVERS:
        r = fem.solve_poisson(m, lambda X: 0 * X[:, 0], g, solver=solver)
        np.testing.assert_allclose(r.u, g(m.points), atol=1e-8)
    assert (
        fem.solve_poisson(m, lambda X: 0 * X[:, 0], g, solver="dense").iterations == 0
    )


def test_solution_matches_scipy_sparse_solve() -> None:
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve

    m = fem.refine_uniform(fem.l_shape_mesh(3))
    r = fem.solve_poisson(m, lambda X: 1.0 + 0 * X[:, 0], tol=1e-13)
    K = fem.stiffness_matrix(m).to_dense()[np.ix_(m.free, m.free)]
    F = fem.load_vector(m, lambda X: 1.0 + 0 * X[:, 0])[m.free]
    np.testing.assert_allclose(r.u[m.free], spsolve(csr_matrix(K), F), atol=1e-10)


def test_variable_coefficient_and_jacobi_preconditioning() -> None:
    m = fem.square_mesh(16)
    kappa = lambda X: np.where(X[:, 0] < 0.5, 1.0, 100.0)  # noqa: E731
    f = lambda X: 1.0 + 0 * X[:, 0]  # noqa: E731
    plain = fem.solve_poisson(m, f, kappa=kappa)
    prec = fem.solve_poisson(m, f, kappa=kappa, solver="pcg_jacobi")
    np.testing.assert_allclose(plain.u, prec.u, atol=1e-8)
    assert prec.iterations < plain.iterations


def test_cg_reports_convergence() -> None:
    mesh = fem.square_mesh(6)
    f = lambda X: np.ones(len(X))  # noqa: E731
    for solver in ("cg", "pcg_jacobi"):
        assert fem.solve_poisson(mesh, f, solver=solver).converged
        # three steps cannot reach 1e-10 (CG needs O(1/h) of them)
        bad = fem.solve_poisson(mesh, f, solver=solver, maxiter=3)
        assert not bad.converged and bad.iterations == 3
    assert fem.solve_poisson(mesh, f, solver="dense").converged


def test_galerkin_orthogonality_and_best_approximation() -> None:
    # K (u_I - u_h) is orthogonal... check the energy error of u_h is below the
    # energy error of the nodal interpolant (Cea's lemma, constant 1)
    u, f, g = fem.sine_solution()
    m = fem.square_mesh(8)
    r = fem.solve_poisson(m, f)
    interp = u(m.points)
    assert fem.h1_error(m, r.u, g) <= fem.h1_error(m, interp, g) + 1e-12


# --------------------------------------------------------------------------
# Adaptivity
# --------------------------------------------------------------------------


def test_refine_marked_is_conforming_and_bisects_the_marked_triangles() -> None:
    m = fem.l_shape_mesh(2)
    r = fem.refine_marked(m, [0])
    assert r.n_triangles > m.n_triangles
    assert r.areas.sum() == pytest.approx(3.0)
    # conforming: Euler's formula holds and no node lies inside an edge
    assert r.n_nodes - len(r.edges) + r.n_triangles == 1
    for a, b in r.edges:
        p, q = r.points[a], r.points[b]
        t = (r.points - p) @ (q - p) / ((q - p) @ (q - p))
        inside = (t > 1e-9) & (t < 1 - 1e-9)
        dist = np.linalg.norm(p + t[:, None] * (q - p) - r.points, axis=1)
        assert not np.any(inside & (dist < 1e-9))
    # bisecting every triangle twice divides the areas by 4, like one uniform level
    all2 = fem.refine_marked(fem.refine_marked(m, np.arange(m.n_triangles)),
                             np.arange(2 * m.n_triangles))  # fmt: skip
    np.testing.assert_allclose(all2.areas, m.areas[0] / 4)


def test_bisection_keeps_the_angles_bounded() -> None:
    m = fem.square_mesh(2)
    for _ in range(12):
        m = fem.refine_marked(m, [0, m.n_triangles - 1])
    P = m.points[m.triangles]
    e = [np.linalg.norm(P[:, i] - P[:, (i + 1) % 3], axis=1) for i in range(3)]
    ratio = np.max(e, axis=0) / np.min(e, axis=0)
    assert ratio.max() <= np.sqrt(2) + 1e-9  # only right isosceles triangles


def test_four_similarity_classes_per_initial_triangle() -> None:
    # four different triangles around one inner node, everything bisected
    P = np.array([[0, 0], [1, 0], [1.1, 0.9], [-0.2, 1], [0.45, 0.35]])
    T = fem.label_longest_edge(P, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    m = fem.Mesh(P, T)

    def shapes(mesh):
        Q = mesh.points[mesh.triangles]
        e = np.sort([np.linalg.norm(Q[:, i] - Q[:, (i + 1) % 3], axis=1)
                     for i in range(3)], axis=0)  # fmt: skip
        return {tuple(np.round(s, 6)) for s in (e[:2] / e[2]).T}

    seen = shapes(m)
    for _ in range(6):
        m = fem.refine_marked(m, np.arange(m.n_triangles))
        seen |= shapes(m)
    assert 4 < len(seen) <= 4 * len(T)


def test_dorfler_marking() -> None:
    eta = np.array([3.0, 1.0, 2.0, 0.5])
    np.testing.assert_array_equal(fem.dorfler_marking(eta, 0.5), [0])
    np.testing.assert_array_equal(fem.dorfler_marking(eta, 0.9), [0, 2])
    assert len(fem.dorfler_marking(eta, 1.0)) == 4
    with pytest.raises(ValueError):
        fem.dorfler_marking(eta, 0.0)


def test_estimator_is_reliable_and_efficient_on_the_smooth_problem() -> None:
    u, f, g = fem.sine_solution()
    ratios = []
    for n in (4, 8, 16, 32):
        m = fem.square_mesh(n)
        r = fem.solve_poisson(m, f)
        eta = np.sqrt(np.sum(fem.residual_estimator(m, r.u, f) ** 2))
        ratios.append(eta / fem.h1_error(m, r.u, g))
    assert 1 < min(ratios) and max(ratios) < 10  # bounded effectivity
    assert max(ratios) / min(ratios) < 1.5  # and stable under refinement


def test_adaptive_beats_uniform_on_the_l_shape() -> None:
    ul, gl = fem.l_shape_solution()

    def zero(X):
        return 0 * X[:, 0]

    steps = fem.adaptive_poisson(fem.l_shape_mesh(2), zero, ul, steps=14)
    dofs = np.array([s.result.dofs for s in steps])
    err = np.array([fem.h1_error(s.result.mesh, s.result.u, gl) for s in steps])
    rate_adaptive = viz.empirical_order(1.0 / dofs[4:], err[4:])
    m, ud, ue = fem.l_shape_mesh(2), [], []
    for _ in range(4):
        r = fem.solve_poisson(m, zero, ul)
        ud.append(r.dofs)
        ue.append(fem.h1_error(m, r.u, gl))
        m = fem.refine_uniform(m)
    rate_uniform = viz.empirical_order(1.0 / np.array(ud), ue)
    assert rate_uniform == pytest.approx(1 / 3, abs=0.08)
    assert rate_adaptive > 0.42
    # at equal unknowns adaptive is clearly better
    assert np.interp(np.log(ud[-1]), np.log(dofs), np.log(err)) < np.log(ue[-1]) - 0.4
    # the singularity attracts the refinement: tiny triangles at the corner,
    # coarse ones far away
    last = steps[-1].result.mesh
    r = np.linalg.norm(last.points[last.triangles].mean(axis=1), axis=1)
    assert r[np.argmin(last.areas)] < 0.05
    assert last.diameters[r < 0.1].mean() < last.diameters[r > 0.8].mean() / 5


def test_grading_recovers_the_rate_for_a_logarithmic_singularity() -> None:
    # u = -x ln x: u' = -ln x - 1 is infinite at 0 but square integrable
    t, w = np.polynomial.legendre.leggauss(40)

    def h1_error(n: int, grading: float) -> float:
        x = fem.mesh_1d(n, grading)
        slope = np.diff(fem.solve_poisson_1d(x, lambda s: 1 / s)) / np.diff(x)
        a, h = x[:-1, None], np.diff(x)[:, None]
        X = a + h * (1 + t) / 2
        return float(np.sqrt(np.sum(h / 2 * w * (slope[:, None] + np.log(X) + 1) ** 2)))

    def rate(grading: float) -> float:
        return float(np.log2(h1_error(64, grading) / h1_error(128, grading)))

    assert rate(1.0) == pytest.approx(0.5, abs=0.03)
    assert 0.88 < rate(2.0) < 0.97  # one, up to a logarithm
    assert rate(3.0) == pytest.approx(1.0, abs=0.02)
