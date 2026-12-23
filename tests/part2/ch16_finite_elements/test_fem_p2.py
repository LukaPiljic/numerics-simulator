"""Tests for numprog.part2.ch16_finite_elements.fem_p2 (P2, isoparametric map)."""

from math import factorial

import numpy as np
import pytest

from numprog import viz
from numprog.part2.ch16_finite_elements import fem
from numprog.part2.ch16_finite_elements import fem_p2 as p2

REF = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
NODES6 = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0.5], [0, 0.5], [0.5, 0]], dtype=float)
MONO = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]  # x^a y^b


def _monomial_reference() -> tuple[np.ndarray, np.ndarray]:
    """Exact P2 stiffness and mass on the reference triangle, from the
    monomial basis and integral x^a y^b = a! b! / (a + b + 2)!."""

    def integral(a: int, b: int) -> float:
        return factorial(a) * factorial(b) / factorial(a + b + 2)

    V = np.array([[x**a * y**b for a, b in MONO] for x, y in NODES6])
    C = np.linalg.inv(V)  # column j: monomial coefficients of N_j
    mass = np.array([[integral(a1 + a2, b1 + b2) for a2, b2 in MONO]
                     for a1, b1 in MONO])  # fmt: skip
    stiff = np.zeros((6, 6))
    for i, (a1, b1) in enumerate(MONO):
        for j, (a2, b2) in enumerate(MONO):
            s = 0.0
            if a1 and a2:
                s += a1 * a2 * integral(a1 + a2 - 2, b1 + b2)
            if b1 and b2:
                s += b1 * b2 * integral(a1 + a2, b1 + b2 - 2)
            stiff[i, j] = s
    return C.T @ stiff @ C, C.T @ mass @ C


def test_shape_functions_are_a_nodal_basis() -> None:
    bary = np.column_stack([1 - NODES6.sum(axis=1), NODES6])
    np.testing.assert_allclose(p2.p2_shape(bary), np.eye(6), atol=1e-15)
    rng = np.random.default_rng(0)
    L = rng.dirichlet(np.ones(3), size=20)
    np.testing.assert_allclose(p2.p2_shape(L).sum(axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(p2.p2_shape_gradients(L).sum(axis=1), 0.0, atol=1e-13)
    # gradients against central differences in xi
    xi, d = L[:, 1:], 1e-6
    for b in range(2):
        e = np.zeros(2)
        e[b] = d

        def at(z):
            return p2.p2_shape(np.column_stack([1 - z.sum(axis=1), z]))

        fd = (at(xi + e) - at(xi - e)) / (2 * d)
        np.testing.assert_allclose(p2.p2_shape_gradients(L)[:, :, b], fd, atol=1e-8)


def test_local_matrices_match_the_monomial_reference() -> None:
    K, M = _monomial_reference()
    np.testing.assert_allclose(p2.p2_local_stiffness(REF), K, atol=1e-13)
    np.testing.assert_allclose(p2.p2_local_stiffness(REF, degree=2), K, atol=1e-13)
    np.testing.assert_allclose(p2.p2_local_mass(REF), M, atol=1e-13)
    np.testing.assert_allclose(p2.p2_local_stiffness(NODES6), K, atol=1e-13)


def test_local_matrices_transform_with_the_affine_map() -> None:
    V = np.array([[0.3, -0.2], [1.7, 0.4], [0.1, 1.1]])
    K, M = p2.p2_local_stiffness(V), p2.p2_local_mass(V)
    area = fem.Mesh(V, np.array([[0, 1, 2]])).areas[0]
    assert M.sum() == pytest.approx(area, rel=1e-13)
    np.testing.assert_allclose(
        M.sum(axis=1)[:3], 0.0, atol=1e-14
    )  # vertex N integrate to 0
    np.testing.assert_allclose(M.sum(axis=1)[3:], area / 3, rtol=1e-13)
    np.testing.assert_allclose(K.sum(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(K, K.T, atol=1e-14)
    assert np.sum(np.linalg.eigvalsh(K) < 1e-12) == 1  # only the constants
    # u^T K u = integral |grad u|^2 for nodal values of a polynomial
    nodes = p2._element_nodes(V)
    lin = 2 * nodes[:, 0] - 3 * nodes[:, 1] + 1
    assert lin @ K @ lin == pytest.approx(13 * area, rel=1e-12)
    # |grad x^2|^2 = 4 x^2, and integral x^2 = A/6 (sum x_i^2 + sum_(i<j) x_i x_j)
    sq = nodes[:, 0] ** 2
    x = V[:, 0]
    ix2 = area / 6 * (np.sum(x**2) + x[0] * x[1] + x[0] * x[2] + x[1] * x[2])
    assert sq @ K @ sq == pytest.approx(4 * ix2, rel=1e-12)


def test_isoparametric_jacobian_is_the_affine_map_for_straight_sides() -> None:
    V = np.array([[0.3, -0.2], [1.7, 0.4], [0.1, 1.1]])
    L = np.random.default_rng(1).dirichlet(np.ones(3), size=5)
    J = p2.isoparametric_jacobian(p2._element_nodes(V), L)
    A = np.column_stack([V[1] - V[0], V[2] - V[0]])
    np.testing.assert_allclose(J[0], np.broadcast_to(A, (5, 2, 2)), atol=1e-14)
    # a curved edge: J matches central differences of the map
    nodes = p2._element_nodes(V)
    nodes[3] += [0.1, 0.15]
    J = p2.isoparametric_jacobian(nodes, L)[0]
    d = 1e-6
    for b in range(2):
        e = np.zeros(3)
        e[b + 1], e[0] = d, -d
        fd = p2.isoparametric_points(nodes, L + e) - p2.isoparametric_points(
            nodes, L - e
        )
        np.testing.assert_allclose(J[:, :, b], fd[0] / (2 * d), atol=1e-8)


def test_p2_mesh_counts_and_boundary() -> None:
    m = fem.square_mesh(4)
    q = p2.p2_mesh(m)
    assert q.n_dofs == 9 * 9  # P2 on n x n squares = P1 on 2n x 2n
    assert len(q.free) == 7 * 7
    B = q.points[q.boundary]  # every boundary node lies on a side of the square
    np.testing.assert_allclose(B.min(axis=1) * (1 - B).min(axis=1), 0, atol=1e-15)
    assert np.all(q.points[q.free].min(axis=1) * (1 - q.points[q.free]).min(axis=1) > 0)
    assert p2.p2_mass_matrix(q).to_dense().sum() == pytest.approx(1.0, rel=1e-13)


def test_p2_matrix_row_lengths() -> None:
    m = fem.square_mesh(32)
    rows = np.diff(p2.p2_stiffness_matrix(p2.p2_mesh(m)).indptr)
    assert rows[: m.n_nodes].max() == 19 and rows[m.n_nodes :].max() == 9
    assert 11 < rows.mean() < 11.5  # the boundary rows are shorter


def test_p2_reproduces_quadratics_exactly() -> None:
    def u(X):
        return X[..., 0] ** 2 - 2 * X[..., 0] * X[..., 1] + 3 * X[..., 1] ** 2

    res = p2.solve_poisson_p2(
        fem.square_mesh(4), lambda X: -8.0 + 0 * X[..., 0], u, solver="dense"
    )
    np.testing.assert_allclose(res.u, u(res.p2.points), atol=1e-12)


@pytest.mark.parametrize("solver", ["cg", "pcg_jacobi"])
def test_p2_convergence_orders(solver: str) -> None:
    u, f, grad = fem.sine_solution()
    hs, l2, h1 = [], [], []
    for n in (4, 8, 16):
        res = p2.solve_poisson_p2(fem.square_mesh(n), f, solver=solver)
        hs.append(1 / n)
        l2.append(p2.p2_l2_error(res.p2, res.u, u))
        h1.append(p2.p2_h1_error(res.p2, res.u, grad))
    assert viz.empirical_order(hs, l2) == pytest.approx(3.0, abs=0.2)
    assert viz.empirical_order(hs, h1) == pytest.approx(2.0, abs=0.2)
    # P2 beats P1 on the same mesh by a wide margin
    r1 = fem.solve_poisson(fem.square_mesh(16), f)
    assert l2[-1] < fem.l2_error(r1.mesh, r1.u, u) / 20


def test_quarter_disk_area_orders() -> None:
    hs, straight, curved = [], [], []
    for n in (2, 4, 8, 16):
        mesh = p2.quarter_disk_mesh(n)
        r = np.linalg.norm(mesh.points[mesh.boundary], axis=1)
        assert np.all(
            (np.abs(r - 1) < 1e-14) | (mesh.points[mesh.boundary].min(axis=1) == 0)
        )
        hs.append(1 / n)
        straight.append(abs(p2.p2_area(p2.p2_mesh(mesh)) - np.pi / 4))
        curved.append(
            abs(p2.p2_area(p2.p2_mesh(mesh, p2.project_to_unit_circle)) - np.pi / 4)
        )
        assert straight[-1] == pytest.approx(
            abs(mesh.areas.sum() - np.pi / 4), rel=1e-10
        )
    assert viz.empirical_order(hs, straight) == pytest.approx(2.0, abs=0.2)
    assert viz.empirical_order(hs, curved) == pytest.approx(4.0, abs=0.35)


def test_curved_boundary_restores_p2_order_on_the_quarter_disk() -> None:
    # u = 1 - r^2: -lap u = 4, u = 0 on the arc. Imposing u = 0 at the arc
    # nodes puts the chord midpoints of a straight mesh at the wrong value
    # (the domain is off by O(h^2)), which caps P2 at L2 order 2; with the
    # midpoints on the arc the isoparametric elements recover order >= 3.
    def u(X):
        return 1 - X[..., 0] ** 2 - X[..., 1] ** 2

    def g(X):
        on_arc = (X[..., 0] > 1e-14) & (X[..., 1] > 1e-14)
        return np.where(on_arc, 0.0, u(X))

    hs = [1 / 4, 1 / 8, 1 / 16]
    orders = {}
    for curved in (False, True):
        errs = []
        for h in hs:
            bmap = p2.project_to_unit_circle if curved else None
            q = p2.p2_mesh(p2.quarter_disk_mesh(round(1 / h)), bmap)
            res = p2.solve_poisson_p2(q, lambda X: 4.0 + 0 * X[..., 0], g)
            errs.append(p2.p2_l2_error(q, res.u, u))
        orders[curved] = viz.empirical_order(hs, errs)
    assert orders[False] == pytest.approx(2.0, abs=0.25)
    assert orders[True] > 2.9


def test_cg_reports_convergence() -> None:
    mesh = fem.square_mesh(3)
    f = lambda X: np.ones(len(X))  # noqa: E731
    assert p2.solve_poisson_p2(mesh, f).converged
    bad = p2.solve_poisson_p2(mesh, f, maxiter=3)
    assert not bad.converged and bad.iterations == 3


def test_validation() -> None:
    with pytest.raises(ValueError, match="nodes"):
        p2.p2_local_stiffness(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="det J"):
        p2.p2_local_stiffness(
            np.array([[0, 0], [1, 0], [0, 1], [-1, -1], [0, 0.5], [0.5, 0]])
        )
    with pytest.raises(ValueError, match="degree"):
        p2.p2_local_mass(REF, degree=3)
    with pytest.raises(ValueError, match="bary"):
        p2.p2_shape(np.ones((2, 2)))
    with pytest.raises(ValueError, match="solver"):
        p2.solve_poisson_p2(fem.square_mesh(2), lambda X: 0 * X[..., 0], solver="lu")
    with pytest.raises(ValueError, match="boundary_map"):
        p2.p2_mesh(fem.square_mesh(2), lambda X: X[:, :1])
    q = p2.p2_mesh(fem.square_mesh(2))
    with pytest.raises(ValueError, match="u must"):
        p2.p2_l2_error(q, np.zeros(3), lambda X: 0 * X[..., 0])
    with pytest.raises(ValueError, match="n must"):
        p2.quarter_disk_mesh(0)


def test_default_tolerance_is_reached_on_a_fine_mesh() -> None:
    def f(X):
        return 2 * np.pi**2 * np.prod(np.sin(np.pi * X), axis=-1)

    res = p2.solve_poisson_p2(fem.square_mesh(64), f, maxiter=1000)
    assert res.converged
