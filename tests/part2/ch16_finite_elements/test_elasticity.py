"""Tests for numprog.part2.ch16_finite_elements.elasticity (plane strain, P1)."""

import numpy as np
import pytest

from numprog import viz
from numprog.part2.ch16_finite_elements import elasticity as el
from numprog.part2.ch16_finite_elements import fem


def test_material_matrix_is_hookes_law() -> None:
    E, nu = 2.0, 0.3
    D = el.plane_strain_matrix(E, nu)
    c = E / ((1 + nu) * (1 - 2 * nu))
    ref = c * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])
    np.testing.assert_allclose(D, ref, rtol=1e-14)
    _, mu = el.lame_parameters(E, nu)
    assert mu == pytest.approx(E / (2 * (1 + nu)))
    assert el.lame_parameters(E, 0.4999)[0] / el.lame_parameters(E, 0.4999)[1] > 1e3


def test_rigid_body_modes_span_the_kernel() -> None:
    mesh = el.rectangle_mesh(4, 3, 2.0, 1.0)
    K = el.elasticity_stiffness(mesh, 1.0, 0.3)
    Kd = K.to_dense()
    np.testing.assert_allclose(Kd, Kd.T, atol=1e-13)
    lam = np.linalg.eigvalsh(Kd)
    zero = np.abs(lam) < 1e-10 * lam.max()
    assert zero.sum() == 3  # exactly three zero eigenvalues before supports
    assert lam[~zero].min() > 0
    R = el.rigid_body_modes(mesh)
    np.testing.assert_allclose(R @ Kd, 0.0, atol=1e-12)
    assert np.linalg.matrix_rank(R) == 3


def test_patch_test_reproduces_a_linear_displacement() -> None:
    # u = (a x + b y, c x + d y) has constant strain: with it imposed on the
    # boundary and no body force, the P1 solution is exact at every node
    mesh = fem.refine_marked(el.rectangle_mesh(3, 3), [0, 5, 7])  # an irregular mesh
    a, b, c, d = 0.01, -0.02, 0.03, 0.005
    x, y = mesh.points[:, 0], mesh.points[:, 1]
    exact = np.column_stack([a * x + b * y, c * x + d * y])
    K = el.elasticity_stiffness(mesh, 1.0, 0.25).to_dense()
    free = np.flatnonzero(np.repeat(~mesh.boundary, 2))
    fixed = np.flatnonzero(np.repeat(mesh.boundary, 2))
    U = exact.ravel()
    np.testing.assert_allclose((K @ U)[free], 0.0, atol=1e-13)  # interior equilibrium
    rhs = -K[np.ix_(free, fixed)] @ U[fixed]
    np.testing.assert_allclose(
        np.linalg.solve(K[np.ix_(free, free)], rhs), U[free], atol=1e-13
    )


def test_load_vector_sums_to_the_total_force() -> None:
    mesh = el.rectangle_mesh(5, 2, 3.0, 0.5)
    F = el.elasticity_load(mesh, (0.2, -1.0))
    assert F[0::2].sum() == pytest.approx(0.2 * 1.5)
    assert F[1::2].sum() == pytest.approx(-1.0 * 1.5)
    G = el.elasticity_load(mesh, lambda X: np.column_stack([X[:, 0], 0 * X[:, 0]]))
    assert G[0::2].sum() == pytest.approx(0.5 * 3.0**2 / 2)  # integral of x
    np.testing.assert_allclose(G[1::2], 0.0)
    asked = []  # the documented cost: 6 quadrature points, once per component
    el.elasticity_load(mesh, lambda X: asked.append(len(X)) or np.zeros((len(X), 2)))
    assert sum(asked) == 12 * mesh.n_triangles


def test_cantilever_converges_to_beam_theory() -> None:
    ref = el.beam_tip_deflection(8.0, 1.0, 1.0, 0.3, 1e-3)
    hs, err = [], []
    for nx, ny in ((16, 2), (32, 4), (64, 8), (128, 16)):
        _, tip = el.cantilever(nx, ny, length=8.0, height=1.0, nu=0.3, q=1e-3)
        hs.append(1 / ny)
        err.append(abs(tip - ref) / ref)
    assert np.all(np.diff(err) < 0)  # P1 is too stiff and loosens monotonically
    assert err[-1] < 0.04
    assert viz.empirical_order(hs, err) > 1.2


def test_shear_term_and_dense_solver() -> None:
    eb = el.beam_tip_deflection(8.0, 1.0, 1.0, 0.3, 1e-3, shear=False)
    # Euler-Bernoulli: w L^4 / (8 E' I) with w = q h, E' = E / (1 - nu^2)
    assert eb == pytest.approx(1e-3 * 8.0**4 * 12 * (1 - 0.09) / 8)
    assert 1 < el.beam_tip_deflection(8.0, 1.0, 1.0, 0.3, 1e-3) / eb < 1.03  # slender
    r_cg, t_cg = el.cantilever(16, 2)
    r_d, t_d = el.cantilever(16, 2, solver="dense")
    assert t_cg == pytest.approx(t_d, rel=1e-8)
    assert r_d.iterations == 0 and r_cg.iterations > 0
    np.testing.assert_allclose(r_d.u[r_d.mesh.points[:, 0] == 0], 0.0)


def test_cg_reports_convergence() -> None:
    mesh = el.rectangle_mesh(4, 2, 2.0, 1.0)
    left = lambda X: X[:, 0] == 0  # noqa: E731
    ok = el.elasticity_2d(mesh, 1.0, 0.3, (0.0, -1.0), clamped=left)
    assert ok.converged
    for solver in ("cg", "pcg_jacobi"):
        bad = el.elasticity_2d(
            mesh, 1.0, 0.3, (0.0, -1.0), clamped=left, solver=solver, maxiter=3
        )
        assert not bad.converged and bad.iterations == 3


def test_p1_locks_as_nu_approaches_one_half() -> None:
    ratio = []
    for nu in (0.3, 0.45, 0.49, 0.499):
        _, tip = el.cantilever(32, 4, nu=nu, solver="dense")
        ratio.append(tip / el.beam_tip_deflection(8.0, 1.0, 1.0, nu, 1e-3))
    assert np.all(np.diff(ratio) < 0)
    assert ratio[0] > 0.7 and ratio[-1] < 0.15


def test_stress_of_uniaxial_tension() -> None:
    # bar pulled by a body force along x, clamped at x = 0: sigma_xx(x) = q (L - x)
    # is linear, so P1 (constant stress) is exact in the mean over each column
    mesh = el.rectangle_mesh(20, 2, 1.0, 0.1)
    res = el.elasticity_2d(mesh, 1.0, 0.0, (1.0, 0.0), clamped=mesh.points[:, 0] == 0)
    s = res.stress()
    c = mesh.points[mesh.triangles].mean(axis=1)
    np.testing.assert_allclose(s[:, 0], 1.0 - c[:, 0], atol=0.03)
    np.testing.assert_allclose(s[:, 2], 0.0, atol=0.02)
    np.testing.assert_allclose(res.deformed_points(0.0), mesh.points)


def test_validation() -> None:
    mesh = el.rectangle_mesh(2, 2)
    with pytest.raises(ValueError, match="nu"):
        el.elasticity_2d(mesh, 1.0, 0.5, (0.0, -1.0))
    with pytest.raises(ValueError, match="E"):
        el.plane_strain_matrix(0.0, 0.3)
    with pytest.raises(ValueError, match="f"):
        el.elasticity_load(mesh, (1.0, 2.0, 3.0))
    with pytest.raises(ValueError, match="clamp"):
        el.elasticity_2d(
            mesh, 1.0, 0.3, (0.0, -1.0), clamped=np.zeros(mesh.n_nodes, bool)
        )
    with pytest.raises(ValueError, match="solver"):
        el.elasticity_2d(mesh, 1.0, 0.3, (0.0, -1.0), solver="lu")
    with pytest.raises(ValueError, match="nx"):
        el.rectangle_mesh(0, 2)
    with pytest.raises(ValueError, match="local"):
        fem.assemble(
            mesh, np.zeros((mesh.n_triangles, 3, 3)), dofs=np.zeros((1, 6), int)
        )


def test_default_tolerance_is_reached_near_incompressibility() -> None:
    soft, stiff = (el.cantilever(64, 8, nu=nu)[0] for nu in (0.0, 0.499))
    assert soft.converged and stiff.converged
    assert stiff.iterations > 3 * soft.iterations
