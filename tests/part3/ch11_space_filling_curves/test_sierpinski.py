"""Tests for numprog.part3.ch11_space_filling_curves.sierpinski (chapter 11)."""

import numpy as np
import pytest

from numprog import viz
from numprog.part2.ch16_finite_elements import fem
from numprog.part3.ch11_space_filling_curves import partition as pt
from numprog.part3.ch11_space_filling_curves import sierpinski as sp


def _uniform(coarse: fem.Mesh, rounds: int) -> fem.Mesh:
    mesh = coarse
    for _ in range(rounds):
        mesh = fem.refine_marked(mesh, np.arange(mesh.n_triangles))
    return mesh


def _adaptive_l(rounds: int = 8) -> fem.Mesh:
    """Bisection refinement graded towards the re-entrant corner."""
    mesh = _uniform(sp.l_shape_macro(), 2)
    for _ in range(rounds):
        c = mesh.points[mesh.triangles].mean(axis=1)
        r = np.linalg.norm(c, axis=1)
        mesh = fem.refine_marked(mesh, np.flatnonzero(r < 2.0 * mesh.diameters))
    return mesh


def _shared_edges(mesh: fem.Mesh, order: np.ndarray) -> np.ndarray:
    """Number of edges shared by consecutive triangles along order."""
    TE = mesh.triangle_edges[order]
    pairs = zip(TE[:-1], TE[1:], strict=True)
    return np.array([len(set(a) & set(b)) for a, b in pairs])


# --------------------------------------------------------------------------
# Coarse meshes
# --------------------------------------------------------------------------


def test_macros_chain_and_the_fem_l_shape_does_not() -> None:
    sq = sp.square_macro()
    np.testing.assert_array_equal(sp.root_entries(sq), [3, 0])  # (1,1) then (0,0)
    L = sp.l_shape_macro()
    assert np.allclose(L.areas.sum(), 3.0)
    e = sp.root_entries(L)
    assert np.all(e[0::2] == 0)  # each square is entered at the corner
    with pytest.raises(ValueError):
        sp.root_entries(fem.l_shape_mesh(1))
    with pytest.raises(ValueError):
        sp.root_entries(fem.square_mesh(2))
    with pytest.raises(ValueError):
        sp.root_entries("mesh")  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Traversal
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rounds", [0, 1, 2, 5, 8])
def test_uniform_square_curve_is_edge_connected(rounds) -> None:
    coarse = sp.square_macro()
    mesh = _uniform(coarse, rounds)
    c = sp.sierpinski_order(mesh, coarse)
    assert mesh.n_triangles == 2 * 2**rounds
    np.testing.assert_array_equal(np.sort(c.order), np.arange(mesh.n_triangles))
    np.testing.assert_array_equal(c.level, rounds)
    if rounds:
        assert np.all(_shared_edges(mesh, c.order) == 1)
    np.testing.assert_array_equal(c.exit[:-1], c.entry[1:])
    T = mesh.triangles[c.order]
    assert np.all(np.any(T == c.entry[:, None], axis=1))
    assert np.all(np.any(T == c.exit[:, None], axis=1))
    # the classical curve is closed: it ends where it starts, at (1, 1)
    np.testing.assert_array_equal(mesh.points[c.entry[0]], [1.0, 1.0])
    np.testing.assert_array_equal(mesh.points[c.exit[-1]], [1.0, 1.0])


def test_adaptive_l_shape_curve_is_edge_connected() -> None:
    coarse = sp.l_shape_macro()
    mesh = _adaptive_l()
    c = sp.sierpinski_order(mesh, coarse)
    assert c.level.max() - c.level.min() >= 6  # really adaptive
    np.testing.assert_array_equal(np.sort(c.order), np.arange(mesh.n_triangles))
    np.testing.assert_array_equal(c.rank[c.order], np.arange(mesh.n_triangles))
    assert np.all(_shared_edges(mesh, c.order) == 1)
    np.testing.assert_array_equal(c.exit[:-1], c.entry[1:])
    # fem's own output order is not a continuous curve
    assert np.any(_shared_edges(mesh, np.arange(mesh.n_triangles)) == 0)
    # leaf areas halve per level: area = coarse area / 2^level
    np.testing.assert_allclose(mesh.areas[c.order], 0.5 / 2.0**c.level)


def test_curve_follows_the_estimator_driven_adaptive_loop() -> None:
    coarse = sp.l_shape_macro()
    start = _uniform(coarse, 2)  # the macro itself has no interior nodes
    u, _ = fem.l_shape_solution()
    steps = fem.adaptive_poisson(start, lambda X: 0.0 * X[:, 0], u, steps=7)
    mesh = steps[-1].result.mesh
    c = sp.sierpinski_order(mesh, coarse)
    np.testing.assert_array_equal(np.sort(c.order), np.arange(mesh.n_triangles))
    assert np.all(_shared_edges(mesh, c.order) == 1)
    np.testing.assert_array_equal(c.exit[:-1], c.entry[1:])


def test_traversal_rejects_meshes_that_are_not_refinements() -> None:
    coarse = sp.l_shape_macro()
    with pytest.raises(ValueError):  # same domain, other diagonals
        sp.sierpinski_order(fem.l_shape_mesh(2), coarse)
    with pytest.raises(ValueError):  # red refinement breaks the tree
        sp.sierpinski_order(fem.refine_uniform(coarse), coarse)
    with pytest.raises(ValueError):
        sp.sierpinski_order(fem.square_mesh(1), coarse)
    with pytest.raises(ValueError):
        sp.sierpinski_order(None, coarse)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Partitioning
# --------------------------------------------------------------------------


def test_dual_edges_match_shared_mesh_edges() -> None:
    mesh = _uniform(sp.l_shape_macro(), 3)
    D = sp.dual_edges(mesh)
    assert len(D) == int((~mesh.boundary_edge).sum())
    TE = mesh.triangle_edges
    for s, t in D[:50]:
        assert s < t and len(set(TE[s]) & set(TE[t])) == 1


@pytest.mark.parametrize("p", [2, 4, 7])
def test_curve_partition_beats_random_partitions(p) -> None:
    coarse = sp.l_shape_macro()
    mesh = _adaptive_l()
    parts = sp.sierpinski_partition(mesh, coarse, p)
    D = sp.dual_edges(mesh)
    q = pt.partition_quality(parts, D)
    m = mesh.n_triangles
    assert q.imbalance <= 1 + p / m + 1e-12
    rng = np.random.default_rng(0)
    random_cuts = [
        pt.partition_quality(parts[rng.permutation(m)], D).edge_cut for _ in range(10)
    ]
    assert q.edge_cut <= min(random_cuts)
    assert q.edge_cut < 0.2 * min(random_cuts)
    # every part is a contiguous piece of an edge-connected curve: connected
    curve = sp.sierpinski_order(mesh, coarse)
    assert np.all(np.diff(parts[curve.order]) >= 0)


def test_curve_cut_grows_like_sqrt_of_mesh_size() -> None:
    coarse = sp.square_macro()
    sizes, cuts = [], []
    for rounds in (6, 8, 10, 12):
        mesh = _uniform(coarse, rounds)
        parts = sp.sierpinski_partition(mesh, coarse, 8)
        sizes.append(mesh.n_triangles)
        cuts.append(pt.partition_quality(parts, sp.dual_edges(mesh)).edge_cut)
    slope = viz.empirical_order(sizes, cuts)
    assert 0.4 < slope < 0.6


def test_weighted_partition_balances_work() -> None:
    coarse = sp.l_shape_macro()
    mesh = _adaptive_l(4)
    w = mesh.areas  # equal area instead of equal count
    parts = sp.sierpinski_partition(mesh, coarse, 3, weights=w)
    q = pt.partition_quality(parts, sp.dual_edges(mesh), weights=w)
    assert q.imbalance <= 1 + 3 * w.max() / w.sum() + 1e-12
    with pytest.raises(ValueError):
        sp.sierpinski_partition(mesh, coarse, 3, weights=w[:-1])
    with pytest.raises(ValueError):
        sp.sierpinski_partition(mesh, coarse, 0)
