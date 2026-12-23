"""Tests for numprog.viz."""

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from numprog.viz import (  # noqa: E402
    COLORS,
    empirical_order,
    loglog_reference,
    setup_style,
)


def test_setup_style_sets_defaults() -> None:
    setup_style()
    assert matplotlib.rcParams["axes.grid"] is True
    assert matplotlib.rcParams["axes.spines.top"] is False


@pytest.fixture
def restore_light():
    yield
    setup_style("light")


def _css_tokens(scope: str) -> dict[str, str]:
    """--nx-* colour tokens of notebooks/numerics.css in ':root' or '.dark-theme'."""
    import re
    from pathlib import Path

    css = (
        Path(__file__).resolve().parent.parent / "notebooks/numerics.css"
    ).read_text()
    block = re.search(re.escape(scope) + r"\s*\{([^}]*)\}", css).group(1)
    return dict(re.findall(r"--(nx-[\w-]+):\s*(#[0-9a-fA-F]{6})", block))


def test_light_palette_matches_css_tokens(restore_light) -> None:
    from numprog import viz

    setup_style("light")
    tokens = _css_tokens(":root")
    assert viz.TEXT == tokens["nx-text"]
    assert viz.TEXT_SECONDARY == tokens["nx-muted"]
    assert viz.SURFACE == tokens["nx-surface"]
    assert matplotlib.rcParams["figure.facecolor"] == viz.SURFACE  # opaque, flush


def test_dark_palette_matches_css_tokens_and_rebinds_roles(restore_light) -> None:
    from matplotlib.colors import to_rgba

    from numprog import viz

    setup_style("dark")
    tokens = _css_tokens(".dark-theme")
    assert viz.current_theme == "dark"
    assert viz.TEXT == tokens["nx-text"]
    assert viz.TEXT_SECONDARY == tokens["nx-muted"]
    assert viz.SURFACE == tokens["nx-surface"]
    assert viz.BLUE == tokens["nx-accent"]
    rc = matplotlib.rcParams
    assert to_rgba(rc["figure.facecolor"])[3] == 0  # the card shows through
    assert to_rgba(rc["axes.facecolor"])[3] == 0
    assert rc["text.color"] == rc["axes.labelcolor"] == viz.TEXT
    assert rc["xtick.color"] == viz.TEXT_SECONDARY
    assert rc["axes.prop_cycle"].by_key()["color"][0] == viz.BLUE
    # roles follow their slot (same dict object, so `from viz import COLORS` works)
    assert COLORS is viz.COLORS
    assert COLORS["stable"] == viz.BLUE
    assert COLORS["truth"] == viz.TEXT
    assert COLORS["dct"] == viz.VIOLET
    # no light-only neutral survives in the dark palette
    light = set(viz.THEMES["light"].values()) - set(viz.THEMES["dark"].values())
    assert not light & set(COLORS.values())


def test_every_role_has_a_slot_in_each_theme() -> None:
    from numprog import viz

    light = viz.THEMES["light"]
    covered = {v for k, v in light.items() if k not in ("background", "grid")}
    assert set(viz._LIGHT_COLORS.values()) <= covered
    for name, pal in viz.THEMES.items():
        assert set(pal) == set(light), name


def _contrast(a: str, b: str) -> float:
    from matplotlib.colors import to_rgb

    def lum(c: str) -> float:
        ch = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
              for x in to_rgb(c)]  # fmt: skip
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]

    hi, lo = sorted([lum(a), lum(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_text_and_series_are_readable_on_their_cards() -> None:
    from numprog import viz

    cards = {"light": ["#ffffff"], "dark": ["#1a1a18"]}
    cards["auto"] = cards["light"] + cards["dark"]  # must read on both
    for name, pal in viz.THEMES.items():
        for card in cards[name]:
            assert _contrast(pal["TEXT"], card) >= 4.0, (name, card)
            assert _contrast(pal["TEXT_SECONDARY"], card) >= 3.5, (name, card)
            for slot in ("BLUE", "ORANGE", "AQUA", "VIOLET"):
                assert _contrast(pal[slot], card) >= 2.5, (name, slot, card)


def test_switching_back_to_light_restores_every_role(restore_light) -> None:
    from numprog import viz

    before = dict(COLORS)
    setup_style("auto")
    assert COLORS["shade"] != before["shade"]
    setup_style("light")
    assert COLORS == before and viz.BLUE == before["stable"]


def test_theme_detection(monkeypatch, restore_light) -> None:
    from numprog import viz

    monkeypatch.setenv("NUMPROG_THEME", "dark")
    setup_style()
    assert viz.current_theme == "dark"
    monkeypatch.setenv("NUMPROG_THEME", "system")
    assert viz._detect_theme() == "auto"
    monkeypatch.delenv("NUMPROG_THEME")
    assert viz._detect_theme() == "light"  # no running notebook
    with pytest.raises(ValueError):
        setup_style("sepia")


def test_loglog_reference_adds_one_line_through_anchor() -> None:
    fig, ax = plt.subplots()
    x = np.logspace(-4, 0, 5)
    line = loglog_reference(ax, x, slope=2.0, anchor=(1e-2, 3.0), label="h^2")
    assert len(ax.lines) == 1
    assert line.get_label() == "h^2"
    assert line.get_color() == COLORS["reference"]
    np.testing.assert_allclose(line.get_ydata()[2], 3.0)  # x[2] = 1e-2 = anchor
    plt.close(fig)


def test_loglog_reference_has_requested_slope() -> None:
    fig, ax = plt.subplots()
    x = np.array([1e-6, 1e-2])
    line = loglog_reference(ax, x, slope=-1.0, anchor=(1.0, 1.0))
    y = line.get_ydata()
    measured = np.log(y[1] / y[0]) / np.log(x[1] / x[0])
    assert measured == pytest.approx(-1.0, rel=1e-12)
    plt.close(fig)


def test_empirical_order() -> None:
    h = np.logspace(-3, -1, 6)
    assert empirical_order(h, 3.0 * h**4) == pytest.approx(4.0)


def test_colors_have_chapter_2_roles() -> None:
    roles = {"equidistant", "chebyshev", "spline", "monomial", "lagrange", "newton"}
    assert set(COLORS) >= roles | {"normal", "qr"}


def test_gantt_draws_one_bar_per_event() -> None:
    from numprog.part3.ch19_parallel_algorithms import parallel as par
    from numprog.viz import gantt

    def prog(comm):
        yield comm.compute(1000)
        other = 1 - comm.rank
        yield comm.sendrecv(other, np.zeros(10), other)

    res = par.run_spmd(prog, 2, gamma=1e-9)
    fig, ax = plt.subplots()
    gantt(ax, res.events, 2)
    assert len(ax.collections) == len(res.events)
    assert [t.get_text() for t in ax.get_yticklabels()] == ["rank 0", "rank 1"]
    plt.close(fig)


def test_notebooks_and_scripts_use_color_roles_not_literals() -> None:
    # CONVENTIONS.md: colors by role from viz.COLORS; add a role instead
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    literal = re.compile(r"[\"']#[0-9a-fA-F]{3,8}[\"']")
    files = [*root.glob("notebooks/part*/*.py"), *root.glob("scripts/*.py")]
    found = [
        f"{f.relative_to(root)}:{i}"
        for f in files
        for i, line in enumerate(f.read_text().splitlines(), start=1)
        if literal.search(line)
    ]
    assert not found, found


def test_stability_region_draws_region_boundary_and_legend() -> None:
    from numprog import viz
    from numprog.part1.ch05_odes import ode

    x, y = np.linspace(-3, 1, 81), np.linspace(-2, 2, 81)
    z = x[None, :] + 1j * y[:, None]
    abs_r = np.abs(ode.stability_function(ode.EULER, z))  # disc |1 + z| <= 1
    fig, ax = plt.subplots()
    viz.stability_region(ax, x, y, abs_r, viz.COLORS["euler"], "Euler")
    viz.stability_region(ax, x, y, abs_r, viz.BLUE, "b", fill=False, linestyle="--")
    labels = [t.get_text() for t in ax.legend().get_texts()]
    assert labels == ["Euler", "b"]
    assert len(ax.collections) >= 2  # filled region and boundaries
    plt.close(fig)


def test_sketch_and_arrow_make_a_diagram_canvas() -> None:
    from numprog import viz

    fig, (a, b) = plt.subplots(1, 2)
    viz.sketch(a)
    viz.sketch(b, equal=False)
    viz.arrow(a, (0, 0), (1, 2), bend=0.2)
    for ax in (a, b):
        assert len(ax.get_xticks()) == 0 and len(ax.get_yticks()) == 0
        assert not any(s.get_visible() for s in ax.spines.values())
    assert a.get_aspect() == 1.0 and b.get_aspect() == "auto"
    (ann,) = a.texts
    assert ann.xy == (1, 2) and ann.xyann == (0, 0)
    assert mcolors.same_color(ann.arrow_patch.get_edgecolor(), viz.TEXT_SECONDARY)
    plt.close(fig)


def test_experiment_builds_one_card_with_bar_figure_and_note() -> None:
    mo = pytest.importorskip("marimo")
    from numprog import viz

    slider = mo.ui.slider(1, 10, value=3, label="n")
    fig, ax = plt.subplots()
    card = viz.experiment(
        [slider], fig, mo.md("Watch the *ends*."), readout=("max error", "1 < 2")
    )
    text = card.text
    assert text.startswith('<section class="nx-xcard nx-reveal">')
    for part in ("nx-xbar", "nx-ctl", "nx-xfig", "nx-notice", "What to notice"):
        assert part in text
    # motion: the figure is wiped in, the note fades in; the controls never move
    assert '<div class="nx-wipe">' in text
    assert '<div class="nx-notice nx-reveal-fade">' in text
    assert '<div class="nx-xbar">' in text and '<div class="nx-ctl">' in text
    assert text.count("nx-reveal") == 2  # the card and the note, nothing else
    assert "1 &lt; 2" in text  # readout is escaped
    assert "image/png" in text  # the figure is embedded
    plt.close(fig)


def test_notebook_css_files_exist() -> None:
    # CONVENTIONS.md: notebooks load the shared theme with
    # App(css_file="../numerics.css"); a wrong path only logs an error
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    pattern = re.compile(r'css_file="([^"]+)"')
    for nb in root.glob("notebooks/part*/*.py"):
        for css in pattern.findall(nb.read_text()):
            assert (nb.parent / css).is_file(), f"{nb.name}: {css}"


def test_notebooks_with_experiment_cards_load_the_theme() -> None:
    # viz.experiment emits nx-* markup that is only styled by numerics.css
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    missing = [
        nb.name
        for nb in sorted(root.glob("notebooks/part*/*.py"))
        if "viz.experiment(" in (src := nb.read_text())
        and 'css_file="../numerics.css"' not in src
    ]
    assert not missing, missing
