"""Render the pages of the website from their parts.

    uv run python scripts/build_landing.py site/index.html

It writes the given page, one page per part (part2.html, part3.html) and
chapters-nav.json (the chapter order and the links between chapters, for the
notebooks and the pages) next to it. The pages are assembled from files in
web/, the chapter registry and the imports of the code:

    web/index.html      the landing page: hero with the live heat equation
                        figure, one tile per chapter (a section per part),
                        the seven parts of every chapter, "Where next?"
                        beside "Run locally", footer
    web/part.html       the page of a part: its chapter cards, each with the
                        chapters it builds on and leads to, and the way on to
                        the next part
    web/chapters.json   what each chapter's card says (figure, label, heading,
                        blurb, question, tags). A landing-page tile shows the
                        question and the first three tags; the search uses
                        every tag
    web/fonts.css       the self-hosted fonts (copied next to the pages, with
                        notebooks/part2/public/fonts/ as fonts/)
    web/style.css       the stylesheet (copied next to the pages)
    web/motion.css      the motion layer of the design system (copied as well)
    web/app.js          theme toggle, chapter search, hero switch, copy
                        button, old-link forwarding (copied as well)
    web/favicon.svg     the browser-tab icon (copied as well)
    numprog.chapters    which chapters exist, their part, section and order,
                        and the chapters of the earlier projects
    src/, notebooks/    which chapters import which (connections)

The templates have placeholders that render() fills in: {{nav}} (the header:
the parts, "Where next?", the chapter search, GitHub and the theme toggle),
{{search}} (every chapter for the search, as JSON), {{hero}} (the figure of
the landing page, computed with numprog when the page is built), {{chapters}}
(the tiles, a section per part), {{further}} (the buttons under "Where
next?"), {{part:...}} (the title, intro, cards and the links to the
neighbouring parts of one part), {{ipynb}} (the Jupyter download links, a
table row per part, in reading order), {{wheel}} (the wheel of the current
version) and {{footer}} (the footer of every page).
A chapter of an earlier project (numprog.chapters.EARLIER) links to that
project's website.
A new chapter needs an entry in chapters.json; render() fails if one is
missing or left over. Values in chapters.json are HTML (write &amp; for &).
"""

import html
import json
import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import numprog
from numprog import chapters as chs
from numprog.part2.ch09_heat_equation import heat

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

# ---------------------------------------------------------------------------
# Connections: which chapter builds on which, read from the imports
# ---------------------------------------------------------------------------

# `from numprog.part2.ch16_finite_elements import fem`,
# `import numprog.part1.ch06_iterative_methods.sparse as sp`, also indented
_IMPORT = re.compile(r"^\s*(?:from|import)\s+numprog\.part\d\.ch(\d{2})_", re.M)
# `from numprog.part2 import ch16_finite_elements`
_IMPORT_PACKAGE = re.compile(
    r"^\s*from\s+numprog\.part\d\s+import\s+\(?\s*ch(\d{2})_", re.M
)


def imported_chapters(source: str) -> set[int]:
    """The numbers of the chapter packages a source file imports."""
    return {int(n) for n in _IMPORT.findall(source) + _IMPORT_PACKAGE.findall(source)}


def path_order() -> list[chs.Chapter]:
    """The chapters of this project along the learning path, part by part."""
    return [c for part in chs.PARTS for c in chs.by_part(part)]


AnyChapter = chs.Chapter | chs.EarlierChapter


@cache
def connections() -> dict[str, dict[str, tuple[AnyChapter, ...]]]:
    """For every chapter slug, the chapters it builds on and those it leads to.

    A chapter builds on every chapter before it (those of the earlier
    projects, then path_order) whose package its own modules or its notebook
    import. leads_to is the reverse relation within this project. Both are in
    path order.
    """
    own = path_order()
    order: list[AnyChapter] = [*chs.EARLIER, *own]
    position = {c.number: i for i, c in enumerate(order)}
    out = {c.slug: {"builds_on": [], "leads_to": []} for c in own}
    for c in own:
        package = ROOT / "src" / "numprog" / c.package.replace(".", "/")
        sources = [*sorted(package.glob("*.py")), chs.notebook_path(c)]
        imports = set().union(*(imported_chapters(p.read_text()) for p in sources))
        for n in sorted(imports, key=position.__getitem__):
            if position[n] < position[c.number]:
                before = order[position[n]]
                out[c.slug]["builds_on"].append(before)
                if before.slug in out:
                    out[before.slug]["leads_to"].append(c)
    return {slug: {k: tuple(v) for k, v in d.items()} for slug, d in out.items()}


def part_prerequisites(part: int) -> tuple[AnyChapter, ...]:
    """The chapters of other parts that the chapters of a part build on (Part 1
    is the common ground of every later part and is not listed)."""
    found = {
        b.number
        for c in chs.by_part(part)
        for b in connections()[c.slug]["builds_on"]
        if b.part not in (1, part)
    }
    return tuple(c for c in (*chs.EARLIER, *path_order()) if c.number in found)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def page_of(part: int) -> str:
    """The page that lists a part's chapters, relative to the site root."""
    return f"part{part}.html"


def part_name(part: int) -> str:
    """ "Part 3 · Trees, particles and parallel machines" -> "Trees, ..."."""
    return chs.PARTS[part].split(" · ", 1)[1]


def card_href(c: AnyChapter, here: int) -> str:
    """The link to a chapter from the page of part `here`: its card, or its
    notebook on the website of an earlier project."""
    if isinstance(c, chs.EarlierChapter):
        return c.url
    return f"#{c.slug}" if c.part == here else f"{page_of(c.part)}#{c.slug}"


def _label(c: AnyChapter) -> str:
    return f"Chapter {chs.position(c)}"


def _heading(c: AnyChapter, cards: dict) -> str:
    """A chapter's name as HTML: the heading of its card or its title."""
    if isinstance(c, chs.EarlierChapter):
        return f"{html.escape(c.title)} ({c.project})"
    return cards[c.slug]["heading"]


# One tile of the course map on the landing page: a single link to the
# chapter with its number, its figure, title, the question it answers and at
# most three of its topics (all of them stay in the search).
TILE = """\
          <li><a class="tile" id="{slug}" href="{slug}/">
            <span class="thumb"><img src="assets/{image}" alt="{alt}"></span>
            <span class="meta"><span class="chap-no">{label}</span></span>
            <h3>{heading}</h3>
            <p class="q">{question}</p>
            <span class="tags">{tags}</span>
          </a></li>"""
TILE_TAGS = 3

# A chapter card of a part's page: the notebook link, then its connections. A link may
# not hold another link, so the card is an article with both inside.
LINKED_CARD = """\
          <article class="card wide" id="{slug}">
            <a class="card-link" href="{slug}/">
              <div class="thumb"><img src="assets/{image}" alt="{alt}" loading="lazy"></div>
              <div class="body">
                <div class="meta"><span class="chap-no">{label}</span></div>
                <h3>{heading}</h3>
                <p>{blurb}</p>
                <div class="tags">{tags}</div>
                <div class="go">Open notebook <span aria-hidden="true">→</span></div>
              </div>
            </a>
{links}
          </article>"""  # noqa: E501


def wheel_name() -> str:
    return f"numprog-{numprog.__version__}-py3-none-any.whl"


def _tags(d: dict) -> str:
    return "".join(f"<span>{t}</span>" for t in d["tags"])


def _chapter_map(part: int, cards: dict) -> str:
    """The course map: one tile per chapter of the part, in reading order
    (style.css lays them out in four columns, two, or a list on phones)."""
    out = ['        <ol class="map">']
    for c in chs.by_part(part):
        d = cards[c.slug]
        out.append(
            TILE.format(
                slug=c.slug,
                image=d["image"],
                alt=d["alt"],
                label=_label(c),
                heading=d["heading"],
                question=d["question"],
                tags="".join(f"<span>{t}</span>" for t in d["tags"][:TILE_TAGS]),
            )
        )
    out.append("        </ol>")
    return "\n".join(out)


def _refs(chapters: tuple[AnyChapter, ...], here: int, cards: dict) -> str:
    """Chapter links grouped by part: "Part 1 4 6 · Part 2 2.5"."""
    groups = []
    for part in dict.fromkeys(c.part for c in chapters):
        inside = [c for c in chapters if c.part == part]
        links = "".join(
            f'<a class="ref" href="{card_href(c, here)}" '
            f'title="{_label(c)} · {_heading(c, cards)}">{chs.position(c)}</a>'
            for c in inside
        )
        own = " same" if part == here else ""
        groups.append(
            f'<span class="ref-group{own}">'
            f'<span class="ref-part">Part {part}</span>{links}</span>'
        )
    return "".join(groups)


def _links(c: chs.Chapter, cards: dict) -> str:
    conn = connections()[c.slug]
    rows = []
    for key, name in (("builds_on", "Builds on"), ("leads_to", "Leads to")):
        if conn[key]:
            rows.append(
                f'<div class="links-row"><span class="links-label">{name}</span>'
                f"{_refs(conn[key], c.part, cards)}</div>"
            )
    if not rows:
        rows.append(
            '<div class="links-row">'
            '<span class="links-label">Stands on its own</span></div>'
        )
    return (
        '            <nav class="links" aria-label="Connections of this chapter">'
        + "".join(rows)
        + "</nav>"
    )


def _linked_card(c: chs.Chapter, d: dict, cards: dict) -> str:
    return LINKED_CARD.format(
        slug=c.slug,
        label=_label(c),
        tags=_tags(d),
        links=_links(c, cards),
        **{k: v for k, v in d.items() if k not in ("tags", "question")},
    )


def section_id(section: str) -> str:
    """The anchor of a section heading on a part's page.

    "Simulating PDEs" -> "simulating-pdes", "Capstone II" -> "capstone-2".
    """
    if section.startswith("Capstone"):
        roman = section.split()[1]
        return f"capstone-{('I', 'II', 'III').index(roman) + 1}"
    return re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")


def _part_cards(part: int, cards: dict) -> str:
    """The cards of a part; under section headings if it has several
    sections (a capstone and its theme)."""
    chapters = chs.by_part(part)
    sections = list(dict.fromkeys(c.section for c in chapters))
    out = []
    for section in sections:
        if len(sections) > 1:
            name = html.escape(section, quote=False)
            out.append(
                f'        <h3 class="part-sub" id="{section_id(section)}">{name}</h3>'
            )
        out.append('        <div class="chapters">')
        out += [
            _linked_card(c, cards[c.slug], cards)
            for c in chapters
            if c.section == section
        ]
        out.append("        </div>")
    return "\n".join(out)


def _builds_text(part: int) -> str:
    """What a part needs, e.g. "Part 1 (numerics-explorer)
    and chapter 2.5 (Part 2)"."""
    texts = [f"Part 1 ({next(iter(chs.PROJECTS))})"]
    pre = part_prerequisites(part)
    for p in dict.fromkeys(c.part for c in pre):
        inside = [c for c in pre if c.part == p]
        word = "chapter" if len(inside) == 1 else "chapters"
        old = isinstance(inside[0], chs.EarlierChapter)
        where = f"Part {p}, {inside[0].project}" if old else f"Part {p}"
        texts.append(f"{word} {', '.join(chs.position(c) for c in inside)} ({where})")
    return " and ".join([", ".join(texts[:-1]), texts[-1]]) if pre else texts[0]


def _builds_links(part: int, cards: dict) -> str:
    """The same as _builds_text with links to the chapters, for a part's page."""
    project, url = next(iter(chs.PROJECTS.items()))
    first = f'<a class="ref wide" href="{url}" title="{project}">Part 1</a>'
    return first + _refs(part_prerequisites(part), part, cards)


PART_SECTION = """\
  <section id="part{part}" class="course" aria-labelledby="part{part}-title">
    <div class="wrap">
      <div class="course-head">
        <h2 id="part{part}-title">{name}</h2>
        <p>{intro} Builds on {builds}. <a href="{page}">How its chapters connect</a></p>
      </div>
{tiles}
    </div>
  </section>"""


def _course(cards: dict) -> str:
    """The landing page's course map: a section of tiles for every part."""
    return "\n\n".join(
        PART_SECTION.format(
            part=part,
            name=html.escape(chs.PARTS[part], quote=False),
            intro=html.escape(chs.PART_INTROS[part], quote=False),
            builds=_builds_text(part),
            page=page_of(part),
            tiles=_chapter_map(part, cards),
        )
        for part in chs.PARTS
    )


def _further() -> str:
    """The links under "Where next?": on to the next project (NEXT_PROJECT)
    and back to the one with the foundations."""
    links = [("Numerics Explorer", next(iter(chs.PROJECTS.values())), "go-explorer")]
    if chs.NEXT_PROJECT is not None:
        links.insert(0, (*chs.NEXT_PROJECT, "go-further"))
    buttons = "\n".join(
        f'          <a class="btn further" href="{html.escape(url, quote=True)}" '
        f'id="{anchor}">Open {name} <span aria-hidden="true">→</span></a>'
        for name, url, anchor in links
    )
    return f'        <div class="actions">\n{buttons}\n        </div>'


# ---------------------------------------------------------------------------
# The hero figure: one time step below and one above the stability limit
# ---------------------------------------------------------------------------

HERO_N = 23  # inner grid points per direction
HERO_T = 0.03
# key, label of the button, time step relative to the stability limit
HERO_STEPS = (("stable", "stable step", 0.95), ("large", "step too large", 1.05))
# the plot area in the SVG's units, and the temperatures it spans
_X0, _X1, _Y0, _Y1 = 34.0, 450.0, 14.0, 252.0
_U_MAX, _U_MIN = 1.85, -0.9

HERO = """\
      <figure class="figure-card nx-intro" style="--nx-i:3" aria-labelledby="fig-title">
        <div class="figure-head">
          <div class="figure-title" id="fig-title">A cooling plate</div>
          <div class="seg" role="group" aria-label="Time step">
{buttons}
          </div>
        </div>
        <svg class="plot" viewBox="0 0 480 270" role="img" aria-label="Temperature along the middle of a hot plate at t = {t}. With a time step 5 % below the stability limit the curve is smooth and flatter than at the start; 5 % above the limit it zigzags and overshoots.">
          <line class="axis" x1="{x0}" y1="{zero}" x2="{x1}" y2="{zero}"/>
          <line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>
          <text class="lbl" x="{lx}" y="{one_l}" text-anchor="end">1</text>
          <text class="lbl" x="{lx}" y="{zero_l}" text-anchor="end">0</text>
          <text class="lbl" x="456" y="{zero_l}">x</text>
          <path class="truth" d="{start}"/>
{series}
        </svg>
        <figcaption class="figure-foot">
          <span>Temperature across the plate: the start in gray, later in color</span>
          <span>hottest point <strong id="hero-max">{shown}</strong></span>
        </figcaption>
      </figure>"""  # noqa: E501


def _hero_run(factor: float) -> tuple[list[float], float]:
    """The plate's temperature along its middle line at HERO_T, edges included,
    and its hottest point, for explicit Euler with factor * the stability limit."""
    dt = factor * heat.explicit_stability_limit(HERO_N)
    u0 = heat.initial_hot_square(HERO_N)
    run = heat.heat_explicit(HERO_N, u0, dt, round(HERO_T / dt))
    middle = run.u.reshape(HERO_N, HERO_N)[HERO_N // 2]
    return [0.0, *map(float, middle), 0.0], float(run.u.max())


def _hero_points(values: list[float]) -> list[tuple[float, float]]:
    width, height = _X1 - _X0, _Y1 - _Y0
    n = len(values) - 1
    return [
        (_X0 + width * i / n, _Y0 + height * (_U_MAX - u) / (_U_MAX - _U_MIN))
        for i, u in enumerate(values)
    ]


def _hero_path(points: list[tuple[float, float]]) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)


def _hero() -> str:
    """The landing page's figure, computed with the code of chapter 9."""
    u0 = heat.initial_hot_square(HERO_N).reshape(HERO_N, HERO_N)[HERO_N // 2]
    buttons, series, shown = [], [], ""
    for k, (key, label, factor) in enumerate(HERO_STEPS):
        values, hottest = _hero_run(factor)
        points = _hero_points(values)
        shown = shown or f"{hottest:.2f}"
        buttons.append(
            f'            <button type="button" data-show="{key}" '
            f'data-max="{hottest:.2f}" aria-pressed="{str(k == 0).lower()}">'
            f"{label}</button>"
        )
        middle = len(points) // 2
        nodes = "\n".join(
            f'            <circle class="node nx-pop-in" '
            f'style="--nx-i:{abs(i - middle)}" cx="{x:.1f}" cy="{y:.1f}" r="2.6"/>'
            for i, (x, y) in enumerate(points)
        )
        series.append(
            f'          <g class="series{" off" if k else ""}" data-series="{key}">\n'
            f'            <path class="curve {key} nx-draw-in" pathLength="1" '
            f'd="{_hero_path(points)}"/>\n{nodes}\n          </g>'
        )
    zero = _hero_points([0.0, 0.0])[0][1]
    one = _hero_points([1.0, 1.0])[0][1]
    return HERO.format(
        buttons="\n".join(buttons),
        series="\n".join(series),
        start=_hero_path(_hero_points([0.0, *map(float, u0), 0.0])),
        shown=shown,
        t=HERO_T,
        x0=_X0,
        x1=_X1,
        y0=_Y0,
        y1=_Y1,
        lx=_X0 - 8,
        zero=f"{zero:.1f}",
        zero_l=f"{zero + 4:.1f}",
        one_l=f"{one + 4:.1f}",
    )


PAGER_LINK = (
    '          <a class="{cls}" href="{href}"><span class="dir">{dir}</span>'
    '<span class="label">{label}</span><span class="title">{title}</span></a>'
)


def _neighbours(part: int) -> str:
    """The links at the end of a part's page: the previous and the next part,
    or the project before the first and after the last one."""
    if part - 1 in chs.PARTS:
        prev = {
            "href": page_of(part - 1),
            "dir": "← Previous part",
            "label": f"Part {part - 1}",
            "title": html.escape(part_name(part - 1), quote=False),
        }
    else:
        project, url = list(chs.PROJECTS.items())[-1]
        prev = {
            "href": url,
            "dir": "← Before this project",
            "label": f"Part {part - 1}",
            "title": project,
        }
    if part + 1 in chs.PARTS:
        nxt = {
            "href": page_of(part + 1),
            "dir": "Next part →",
            "label": f"Part {part + 1}",
            "title": html.escape(part_name(part + 1), quote=False),
        }
    elif chs.NEXT_PROJECT is not None:
        project, url = chs.NEXT_PROJECT
        nxt = {
            "href": url,
            "dir": "Next project →",
            "label": f"Part {part + 1}",
            "title": project,
        }
    else:
        nxt = {
            "href": "./#parts",
            "dir": "The end of the path",
            "label": "All parts",
            "title": "Back to the overview",
        }
    out = ['        <nav class="part-pager" aria-label="Parts">']
    out.append(PAGER_LINK.format(cls="part-prev", **prev))
    out.append(PAGER_LINK.format(cls="part-next", **nxt))
    out.append("        </nav>")
    return "\n".join(out)


# The header: the parts, "Where next?", the chapter search, GitHub and the
# theme toggle. On the landing page the parts are sections, on a part's page
# they are the pages.
REPO = "https://github.com/LukaPiljic/numerics-simulator"
SEARCH = """\
      <div class="search" role="search">
        <label class="search-box">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
          <span class="sr-only">Find a chapter or method</span>
          <input id="search" type="search" placeholder="Find a chapter or method" autocomplete="off" spellcheck="false" role="combobox" aria-expanded="false" aria-controls="search-results" aria-autocomplete="list">
          <kbd aria-hidden="true">/</kbd>
        </label>
        <ul class="search-results" id="search-results" role="listbox" aria-label="Chapters" hidden></ul>
      </div>"""  # noqa: E501
THEME = """\
      <button class="icon-btn" id="theme" type="button" aria-label="Toggle dark mode">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 15A8.5 8.5 0 1 1 9 4a8.5 8.5 0 0 0 11 11z"/></svg>
      </button>"""  # noqa: E501


def _nav(here: int | None) -> str:
    """The header's nav; `here` is the part of the page, None on the landing page."""
    links = []
    for part in chs.PARTS:
        href = f"#part{part}" if here is None else page_of(part)
        current = ' aria-current="page"' if part == here else ""
        title = html.escape(chs.PARTS[part], quote=True)
        links.append(
            f'<a class="nav-link" href="{href}" title="{title}"{current}>'
            f"Part {part}</a>"
        )
    base = "" if here is None else "./"
    links.append(f'<a class="nav-link" href="{base}#next-parts">Where next?</a>')
    return (
        f'<span class="nav-links">{"".join(links)}</span>\n{SEARCH}\n'
        f'      <a class="nav-link hide-sm" href="{REPO}">GitHub</a>\n{THEME}'
    )


def _headings(c: chs.Chapter) -> list[str]:
    """Section titles (## and ###) of a chapter's notebook and its bonus
    notebook, without numbers and inline math."""
    out = []
    for path in sorted(chs.notebook_path(c).parent.glob(f"{c.slug[:2]}_*.py")):
        for title in re.findall(r"^\s*#{2,3} (.+)$", path.read_text(), re.M):
            title = re.sub(r"\$[^$]*\$|^[\d.]+\s*", "", title).strip()
            if title and title not in out:
                out.append(title)
    return out


def _search() -> str:
    """Every chapter for the header search (app.js): its link, label, title
    and tags, in reading order, as JSON inside a script element."""
    cards = _cards_data()
    # headings that most chapters share ("Practice", "Three takeaways") say
    # nothing about a chapter
    shared = Counter(h for c in path_order() for h in _headings(c))
    items = [
        {
            "href": f"{c.slug}/",
            "number": chs.position(c),
            "label": _label(c),
            "title": html.unescape(cards[c.slug]["heading"]),
            "tags": [html.unescape(t) for t in cards[c.slug]["tags"]],
            # found by the search, not shown: the methods the chapter
            # (with its bonus notebook) teaches and its section headings
            "keywords": cards[c.slug].get("keywords", [])
            + [h for h in _headings(c) if shared[h] <= 2],
        }
        for c in path_order()
    ]
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    return f'<script type="application/json" id="search-index">{data}</script>'


LINKEDIN = "https://www.linkedin.com/in/luka-piljic/"
FOOTER = f"""\
<footer>
  <div class="wrap">
    <div class="footer-author">
      <p class="made-by">Made by Luka Piljic
        <a class="social" href="{LINKEDIN}" aria-label="Luka Piljic on LinkedIn" rel="me noopener" target="_blank">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M20.45 20.45h-3.55v-5.57c0-1.33-.03-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.36V9h3.41v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 1 1 0-4.13 2.06 2.06 0 0 1 0 4.13zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z"/></svg>
        </a>
      </p>
      <p>Open for corrections and improvements: spotted an error or have an idea? <a href="{REPO}/issues">Open an issue on GitHub</a>.</p>
      <p>An unofficial personal project. It is not affiliated with or endorsed by the Technical University of Munich (TUM), any of its chairs or any lecture, and contains no lecture material.</p>
    </div>
    <div class="footer-legal">
      <p>Own code: MIT · Text and figures: CC BY 4.0 · Notebooks run on marimo and Pyodide · <a href="licenses/README.txt">Third-party licences</a> · <a href="{REPO}">Source on GitHub</a></p>
      <p>Privacy: no cookies, no analytics, fonts served from this site. Opening a chapter loads Python (Pyodide) and packages from cdn.jsdelivr.net, wasm.marimo.app, pypi.org and files.pythonhosted.org, which see your IP address and browser like any web request.</p>
    </div>
  </div>
</footer>"""  # noqa: E501


def _ipynb() -> str:
    """The Jupyter downloads as table rows, one per part, in reading order."""
    rows = []
    for part in chs.PARTS:
        links = " · ".join(
            f'<a href="ipynb/{c.slug}.ipynb" download '
            f'title="{html.escape(c.title)}">{chs.position(c)}</a>'
            for c in chs.by_part(part)
        )
        rows.append(f'<tr><th scope="row">Part {part}</th><td>{links}</td></tr>')
    return "\n".join(rows)


def _cards_data() -> dict:
    data = json.loads((WEB / "chapters.json").read_text())
    cards = data["cards"]
    slugs = {c.slug for c in chs.CHAPTERS}
    if set(cards) != slugs:
        raise ValueError(
            f"chapters.json and numprog.chapters disagree: missing "
            f"{sorted(slugs - set(cards))}, left over {sorted(set(cards) - slugs)}"
        )
    return cards


def pages() -> dict[str, str]:
    """The file name of every page of the site and its template."""
    return {
        "index.html": "index.html",
        **{page_of(p): "part.html" for p in chs.PARTS},
    }


def render(page: str = "index.html") -> str:
    """A page of the site as HTML ("index.html" or "part3.html").

    Raises:
        ValueError: if chapters.json and numprog.chapters disagree, or a
            placeholder is left in the page.
    """
    cards = _cards_data()
    template = pages()[page]
    here = None if page == "index.html" else int(page[4])
    text = (WEB / template).read_text()
    fill = {
        "{{nav}}": lambda: _nav(here),
        "{{hero}}": _hero,
        "{{chapters}}": lambda: _course(cards),
        "{{further}}": _further,
        "{{search}}": _search,
        "{{ipynb}}": _ipynb,
        "{{wheel}}": wheel_name,
        "{{footer}}": lambda: FOOTER,
        "{{part:number}}": lambda: str(here),
        "{{part:name}}": lambda: html.escape(part_name(here), quote=False),
        "{{part:intro}}": lambda: html.escape(chs.PART_INTROS[here], quote=False),
        "{{part:builds}}": lambda: _builds_links(here, cards),
        "{{part:cards}}": lambda: _part_cards(here, cards),
        "{{part:pager}}": lambda: _neighbours(here),
    }
    for key, value in fill.items():
        if key in text:
            text = text.replace(key, value())
    if "{{" in text:
        raise ValueError(f"unfilled placeholder in web/{template} for {page}")
    return text


def nav_data() -> dict:
    """The chapter order and links for the notebooks (notebooks/chrome.html
    reads it as ../chapters-nav.json) and for the old-link forwarding of
    web/app.js.

    parts: each part in registry order, with its page (home), its title, the
        way on after its last chapter (next: the next part's page, the next
        project's website, or none) and its chapters. A chapter names the
        chapters it builds on and leads to (connections).
    earlier: the chapters of the earlier projects that some chapter builds
        on, with their link.
    pages: where the card of every chapter (by slug) and every part lives.
    """
    cards = _cards_data()
    conn = connections()
    parts = {}
    for part in chs.PARTS:
        if part + 1 in chs.PARTS:
            nxt = {
                "href": page_of(part + 1),
                "label": f"Part {part + 1}",
                "title": part_name(part + 1),
            }
        elif chs.NEXT_PROJECT is not None:
            project, url = chs.NEXT_PROJECT
            nxt = {"href": url, "label": f"Part {part + 1}", "title": project}
        else:
            nxt = None
        entries = [
            {
                "slug": c.slug,
                "label": _label(c),
                "title": html.unescape(cards[c.slug]["heading"]),
                "builds_on": [b.slug for b in conn[c.slug]["builds_on"]],
                "leads_to": [b.slug for b in conn[c.slug]["leads_to"]],
            }
            for c in chs.by_part(part)
        ]
        parts[str(part)] = {
            "home": page_of(part),
            "title": chs.PARTS[part],
            "next": nxt,
            "chapters": entries,
        }
    used = {b.slug for d in conn.values() for b in d["builds_on"]}
    earlier = {
        c.slug: {
            "label": _label(c),
            "title": c.title,
            "part": c.part,
            "url": c.url,
        }
        for c in chs.EARLIER
        if c.slug in used
    }
    where = {c.slug: f"{page_of(c.part)}#{c.slug}" for c in chs.CHAPTERS}
    where |= {f"part{p}": page_of(p) for p in chs.PARTS}
    return {"parts": parts, "earlier": earlier, "pages": where}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.split("\n\n")[1])
        return 2
    out = Path(argv[0])
    out.write_text(render())
    for page in pages():
        if page != "index.html":
            (out.parent / page).write_text(render(page))
    (out.parent / "chapters-nav.json").write_text(json.dumps(nav_data(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
