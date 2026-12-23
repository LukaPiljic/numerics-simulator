"""The table of contents (numprog.chapters) agrees with the files, and the CLI works."""

import html
import importlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import numprog
from numprog import chapters as chs
from numprog import cli, exercises

ROOT = Path(__file__).resolve().parent.parent


def _build_landing():
    # scripts/ is not a package: load the renderer from its file
    spec = importlib.util.spec_from_file_location(
        "build_landing", ROOT / "scripts" / "build_landing.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _landing_page(page: str = "index.html") -> str:
    return _build_landing().render(page)


def test_chapter_pager_follows_each_part_and_leads_on() -> None:
    # notebooks/chrome.html links each chapter to its neighbours in this list
    nav = _build_landing().nav_data()
    parts = nav["parts"]
    assert set(parts) == {str(p) for p in chs.PARTS}
    for key, part in parts.items():
        slugs = [c["slug"] for c in part["chapters"]]
        assert slugs == [c.slug for c in chs.by_part(int(key))]
        assert all(c["label"] and c["title"] for c in part["chapters"])
        assert "&amp;" not in json.dumps(part)  # titles are plain text
        assert part["title"] == chs.PARTS[int(key)]
        assert part["home"] == f"part{key}.html"
    # the last chapter of a part leads on to the next part's page, after the
    # last part to the next project (if there is one)
    assert parts["2"]["next"]["href"] == "part3.html"
    assert parts["2"]["next"]["label"] == "Part 3"
    if chs.NEXT_PROJECT is None:
        assert parts["3"]["next"] is None
    else:
        assert parts["3"]["next"]["href"] == chs.NEXT_PROJECT[1]


def test_chapters_name_what_they_build_on_and_lead_to() -> None:
    landing = _build_landing()
    conn = landing.connections()
    own = [c.slug for c in landing.path_order()]
    assert own == [c.slug for p in chs.PARTS for c in chs.by_part(p)] == list(conn)
    order = [c.slug for c in chs.EARLIER] + own
    edges = 0
    for slug, d in conn.items():
        for b in d["builds_on"]:
            # only earlier chapters are prerequisites, and within the project
            # the relation is mirrored by leads_to
            assert order.index(b.slug) < order.index(slug), (slug, b.slug)
            if b.slug in conn:
                assert any(c.slug == slug for c in conn[b.slug]["leads_to"])
            edges += 1
        for key in ("builds_on", "leads_to"):
            positions = [order.index(c.slug) for c in d[key]]
            assert positions == sorted(positions), (slug, key)
    assert edges > 30  # the imports were found
    # a few that the code makes certain: finite elements (16) build on direct
    # and iterative solvers and lead to the partitioning of meshes (11)
    numbers = {
        s: {k: [c.number for c in v] for k, v in d.items()} for s, d in conn.items()
    }
    assert {4, 6} <= set(numbers["16_finite_elements"]["builds_on"])
    assert 11 in numbers["16_finite_elements"]["leads_to"]
    assert 16 in numbers["11_space_filling_curves"]["builds_on"]
    # the same edges in the notebooks' data; every slug there has a link
    nav = landing.nav_data()
    for part in nav["parts"].values():
        for c in part["chapters"]:
            assert c["builds_on"] == [b.slug for b in conn[c["slug"]]["builds_on"]]
            assert c["leads_to"] == [b.slug for b in conn[c["slug"]]["leads_to"]]
            assert all(s in conn or s in nav["earlier"] for s in c["builds_on"])
    assert all(c["url"].startswith("https://") for c in nav["earlier"].values())
    # what a part needs beyond Part 1
    assert [c.number for c in landing.part_prerequisites(2)] == []
    assert [c.number for c in landing.part_prerequisites(3)] == [16]


def test_back_link_targets_exist_on_the_part_pages() -> None:
    # a notebook's back link goes to the page of its card (../part3.html#<slug>)
    # or to ../#<slug>, which web/app.js forwards with the same map; each
    # card carries its slug as id
    where = _build_landing().nav_data()["pages"]
    for part in chs.PARTS:
        page = _landing_page(f"part{part}.html")
        for c in chs.by_part(part):
            assert f'id="{c.slug}"' in page, c.slug
            assert where[c.slug] == f"part{part}.html#{c.slug}", c.slug


def test_every_notebook_is_registered_in_its_part() -> None:
    on_disk = {
        (int(p.parent.name[4:]), p.stem)
        for p in (ROOT / "notebooks").glob("part[0-9]/[0-9]*.py")
    }
    registered = {(c.part, c.slug) for c in chs.CHAPTERS}
    assert on_disk == registered
    assert not list((ROOT / "notebooks").glob("[0-9]*.py"))  # nothing left at the top
    # a package and a test folder per part, and nothing in the wrong part
    for part in chs.PARTS:
        packages = {
            p.name for p in (ROOT / "src" / "numprog" / f"part{part}").glob("ch*")
        }
        assert packages == {f"ch{c.slug}" for c in chs.by_part(part)}, part
        tests = {p.name for p in (ROOT / "tests" / f"part{part}").glob("ch*")}
        assert tests == packages, part


def test_positions_count_along_the_learning_path() -> None:
    for p in chs.PARTS:
        shown = [chs.position(c) for c in chs.by_part(p)]
        assert shown == [f"{p}.{i}" for i in range(1, len(shown) + 1)]
    assert [chs.position(c) for c in chs.EARLIER] == [str(i) for i in range(1, 9)]
    for c in chs.CHAPTERS:
        assert chs.parse_number(chs.position(c)) == c.number
        assert chs.parse_number(str(c.number)) == c.number
    for bad in ("2.99", "1.1", "x"):
        with pytest.raises(ValueError):
            chs.parse_number(bad)


def test_notebooks_show_reading_positions() -> None:
    # the title carries the position, and no text names a chapter of this
    # project by its file number ("chapter 15" is written "chapter 2.3")
    own = {c.number: chs.position(c) for c in chs.CHAPTERS}
    word = re.compile(
        r"\b(?:[Cc]hapters?|Ch\.)\s+((?:[\d.]+(?:\s*,\s*and\s+|\s*,\s*|\s+and\s+|–)?)+)"
    )
    for c in chs.CHAPTERS:
        text = chs.notebook_path(c).read_text()
        assert f"# Chapter {own[c.number]} · " in text, c.slug
        assert f'app_title="{own[c.number]} - ' in text, c.slug
        # the Implementation sections show the source, comments included
        package = ROOT / "src" / "numprog" / c.package.replace(".", "/")
        text += "\n".join(p.read_text() for p in sorted(package.glob("*.py")))
        for run in word.findall(text):
            for n in re.findall(r"\d+(?:\.\d+)?", run):
                if "." in n:
                    assert n in own.values(), (c.slug, run)
                else:
                    assert int(n) not in own, (c.slug, run, own.get(int(n)))


def test_registry_is_consistent() -> None:
    numbers = [c.number for c in chs.CHAPTERS]
    assert len(set(numbers)) == len(numbers)
    assert list(chs.PARTS) == [2, 3]
    assert set(chs.PART_INTROS) == set(chs.PARTS)
    assert all(text.endswith(".") for text in chs.PART_INTROS.values())
    for c in chs.CHAPTERS:
        assert c.slug.startswith(f"{c.number:02d}_")
        assert c.section in chs.SECTIONS
        for m in c.modules:
            importlib.import_module(f"numprog.{m}")
        assert chs.notebook_path(c).is_file()
        assert chs.chapter_tests(c), c.slug  # every chapter has tests
    # a section belongs to exactly one part
    for section in chs.SECTIONS:
        assert len({c.part for c in chs.CHAPTERS if c.section == section}) == 1
    with pytest.raises(ValueError, match="part must be one of"):
        chs.by_part(4)


def test_earlier_chapters_belong_to_the_other_projects() -> None:
    own = {c.number for c in chs.CHAPTERS}
    for c in chs.EARLIER:
        assert c.number not in own
        assert c.slug.startswith(f"{c.number:02d}_") and c.part < min(chs.PARTS)
        assert c.url == f"{chs.PROJECTS[c.project]}{c.slug}/"
        assert chs.find(c.number) is c
        with pytest.raises(KeyError, match=c.project):
            chs.get(c.number)


def test_parts_follow_their_learning_path() -> None:
    # the chapter numbers stay (they are the URLs); only the order changes
    paths = {
        2: [9, 14, 15, 13, 16, 17, 30],
        3: [11, 12, 31, 19, 18, 20],
    }
    assert {p: [c.number for c in chs.by_part(p)] for p in chs.PARTS} == paths
    # within a section, the order is the order of CHAPTERS, not of numbers
    for part in chs.PARTS:
        chosen = chs.by_part(part)
        for section in {c.section for c in chosen}:
            in_part = [c.number for c in chosen if c.section == section]
            listed = [c.number for c in chs.CHAPTERS if c.section == section]
            assert in_part == listed, section
        # and the sections follow SECTIONS
        indices = [chs.SECTIONS.index(c.section) for c in chosen]
        assert indices == sorted(indices)


# `from numprog.part2.ch16_finite_elements import fem`,
# `import numprog.part1.ch06_iterative_methods.sparse as sp`, also indented in a cell
_IMPORT = re.compile(r"^\s*(?:from|import)\s+numprog\.part(\d)\.ch(\d{2})_", re.M)
# `from numprog.part2 import ch16_finite_elements` and relative imports
_IMPORT_PACKAGE = re.compile(
    r"^\s*from\s+numprog\.part(\d)\s+import\s+\(?\s*ch(\d{2})_", re.M
)
_IMPORT_RELATIVE = re.compile(r"^\s*from\s+\.+ch(\d{2})_", re.M)


def _imported_chapters(source: str) -> set[tuple[int, int]]:
    """(part, chapter number) of every chapter package the source imports."""
    found = {(int(p), int(n)) for p, n in _IMPORT.findall(source)}
    found |= {(int(p), int(n)) for p, n in _IMPORT_PACKAGE.findall(source)}
    found |= {(chs.find(int(n)).part, int(n)) for n in _IMPORT_RELATIVE.findall(source)}
    return found


def test_imported_chapters_parses_every_import_form() -> None:
    source = (
        "from numprog.part2.ch16_finite_elements import fem\n"
        "    import numprog.part1.ch06_iterative_methods.sparse as sp\n"
        "from numprog.part3 import ch19_parallel_algorithms\n"
        "from ..ch15_finite_volumes import conservation\n"
        "see numprog.part5.ch33_operator_learning in the text\n"
    )
    assert _imported_chapters(source) == {(2, 16), (1, 6), (3, 19), (2, 15)}


def test_every_import_names_the_part_of_its_chapter() -> None:
    # numprog.part3.ch16_... would be an import error; keep the parts honest
    # in the notebooks and the scripts too
    files = [*ROOT.glob("src/numprog/**/*.py"), *ROOT.glob("notebooks/part*/*.py")]
    files += [*ROOT.glob("tests/**/*.py"), *ROOT.glob("scripts/*.py")]
    for path in files:
        for part, number in _imported_chapters(path.read_text()):
            assert chs.find(number).part == part, (path.name, part, number)


def test_chapters_import_only_earlier_chapters() -> None:
    # the learning path respects prerequisites: a chapter's modules and its
    # notebook import copied modules of earlier projects, earlier parts and
    # the chapters before it in its own part, never later ones
    order = [c.number for c in chs.EARLIER]
    order += [c.number for p in chs.PARTS for c in chs.by_part(p)]
    position = {n: i for i, n in enumerate(order)}
    sources = [
        (c.number, p)
        for c in chs.CHAPTERS
        for p in (ROOT / "src" / "numprog" / c.package.replace(".", "/")).glob("*.py")
    ]
    sources += [(c.number, chs.notebook_path(c)) for c in chs.CHAPTERS]
    edges = 0
    for owner, path in sources:
        for _, number in _imported_chapters(path.read_text()):
            if number == owner:
                continue
            edges += 1
            assert position[number] < position[owner], (
                f"chapter {owner} ({path.name}) imports chapter {number}, "
                "which comes later on the learning path"
            )
    assert edges > 30  # the imports were found
    # borrowed topics (Chapter.topics "chNN_name.module") point backwards too
    for c in chs.CHAPTERS:
        for topic in c.topics:
            if "." in topic:
                assert position[int(topic[2:4])] < position[c.number], (c, topic)


def test_each_part_page_shows_its_chapters_in_order() -> None:
    for part in chs.PARTS:
        page = _landing_page(f"part{part}.html")
        chapters = chs.by_part(part)
        assert html.escape(chs.PART_INTROS[part], quote=False) in page
        assert f"Part {part} · <em>" in page
        cards = re.findall(r'<article class="card wide" id="([^"]+)"', page)
        assert cards == [c.slug for c in chapters], part
        # a part with a capstone shows its sections as headings
        sections = list(dict.fromkeys(c.section for c in chapters))
        headings = re.findall(
            r'<h3 class="part-sub" id="[a-z0-9-]+">([^<]+)</h3>', page
        )
        assert [html.unescape(h) for h in headings] == (
            sections if len(sections) > 1 else []
        )
        # every card has its connections, with links to the cards they name
        assert page.count('class="links"') == len(chapters)
        by_slug = {c.slug: c for c in (*chs.EARLIER, *chs.CHAPTERS)}
        for href in re.findall(r'<a class="ref" href="([^"]+)"', page):
            if href.startswith("https://"):  # a chapter of an earlier project
                assert by_slug[href.rstrip("/").rsplit("/", 1)[1]].url == href
                continue
            target, _, slug = href.partition("#")
            other = by_slug[slug]
            assert target == ("" if other.part == part else f"part{other.part}.html")
        # the way back and on: the other part, or the neighbouring projects
        pager = page[page.index('class="part-pager"') :]
        before = "part2.html" if part == 3 else list(chs.PROJECTS.values())[-1]
        assert f'href="{before}"' in pager
        end = chs.NEXT_PROJECT[1] if chs.NEXT_PROJECT else "./#parts"
        after = "part3.html" if part == 2 else end
        assert f'class="part-next" href="{after}"' in pager
        # the header links every part and marks this one
        assert (
            f'href="part{part}.html" title="{chs.PARTS[part]}" aria-current="page"'
            in page
        )


def test_every_exercise_chapter_exists() -> None:
    for number in exercises.GENERATORS:
        chs.get(number)
    with pytest.raises(KeyError, match="no chapter 99"):
        chs.get(99)


def test_readme_and_website_list_every_chapter_in_its_part() -> None:
    readme = (ROOT / "README.md").read_text()
    cards = json.loads((ROOT / "web" / "chapters.json").read_text())["cards"]
    web = _landing_page()
    heads = [readme.index(f"\n## {chs.PARTS[p]}\n") for p in chs.PARTS]
    heads.append(readme.index("\n## Gallery"))
    assert heads == sorted(heads)
    where = dict(zip(chs.PARTS, zip(heads, heads[1:], strict=False), strict=True))
    for c in chs.CHAPTERS:
        link = f"]({c.notebook})"
        pos = readme.index(link)
        assert where[c.part][0] < pos < where[c.part][1], c.slug
        assert f'href="{c.slug}/"' in _landing_page(f"part{c.part}.html"), c.slug
        assert f'href="ipynb/{c.slug}.ipynb"' in web
        # the chapter's table row: position, title, question, link to the site
        row = readme[readme.rindex("\n", 0, pos) + 1 : readme.index("\n", pos)]
        assert row.startswith(f"| {chs.position(c)} | [{c.title}]"), c.slug
        assert f"| {cards[c.slug]['question']} |" in row, c.slug
        assert f"({chs.SITE_URL}{c.slug}/)" in row, c.slug


def test_readme_has_still_pictures_and_no_course_numbers() -> None:
    readme = (ROOT / "README.md").read_text()
    assert ".gif" not in readme.lower()
    assert not list((ROOT / "assets").glob("*.gif"))
    # course numbers look like IN0019, MA5343 or CIT4230006
    assert re.findall(r"\b[A-Z]{2,4}\d{4,}\b", readme) == []
    # every picture and every linked file exists, and every picture is described
    images = re.findall(r"!\[([^\]]*)\]\((assets/[^)]+)\)", readme)
    images += [(alt, src) for src, alt in
               re.findall(r'<img src="([^"]+)" alt="([^"]*)"', readme)]  # fmt: skip
    assert {src for _, src in images} == {
        f"assets/{p.name}" for p in (ROOT / "assets").glob("*.png")
    }
    assert all(len(alt) > 20 for alt, _ in images)
    links = re.findall(r"\]\((?!http|#)([^)]+)\)", readme)
    assert not [link for link in links if not (ROOT / link).exists()]
    order = ("Start here", "The chapters", "Gallery", "About", "For developers",
             "License")  # fmt: skip
    heads = [readme.index(f"\n## {h}\n") for h in order]
    assert heads == sorted(heads)


def test_landing_page_shows_every_chapter_as_a_tile() -> None:
    web = _landing_page()
    landing = _build_landing()
    cards = json.loads((ROOT / "web" / "chapters.json").read_text())["cards"]
    found = []
    for p in chs.PARTS:
        # one section per part: its intro, what it builds on, the link to its
        # page and one tile per chapter in reading order
        start = web.index(f'<section id="part{p}"')
        section = web[start : web.index("</section>", start)]
        assert html.escape(chs.PART_INTROS[p], quote=False) in section
        assert landing._builds_text(p) in section
        assert f'href="part{p}.html"' in section
        tiles = re.findall(r'<a class="tile" id="([^"]+)" href="([^"]+)/"', section)
        assert tiles == [(c.slug, c.slug) for c in chs.by_part(p)]
        found += tiles
    assert len(found) == len(chs.CHAPTERS)
    for c in chs.CHAPTERS:
        assert cards[c.slug]["question"].strip(), c.slug
        assert f'<p class="q">{cards[c.slug]["question"]}</p>' in web, c.slug
    # no scroll reveal hides the tiles or the steps
    assert "nx-stagger" not in web and "nx-reveal" not in web
    assert landing._builds_text(2) == "Part 1 (numerics-explorer)"
    assert "chapter 2.5 (Part 2)" in landing._builds_text(3)
    # the README's table of the parts names the same prerequisites
    readme = (ROOT / "README.md").read_text()
    for p in chs.PARTS:
        row = re.search(rf"^\| {p} \| [^|]+ \| ([^|]+) \|$", readme, re.M)
        assert row, p
        named = set(re.findall(r"\b\d\.\d+\b", row.group(1)))
        expected = {chs.position(c) for c in landing.part_prerequisites(p)}
        assert named == expected, p


def test_header_search_and_footer_are_on_every_page() -> None:
    landing = _build_landing()
    web = _landing_page()
    header = web[web.index('<header class="top">') : web.index("</header>")]
    for anchor in ("part2", "part3", "next-parts"):
        assert f'href="#{anchor}"' in header and f'id="{anchor}"' in web
    for page in [web] + [_landing_page(f"part{p}.html") for p in chs.PARTS]:
        for p in chs.PARTS:
            assert f'title="{chs.PARTS[p]}"' in page
        assert 'id="search"' in page and "<footer>" in page
        index = re.search(r'id="search-index">(.*?)</script>', page)
        assert index, "search index missing"
        items = json.loads(index.group(1))
        assert [c["href"] for c in items] == [
            f"{c.slug}/" for c in landing.path_order()
        ]
        assert all(c["title"] and c["tags"] and c["keywords"] for c in items)


def test_part_pages_number_the_cards_in_reading_order() -> None:
    landing = _build_landing()
    for part in sorted({c.part for c in chs.CHAPTERS}):
        page = landing.render(landing.page_of(part))
        assert re.findall(r'<span class="chap-no">([^<]+)</span>', page) == [
            f"Chapter {chs.position(c)}" for c in chs.by_part(part)
        ]
    # the number has one source, chapters.py, not a label written by hand
    cards = json.loads((ROOT / "web" / "chapters.json").read_text())["cards"]
    assert not [slug for slug, d in cards.items() if "label" in d]


def test_where_next_links_the_next_project_and_part_1() -> None:
    web = _landing_page()
    choice = web[web.index('id="next-parts"') : web.index('id="local"')]
    found = re.findall(
        r'<a class="btn further" href="([^"]+)"[^>]*>Open ([^<]+) <', choice
    )
    expected = [
        ("https://lukapiljic.github.io/numerics-explorer/", "Numerics Explorer")
    ]
    if chs.NEXT_PROJECT is not None:
        name, url = chs.NEXT_PROJECT
        expected.insert(0, (url, name))
    assert found == expected


def test_hero_shows_a_stable_and_an_unstable_time_step() -> None:
    web = _landing_page()
    hero = web[web.index('<figure class="figure-card') : web.index("</figure>")]
    assert "<img" not in hero and "<picture" not in hero  # a still inline SVG
    hottest = {
        key: float(value)
        for key, value in re.findall(r'data-show="(\w+)" data-max="([\d.]+)"', hero)
    }
    # below the limit the maximum principle holds (the plate only cools);
    # above it the solution leaves the range of the initial values
    assert 0 < hottest["stable"] < 1 < hottest["large"]
    assert f'id="hero-max">{hottest["stable"]:.2f}<' in hero
    assert re.findall(r'class="series( off)?" data-series="(\w+)"', hero) == [
        ("", "stable"),
        (" off", "large"),
    ]
    # every curve stays inside the drawing
    for path in re.findall(r' d="M([^"]+)"', hero):
        for point in path.split(" L"):
            x, y = map(float, point.split(","))
            assert 0 <= x <= 480 and 0 <= y <= 270


def test_website_renders_from_its_parts() -> None:
    web = _landing_page()
    assert f"numprog-{numprog.__version__}-py3-none-any.whl" in web
    start = re.search(r'class="btn primary" href="(\d\d_\w+)/"', web)
    assert start and start.group(1) in {c.slug for c in chs.CHAPTERS}
    part_pages = [_landing_page(f"part{p}.html") for p in chs.PARTS]
    pages = [web, *part_pages]
    assert set(_build_landing().pages()) == {"index.html"} | {
        f"part{p}.html" for p in chs.PARTS
    }
    for page in pages:
        assert "{{" not in page
        assert "badge" not in page and "erified" not in page
        for image in re.findall(r'(?:src|srcset)="assets/([^"]+)"', page):
            assert (ROOT / "assets" / image).is_file(), image
        for name in ("style.css", "motion.css", "app.js"):
            assert f'"{name}"' in page and (ROOT / "web" / name).is_file()


def _motion_block(path: Path) -> str:
    text = path.read_text()
    begin = text.index("/* ---- motion: begin")
    end = text.index("/* ---- motion: end ---- */")
    return text[begin:end]


def test_motion_layer_is_the_same_on_the_landing_page_and_in_the_notebooks() -> None:
    # the design system's motion layer (bundle.css) is copied verbatim into
    # web/motion.css and the end of notebooks/numerics.css
    landing = _motion_block(ROOT / "web" / "motion.css")
    notebooks = _motion_block(ROOT / "notebooks" / "numerics.css")
    assert landing == notebooks
    assert "@keyframes nx-rise" in landing and ".nx-progress" in landing
    # content is never hidden by default: the hiding animations sit inside
    # prefers-reduced-motion: no-preference
    guard = landing.index("@media (prefers-reduced-motion: no-preference)")
    assert landing.index("animation:") > guard


def test_cli_list_info_and_worksheet(capsys) -> None:
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert chs.PARTS[2] in out and chs.PARTS[3] in out
    assert out.index("Time integration") < out.index("Shared memory")
    assert cli.main(["list", "--part", "2"]) == 0
    assert "Shared memory" not in capsys.readouterr().out
    assert cli.main(["info", "17"]) == 0
    out = capsys.readouterr().out
    assert "notebooks/part2/17_flow.py" in out
    assert "tests/part2/ch17_flow/test_flow.py" in out
    assert cli.main(["worksheet", "17", "-n", "2"]) == 0
    assert "practice sheet, chapter 2.6\n" in capsys.readouterr().out
    for command in ("info", "worksheet"):
        with pytest.raises(SystemExit, match=r"no chapter 99; available: 2\.1, 2\.2"):
            cli.main([command, "99"])


def test_cli_open_and_test_commands(capsys) -> None:
    assert cli.main(["open", "2.5", "--dry-run"]) == 0  # as the reader sees it
    assert "16_finite_elements.py" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["open", "2.99"])
    assert "no chapter 2.99" in capsys.readouterr().err
    assert cli.main(["open", "16", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "marimo edit" in out
    assert out.strip().endswith("part2/16_finite_elements.py")
    assert cli.main(["open", "16", "--app", "--dry-run"]) == 0
    assert "marimo run" in capsys.readouterr().out
    assert cli.main(["test", "18", "--notebook", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "ch18_sparse_hpc_linalg/test_hpc_linalg.py" in out
    assert "ch18_sparse_hpc_linalg/test_dense_blocked.py" in out
    assert "-k 18_sparse_hpc_linalg" in out
    with pytest.raises(SystemExit, match="no chapter 99"):
        cli.main(["open", "99"])
    # a chapter of an earlier project: say where it is
    with pytest.raises(SystemExit, match="chapter 6 is part of numerics-explorer"):
        cli.main(["open", "6"])


def test_catalogue_codes_are_complete_and_unique() -> None:
    codes = chs.CATALOGUE_CODES
    assert len(codes) == len(set(codes)) == 89
    assert codes[0] == "A1" and codes[-1] == "Q11"
    for c in chs.CHAPTERS:
        assert len(set(c.codes)) == len(c.codes), c.slug
        assert set(c.codes) <= set(codes), c.slug


def test_every_catalogue_code_is_covered_elsewhere_open_or_not_planned() -> None:
    # finishing a task means adding its code to a chapter and removing it
    # from OPEN; this test fails until both are done
    covered = {code for c in chs.CHAPTERS for code in c.codes}
    groups = [covered, set(chs.ELSEWHERE), set(chs.OPEN), set(chs.NOT_PLANNED)]
    for i, first in enumerate(groups):
        for second in groups[i + 1 :]:
            assert not first & second, sorted(first & second)
    assert set().union(*groups) == set(chs.CATALOGUE_CODES)
    assert chs.coverage()["M4"] == ()
    assert chs.coverage()["J7"] == (17,)


def test_cli_coverage(capsys) -> None:
    assert cli.main(["coverage"]) == 0
    out = capsys.readouterr().out
    lines = {line.split()[0]: line for line in out.splitlines() if line[:2] == "  "}
    assert lines["J7"].split()[1:] == ["2.6"]  # positions, not file numbers
    assert not re.search(r"\bch\d", out)
    assert "numerics-explorer" in lines["A1"]
    assert "Pyodide" in out.split("Not planned")[1]
    covered = sum(1 for numbers in chs.coverage().values() if numbers)
    assert f"{covered} of 89 codes covered here" in out


def test_cli_output_into_a_closed_pipe_is_quiet() -> None:
    # `numprog list | head -3` closes the pipe early; that must not print a
    # BrokenPipeError traceback.
    proc = subprocess.Popen(
        [sys.executable, "-m", "numprog", "list"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc.stdout.readline()
    proc.stdout.close()
    stderr = proc.stderr.read().decode()
    proc.wait(timeout=60)
    assert "Traceback" not in stderr, stderr
