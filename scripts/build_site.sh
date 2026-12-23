#!/usr/bin/env bash
# Build the static website: every notebook as a WASM app that runs in the
# browser without any installation (Pyodide).
#
#   bash scripts/build_site.sh
#   python3 -m http.server -d site 8000   # then open http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf site notebooks/*/public/numprog-*.whl

# Pyodide cannot import the local package, so the notebooks install it from
# this wheel at startup. marimo copies the public/ folder next to a notebook
# into its export, so each part gets a copy (next to the fonts in
# public/fonts/, which the theme numerics.css loads). No .gitignore in
# public/: it would hide the tracked fonts from git.
uv build --wheel --no-create-gitignore --out-dir notebooks/part2/public
mkdir -p notebooks/part3/public
cp notebooks/part2/public/numprog-*.whl notebooks/part3/public/

# Notebooks live in notebooks/part2 and notebooks/part3; the site stays flat
# (site/<name>/), so the URLs do not depend on the part.
notebooks=(notebooks/part[0-9]/[0-9]*.py)
for nb in "${notebooks[@]}"; do
  name="$(basename "$nb" .py)"
  # Export from the notebook's folder: marimo's html-wasm export resolves the
  # theme (css_file="../numerics.css") and the page chrome
  # (html_head_file="../chrome.html") against the working directory, not
  # against the notebook, and would silently leave them out otherwise.
  (cd "$(dirname "$nb")" && uv run marimo export html-wasm "$name.py" -o "$PWD/../../site/$name" --mode run)
done

# Replace marimo's own tab icons in every notebook with the landing page's ∂
# (web/favicon.svg; web/icons/ holds the same mark as .ico/.png, which marimo's
# page and manifest still reference). Fail if marimo changes its icon markup.
for nb in "${notebooks[@]}"; do
  page="site/$(basename "$nb" .py)/index.html"
  grep -q '<link rel="icon" href="./favicon.ico" />' "$page" \
    || { echo "$page: marimo's icon link not found" >&2; exit 1; }
  sed -i 's|<link rel="icon" href="./favicon.ico" />|<link rel="icon" type="image/svg+xml" href="./favicon.svg" />\n    &|' "$page"
  cp web/favicon.svg web/icons/* "$(dirname "$page")/"
done

# marimo's defaults name every page "a marimo app" and its manifest "A Marimo
# App": describe the chapter instead (the card's question in web/chapters.json)
uv run python - "${notebooks[@]}" <<'PY'
import html, json, re, sys
from pathlib import Path

cards = json.loads(Path("web/chapters.json").read_text())["cards"]
for nb in sys.argv[1:]:
    name = Path(nb).stem
    page = Path("site", name, "index.html")
    text = page.read_text()
    title = html.unescape(re.search(r"<title>(.*?)</title>", text).group(1))
    card = cards.get(name)
    about = html.unescape(card["question"]) if card else "A bonus notebook."
    description = html.escape(f"Numerics Simulator, {title}. {about}")
    old = '<meta name="description" content="a marimo app" />'
    if old not in text:
        sys.exit(f"{page}: marimo's description tag not found")
    page.write_text(text.replace(old, f'<meta name="description" content="{description}" />'))
    manifest = page.parent / "manifest.json"
    data = json.loads(manifest.read_text())
    data.update(name=f"Numerics Simulator: {title}", short_name="Numerics")
    manifest.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
PY

# The export carries the exporting user's marimo theme ("light"); "system"
# lets marimo follow prefers-color-scheme like the landing page (it then puts
# .dark-theme on <body>, which switches the --nx-* tokens of numerics.css).
# Fail if marimo changes its config markup.
for nb in "${notebooks[@]}"; do
  page="site/$(basename "$nb" .py)/index.html"
  [ "$(grep -o '"theme": "[a-z]*"}' "$page" | wc -l)" = 1 ] \
    || { echo "$page: marimo's display theme setting not found" >&2; exit 1; }
  sed -i -E 's/"theme": "[a-z]+"\}/"theme": "system"}/' "$page"
done

# The same notebooks as Jupyter files, plus the wheel they import
mkdir -p site/ipynb
for nb in "${notebooks[@]}"; do
  name="$(basename "$nb" .py)"
  uv run marimo export ipynb "$nb" -o "site/ipynb/$name.ipynb"
done
cp notebooks/part2/public/numprog-*.whl site/ipynb/

# marimo's frontend bundle includes a stray Markdown file; the site does not need it
find site -mindepth 2 -maxdepth 2 -name '*.md' -delete

# Landing page: web/index.html filled in with the chapter cards
# (web/chapters.json, numprog.chapters), its stylesheets (style.css and the
# motion layer motion.css), its fonts, its script, and the README figures it
# shows
uv run python scripts/build_landing.py site/index.html
cp web/fonts.css web/style.css web/motion.css web/app.js web/favicon.svg site/
cp -r notebooks/part2/public/fonts site/fonts

# Licence texts of what the site ships: marimo's frontend with its packages
# and fonts, and our own fonts
mkdir -p site/licenses
cp web/licenses/*.txt notebooks/part2/public/fonts/OFL-*.txt site/licenses/
marimo_dir="$(uv run python -c 'import marimo, pathlib; print(pathlib.Path(marimo.__file__).parent)')"
cp "$marimo_dir"/third_party.txt site/licenses/marimo-third_party.txt
cp "$marimo_dir"/third_party_licenses.txt site/licenses/marimo-third_party_licenses.txt
cp "$marimo_dir"/../marimo-*.dist-info/licenses/LICENSE site/licenses/marimo-LICENSE.txt
mkdir -p site/assets
cp assets/*.png site/assets/

echo "Site built in site/ (${#notebooks[@]} notebooks)."
