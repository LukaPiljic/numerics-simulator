// theme toggle; the choice is remembered when storage is available
// (a saved choice is applied before first paint by the inline script in <head>)
(function () {
  var root = document.documentElement;
  document.getElementById("theme").addEventListener("click", function () {
    var dark = root.dataset.theme
      ? root.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  });
})();

// header search: every chapter (the JSON in #search-index, written by
// scripts/build_landing.py) matched by number, title and topics. Arrow keys
// move through the results, Enter opens one, Escape closes, "/" focuses.
(function () {
  var input = document.getElementById("search");
  var list = document.getElementById("search-results");
  var source = document.getElementById("search-index");
  if (!input || !list || !source) return;
  var chapters = JSON.parse(source.textContent);
  var active = -1;
  var shown = [];

  function norm(s) {
    return s.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[–—-]/g, " ");
  }
  chapters.forEach(function (c) {
    c.text = norm([c.label, c.title].concat(c.tags, c.keywords || []).join(" "));
  });
  function esc(s) {
    return s.replace(/[&<>"]/g, function (ch) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]; });
  }
  // the matched words marked: find them in the raw text, then escape the
  // pieces (so a match never splits an entity)
  function mark(s, words) {
    var hit = new Array(s.length).fill(false);
    var low = s.toLowerCase();
    words.forEach(function (w) {
      if (w.length < 2) return;
      for (var at = low.indexOf(w); at !== -1; at = low.indexOf(w, at + 1)) {
        for (var k = at; k < at + w.length; k++) hit[k] = true;
      }
    });
    var out = "";
    for (var i = 0; i < s.length;) {
      var j = i;
      while (j < s.length && hit[j] === hit[i]) j++;
      out += hit[i] ? "<mark>" + esc(s.slice(i, j)) + "</mark>" : esc(s.slice(i, j));
      i = j;
    }
    return out;
  }
  function score(c, words) {
    var s = 0;
    for (var i = 0; i < words.length; i++) {
      var w = words[i];
      if (/^\d+(\.\d*)?$/.test(w)) {
        // "2.3" is a chapter, "2" or "2." every chapter of Part 2
        if (w === c.number) s += 10; else if (c.number.split(".")[0] === w.replace(".", "")) s += 5; else return 0;
      } else if (c.text.indexOf(w) === -1) {
        return 0;
      } else {
        s += norm(c.title).indexOf(w) !== -1 ? 3 : 1;
      }
    }
    return s;
  }
  function render() {
    var q = norm(input.value.trim());
    if (!q) { close(); return; }
    var words = q.split(/\s+/);
    shown = chapters
      .map(function (c, i) { return { c: c, s: score(c, words), i: i }; })
      .filter(function (r) { return r.s > 0; })
      .sort(function (a, b) { return b.s - a.s || a.i - b.i; })
      .slice(0, 8)
      .map(function (r) { return r.c; });
    active = shown.length ? 0 : -1;
    if (!shown.length) {
      list.innerHTML = '<li class="r-empty" role="presentation">No chapter matches “' + esc(input.value.trim()) + "”.</li>";
    } else {
      list.innerHTML = shown.map(function (c, i) {
        var tags = c.tags.filter(function (t) { return words.some(function (w) { return norm(t).indexOf(w) !== -1; }); });
        // the topics that matched, or the chapter's first topics
        var meta = (tags.length ? tags : c.tags).slice(0, 3).join(", ");
        return '<li role="option" id="sr-' + i + '" aria-selected="' + (i === active) + '">' +
          '<a href="' + c.href + '" tabindex="-1"><span class="r-no">' + c.number + "</span>" +
          '<span class="r-title">' + mark(c.title, words) + "</span>" +
          '<span class="r-meta">' + mark(meta, words) + "</span></a></li>";
      }).join("");
    }
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    input.setAttribute("aria-activedescendant", active >= 0 ? "sr-0" : "");
  }
  function move(step) {
    if (!shown.length) return;
    active = (active + step + shown.length) % shown.length;
    list.querySelectorAll("[role=option]").forEach(function (li, i) {
      li.setAttribute("aria-selected", String(i === active));
      if (i === active) li.scrollIntoView({ block: "nearest" });
    });
    input.setAttribute("aria-activedescendant", "sr-" + active);
  }
  function close() {
    list.hidden = true;
    list.innerHTML = "";
    shown = [];
    active = -1;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }
  input.addEventListener("input", render);
  input.addEventListener("focus", function () { if (input.value.trim()) render(); });
  input.addEventListener("keydown", function (e) {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "Enter" && active >= 0) { e.preventDefault(); location.href = shown[active].href; }
    else if (e.key === "Escape") { input.value = ""; close(); input.blur(); }
  });
  // a click on a result follows its link before the input loses focus
  list.addEventListener("mousedown", function (e) { e.preventDefault(); });
  input.addEventListener("blur", function () { setTimeout(close, 0); });
  document.addEventListener("keydown", function (e) {
    var t = e.target;
    var typing = t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
    if (e.key === "/" && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      input.focus();
    }
  });
})();

// hero figure: switch between the two time steps
(function () {
  var buttons = document.querySelectorAll(".figure-head .seg button");
  buttons.forEach(function (b) {
    b.addEventListener("click", function () {
      buttons.forEach(function (o) { o.setAttribute("aria-pressed", String(o === b)); });
      document.querySelectorAll(".plot g.series").forEach(function (g) {
        g.classList.toggle("off", g.getAttribute("data-series") !== b.dataset.show);
      });
      document.getElementById("hero-max").textContent = b.dataset.max;
    });
  });
})();

// A link to an anchor that is not on this page (a chapter's card on another
// page) goes where chapters-nav.json (scripts/build_landing.py) says.
(function () {
  var id = decodeURIComponent(location.hash.slice(1));
  if (!id || document.getElementById(id) || !window.fetch) return;
  fetch("chapters-nav.json").then(function (r) { return r.ok ? r.json() : null; }).then(function (data) {
    var target = data && data.pages && data.pages[id];
    if (!target) return;
    var url = new URL(target, location.href);
    if (url.pathname !== location.pathname || url.hash !== location.hash) location.replace(url.href);
  }).catch(function () {});
})();

// copy the commands without prompts and comments
var copyBtn = document.querySelector("[data-copy]");
if (copyBtn) copyBtn.addEventListener("click", function (ev) {
  var text = "uv sync\nuv run numprog list\nuv run pytest\nuv run numprog open 2.6";
  var btn = ev.currentTarget;
  function done(label) { btn.textContent = label; setTimeout(function () { btn.textContent = "Copy"; }, 1500); }
  if (navigator.clipboard) navigator.clipboard.writeText(text).then(function () { done("Copied"); }, function () { done("Failed"); });
});
