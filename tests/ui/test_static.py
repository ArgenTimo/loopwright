"""Static frontend contract (ARCHITECTURE §21.2).

The UI has no build step and no test runner of its own, so these checks stand in for the things a
bundler or a type checker would otherwise catch: a module importing something that is not there, a
``getElementById`` for an id nobody put in the HTML, a stylesheet pulled from a CDN, an icon button
with no accessible name, or the pixel-art viewport losing ``image-rendering: pixelated``.

They are deliberately mechanical — they cannot tell you the UI looks good, only that it is wired
to itself and to the documented API.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "src" / "loopwright" / "ui" / "static"

REQUIRED_FILES = (
    "index.html",
    "style.css",
    "app.js",
    "api.js",
    "sse.js",
    "components/dom.js",
    "components/states.js",
    "components/toasts.js",
    "components/viewport.js",
    "components/joblist.js",
    "components/details.js",
    "components/popover.js",
)

#: Every endpoint the frontend is allowed to call — the §21.3 table, and nothing else.
ALLOWED_API_PATHS = {
    "/api/jobs",
    "/api/jobs/{id}",
    "/api/jobs/{id}/stop",
    "/api/jobs/{id}/resume",
    "/api/jobs/{id}/revise",
    "/api/jobs/{id}/render",
    "/api/jobs/{id}/upload",
    "/api/jobs/{id}/events",
    "/api/assets/{id}/approve",
    "/api/capabilities",
    "/files/jobs/{id}/{path}",
}

#: SSE event types of §21.3.
SPEC_EVENT_KINDS = {"state", "progress", "artifact", "render_progress", "llm", "error", "quota"}


def js_files() -> list[Path]:
    return sorted(p for p in STATIC.rglob("*.js"))


def read(rel: str) -> str:
    return (STATIC / rel).read_text(encoding="utf-8")


class Index(HTMLParser):
    """Just enough parsing to answer the questions below."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.scripts: list[dict[str, str]] = []
        self.links: list[dict[str, str]] = []
        self.buttons: list[dict[str, object]] = []
        self._stack: list[dict[str, object]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "script":
            self.scripts.append(a)
        if tag == "link":
            self.links.append(a)
        frame = {"tag": tag, "attrs": a, "text": "", "hidden": a.get("aria-hidden") == "true"}
        if tag == "button":
            self.buttons.append(frame)
        if tag not in {"br", "img", "input", "meta", "link", "hr"}:
            self._stack.append(frame)

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i]["tag"] == tag:
                del self._stack[i:]
                return

    def handle_data(self, data: str) -> None:
        if not data.strip():
            return
        # Text inside an aria-hidden element does not name anything.
        if any(f["hidden"] for f in self._stack):
            return
        for frame in self._stack:
            if frame["tag"] == "button":
                frame["text"] = f"{frame['text']} {data.strip()}"


@pytest.fixture(scope="module")
def index() -> Index:
    parser = Index()
    parser.feed(read("index.html"))
    return parser


# ------------------------------------------------------------------------------------- files


def test_required_files_exist() -> None:
    missing = [rel for rel in REQUIRED_FILES if not (STATIC / rel).is_file()]
    assert not missing, f"missing static files: {missing}"


def test_no_build_artifacts_or_dependencies() -> None:
    """No npm, no build step (§21.1): nothing but the hand-written sources may live here."""
    strays = [
        p.relative_to(STATIC).as_posix()
        for p in STATIC.rglob("*")
        if p.is_file() and p.suffix not in {".js", ".css", ".html", ".svg", ".png"}
    ]
    assert not strays, f"unexpected files in the static dir: {strays}"
    assert not (STATIC / "node_modules").exists()
    assert not (STATIC / "package.json").exists()


# ------------------------------------------------------------------------------------- no CDN


def test_no_remote_scripts_or_stylesheets(index: Index) -> None:
    html = read("index.html")
    assert '<script src="http' not in html
    assert "<script src='http" not in html
    for tag in index.scripts:
        src = tag.get("src", "")
        assert not src or src.startswith("./"), f"script src must be local: {src!r}"
    for tag in index.links:
        href = tag.get("href", "")
        if tag.get("rel") == "stylesheet":
            assert href.startswith("./"), f"stylesheet must be local: {href!r}"
        else:
            assert not href.startswith(("http://", "https://")), f"remote link: {href!r}"


def test_js_imports_are_relative_and_resolve() -> None:
    pattern = re.compile(r"""(?:^|\s)(?:import|export)\b[^;\n]*?from\s+["']([^"']+)["']""", re.M)
    dynamic = re.compile(r"""\bimport\(\s*["']([^"']+)["']\s*\)""")
    problems: list[str] = []
    for path in js_files():
        text = path.read_text(encoding="utf-8")
        for spec in pattern.findall(text) + dynamic.findall(text):
            if not spec.startswith("./") and not spec.startswith("../"):
                problems.append(f"{path.name}: bare/remote import {spec!r}")
                continue
            target = (path.parent / spec).resolve()
            if not target.is_file():
                problems.append(f"{path.name}: import {spec!r} does not resolve")
            elif STATIC.resolve() not in target.parents and target.parent != STATIC.resolve():
                problems.append(f"{path.name}: import {spec!r} escapes the static dir")
    assert not problems, problems


# ------------------------------------------------------------------------------------- wiring


def test_every_element_id_used_by_js_exists_in_the_html(index: Index) -> None:
    html_ids = set(index.ids)
    used = re.compile(r"""(?:\$|document\.getElementById)\(\s*["']([A-Za-z0-9_-]+)["']\s*\)""")
    popovers = re.compile(r"""new\s+Popover\(\s*["']([^"']+)["']\s*,\s*["']([^"']+)["']\s*\)""")
    missing: list[str] = []
    for path in js_files():
        text = path.read_text(encoding="utf-8")
        wanted = set(used.findall(text))
        for panel, anchor in popovers.findall(text):
            wanted |= {panel, anchor}
        for element_id in sorted(wanted - html_ids):
            missing.append(f"{path.name}: #{element_id}")
    assert not missing, f"JS references ids that index.html does not define: {missing}"


def test_html_ids_are_unique(index: Index) -> None:
    dupes = {i for i in index.ids if index.ids.count(i) > 1}
    assert not dupes, f"duplicate ids: {sorted(dupes)}"


def test_api_client_only_calls_documented_endpoints() -> None:
    """Template every URL in api.js back to its §21.3 row."""
    text = read("api.js")
    urls = re.findall(r"""["'`](/(?:api|files)/[^"'`]*)["'`]""", text)
    assert urls, "no API paths found in api.js — did the client move?"
    seen = set()
    for url in urls:
        templated = re.sub(r"\$\{[^}]+\}", "{id}", url).split("?")[0].rstrip("/")
        # fileUrl builds ".../{id}/" + the joined path segments
        if templated.startswith("/files/jobs/{id}"):
            templated = "/files/jobs/{id}/{path}"
        seen.add(templated)
    unknown = seen - ALLOWED_API_PATHS
    assert not unknown, f"api.js calls endpoints outside ARCHITECTURE §21.3: {sorted(unknown)}"


def test_sse_handles_exactly_the_spec_event_kinds() -> None:
    kinds = set(
        re.findall(r'"([a-z_]+)"', read("sse.js").split("EVENT_KINDS = [")[1].split("]")[0])
    )
    assert kinds == SPEC_EVENT_KINDS, (
        f"sse.js kinds {sorted(kinds)} != §21.3 {sorted(SPEC_EVENT_KINDS)}"
    )
    app = read("app.js")
    unhandled = [k for k in SPEC_EVENT_KINDS if f'case "{k}"' not in app]
    assert not unhandled, f"app.js ignores SSE events: {unhandled}"


def test_the_ui_never_polls_for_progress() -> None:
    """§21.3: progress arrives over SSE only. A timer may refresh the job *list*, nothing else."""
    app = read("app.js")
    for call in re.findall(r"setInterval\s*\(", app):
        raise AssertionError(f"app.js uses {call} — progress must come from the event stream")


# ------------------------------------------------------------------------------------- CSS


def test_dark_theme_tokens_defined() -> None:
    css = read("style.css")
    root = css.split(":root {", 1)[1].split("}", 1)[0]
    for token in ("--bg", "--bg-panel", "--fg", "--fg-dim", "--accent", "--border", "--danger"):
        assert f"{token}:" in root, f"missing dark theme token {token}"
    assert "color-scheme: dark" in root
    assert re.search(r"body\s*\{[^}]*background:\s*var\(--bg\)", css), "body must paint the dark bg"


def test_viewport_is_pixelated_and_16_by_9() -> None:
    css = read("style.css")
    block = css.split(".viewport {", 1)[1].split("}", 1)[0]
    assert "image-rendering: pixelated" in block, "the pixel-art viewport must not be smoothed"
    assert "aspect-ratio: 16 / 9" in block
    media = css.split(".vp-media {", 1)[1].split("}", 1)[0]
    assert "image-rendering: pixelated" in media
    # It has to actually fill the window, not sit at some fixed size.
    assert "min(100cqw, 100cqh * 16 / 9)" in css


def test_disabled_and_focus_states_are_styled() -> None:
    css = read("style.css")
    assert ".btn:disabled" in css, "disabled controls must look disabled"
    assert "focus-visible" in css, "keyboard focus must be visible"


# ------------------------------------------------------------------------------------- a11y


def test_icon_only_buttons_have_accessible_names(index: Index) -> None:
    nameless = [
        b["attrs"].get("id") or b["attrs"].get("class")
        for b in index.buttons
        if not str(b["text"]).strip() and not b["attrs"].get("aria-label")
    ]
    assert not nameless, f"icon-only buttons without aria-label: {nameless}"


def test_controls_are_labelled(index: Index) -> None:
    html = read("index.html")
    for element_id in ("prompt", "purpose", "publish-at"):
        assert f'for="{element_id}"' in html, f"#{element_id} has no <label>"


def test_live_regions_announce_state(index: Index) -> None:
    html = read("index.html")
    assert 'id="toasts"' in html and "aria-live" in html
    assert 'role="alert"' in html, "the backend-down banner must be announced"


# ------------------------------------------------------------------------------- served by the app


def test_app_serves_every_static_asset(pipe, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The real frontend, mounted by the real app: index plus every file it pulls in."""
    from fastapi.testclient import TestClient

    from loopwright.paths import get_paths
    from loopwright.ui.app import create_app

    app = create_app(db=pipe.db, cfg=pipe.cfg, paths=get_paths(), worker=None, static_dir=STATIC)
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "Loopwright" in root.text
        assert root.headers["content-type"].startswith("text/html")
        for rel in REQUIRED_FILES:
            res = client.get(f"/{rel}")
            assert res.status_code == 200, f"/{rel} → {res.status_code}"
            expected = {"js": "javascript", "css": "css", "html": "html"}[rel.rsplit(".", 1)[1]]
            assert expected in res.headers["content-type"], (rel, res.headers["content-type"])
