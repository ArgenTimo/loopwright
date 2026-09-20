"""Metadata lint and the YouTube upload payload (ARCHITECTURE §14.2, §14.3).

``lint_metadata`` turns ``spec.publish`` into a machine-readable report (``reports/metadata_lint.json``)
with the same shape as the visual/audio checks; ``build_payload`` turns it into the
``videos.insert`` request body. Both are pure functions of the spec plus config — they never read
the workspace — so the UI, the CLI and the PACKAGED stage all see identical verdicts.

| id | check | rule |
|---|---|---|
| M1 | title length | ≤ 90 characters (warning above 70) |
| M2 | title contents | a purpose keyword **and** the rendered duration ("8 Hours" / "8 Hour" / "8H") |
| M3 | banned claims | no medical/superlative claim (§14.2 list + ``cfg.lint.banned_terms``) in title, description or tags |
| M4 | tags | ≤ 15 tags, ≤ 500 characters in total |
| M5 | production note | the description contains ``cfg.publish.production_note`` |
| M6 | description | non-empty, ≤ 4500 characters |
| M7 | no links in title | no URL or bare domain in the title |
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from loopwright.config import Config
from loopwright.schema.reports import CheckItem, CheckReport
from loopwright.schema.spec import PublishPlan, SceneSpec

MAX_TITLE = 90
WARN_TITLE = 70
MAX_TAGS = 15
MAX_TAGS_CHARS = 500
MAX_DESCRIPTION = 4500

#: §14.2 banned claims. Matched case-insensitively on word boundaries, so "treatment" does not
#: trigger "treat" and "#10" does not trigger "#1".
BANNED_CLAIMS: tuple[str, ...] = (
    "cure",
    "treat",
    "therapy",
    "heal",
    "insomnia treatment",
    "guaranteed",
    "no ads",
    "#1",
    "best in the world",
)

#: A title must name what the video is for. One keyword of the job's purpose is enough.
PURPOSE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "sleep": ("sleep", "sleeping", "bedtime", "slumber", "night", "deep rest"),
    "focus": ("focus", "focused", "study", "studying", "concentration", "deep work", "work"),
    "relax": ("relax", "relaxing", "relaxation", "calm", "calming", "chill", "unwind", "ambience"),
}

CHECK_NAMES: dict[str, str] = {
    "M1": "title length",
    "M2": "title contents",
    "M3": "banned claims",
    "M4": "tags",
    "M5": "production note",
    "M6": "description",
    "M7": "no links in title",
}
LINT_IDS: list[str] = list(CHECK_NAMES)

_URL_RE = re.compile(
    r"(https?://|www\.|\b[a-z0-9][a-z0-9-]*\.(?:com|net|org|io|ai|tv|co|me|app|dev|link)\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------------- helpers
def _word_re(term: str) -> re.Pattern[str]:
    """``term`` with word-ish boundaries that also work for ``#1`` and multi-word phrases."""
    return re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)


def duration_regex(hours: int) -> re.Pattern[str]:
    """Matches "8 Hours", "8 Hour", "8-hour", "8H" — and only for exactly ``hours``."""
    return re.compile(rf"(?<!\d){int(hours)}\s*-?\s*(?:h|hr|hrs|hour|hours)(?!\w)", re.IGNORECASE)


#: Any duration phrase, whatever the number ("8 Hours", "10-hour", "3H").
ANY_DURATION = re.compile(r"(?<!\d)(\d{1,2})\s*-?\s*(?:h|hr|hrs|hour|hours)(?!\w)", re.IGNORECASE)


def retitle_for_hours(title: str, rendered_hours: int) -> str:
    """Rewrite the duration in ``title`` to the hours actually rendered (D-039).

    ``duration_hours`` in the spec is what the concept was planned for; the Save-video button and
    ``lw render --hours`` may render something else (1 h for a look at the real file, say). The
    title then states a duration the file does not have, which is the one thing M2 can reconcile
    mechanically. Pluralisation follows the rendered number. Titles with no duration phrase are
    returned unchanged, so M2 still fails on them.
    """
    word = "Hour" if int(rendered_hours) == 1 else "Hours"

    def sub(m: re.Match[str]) -> str:
        return f"{int(rendered_hours)} {word}"

    return ANY_DURATION.sub(sub, title, count=1)


def banned_terms(cfg: Config | None = None) -> list[str]:
    extra = list(cfg.lint.banned_terms) if cfg is not None else []
    return [*BANNED_CLAIMS, *(t.strip() for t in extra if t.strip())]


def find_banned(
    texts: Iterable[tuple[str, str]], cfg: Config | None = None
) -> list[dict[str, str]]:
    """Every banned term found, with the field it was found in (one hit per field and term)."""
    hits: list[dict[str, str]] = []
    terms = banned_terms(cfg)
    for field, text in texts:
        for term in terms:
            if _word_re(term).search(text):
                hits.append({"field": field, "term": term})
    return hits


def _item(
    cid: str,
    passed: bool,
    *,
    warning: bool = False,
    value: Any = None,
    threshold: Any = None,
    details: dict[str, Any] | None = None,
    fix_hint: str | None = None,
) -> CheckItem:
    return CheckItem(
        id=cid,
        name=CHECK_NAMES[cid],
        passed=passed,
        warning=warning,
        value=value,
        threshold=threshold,
        details=details or {},
        fix_hint=None if passed else fix_hint,
    )


def tags_chars(tags: Sequence[str]) -> int:
    """How YouTube counts a tag list: the terms plus one separator between them."""
    return len(",".join(tags))


# ------------------------------------------------------------------------------------- lint
def lint_metadata(spec: SceneSpec, cfg: Config, *, rendered_hours: int) -> CheckReport:
    """Run M1–M7 over ``spec.publish``. ``rendered_hours`` is the duration actually rendered
    (``flags.render_hours`` overrides ``spec.duration_hours``, D-003)."""
    plan = spec.publish
    if plan is None:
        raise ValueError("spec.publish is missing; the METADATA stage has not run")
    title = plan.title.strip()
    description = plan.description
    tags = list(plan.tags)
    purpose = spec.purpose
    items: list[CheckItem] = []

    # M1 title length
    items.append(
        _item(
            "M1",
            len(title) <= MAX_TITLE,
            warning=WARN_TITLE < len(title) <= MAX_TITLE,
            value=len(title),
            threshold=MAX_TITLE,
            details={"warn_above": WARN_TITLE, "title": title},
            fix_hint=f"shorten the title to at most {MAX_TITLE} characters",
        )
    )

    # M2 purpose keyword + duration
    keywords = PURPOSE_KEYWORDS[purpose]
    found_kw = [k for k in keywords if _word_re(k).search(title)]
    dur_re = duration_regex(rendered_hours)
    has_duration = bool(dur_re.search(title))
    items.append(
        _item(
            "M2",
            bool(found_kw) and has_duration,
            value=f"keyword={found_kw[0] if found_kw else '-'} duration={'yes' if has_duration else 'no'}",
            threshold=f"{purpose} keyword + {rendered_hours} hours",
            details={
                "keywords": list(keywords),
                "found": found_kw,
                "rendered_hours": rendered_hours,
                "has_duration": has_duration,
            },
            fix_hint=(
                f"the title must say what it is for (one of {', '.join(keywords[:4])}) and how long "
                f'it is (e.g. "{rendered_hours} Hours")'
            ),
        )
    )

    # M3 banned claims
    fields: list[tuple[str, str]] = [("title", title), ("description", description)]
    fields += [("tags", t) for t in tags]
    hits = find_banned(fields, cfg)
    items.append(
        _item(
            "M3",
            not hits,
            value=len(hits),
            threshold=0,
            details={"hits": hits[:10], "terms": banned_terms(cfg)},
            fix_hint=(
                "remove health/superlative claims: "
                + ", ".join(sorted({h["term"] for h in hits}))
                + " — describe the scene, never a medical effect"
            ),
        )
    )

    # M4 tags
    chars = tags_chars(tags)
    items.append(
        _item(
            "M4",
            len(tags) <= MAX_TAGS and chars <= MAX_TAGS_CHARS,
            value=f"{len(tags)} tags / {chars} chars",
            threshold=f"{MAX_TAGS} tags / {MAX_TAGS_CHARS} chars",
            details={"count": len(tags), "chars": chars},
            fix_hint=f"keep at most {MAX_TAGS} tags and {MAX_TAGS_CHARS} characters in total",
        )
    )

    # M5 production note
    note = cfg.publish.production_note.strip()
    has_note = bool(note) and _squash(note) in _squash(description)
    items.append(
        _item(
            "M5",
            has_note,
            value="present" if has_note else "missing",
            threshold="publish.production_note",
            details={"note": note},
            fix_hint=f"append the production note to the description verbatim: {note!r}",
        )
    )

    # M6 description
    n_desc = len(description)
    items.append(
        _item(
            "M6",
            0 < n_desc <= MAX_DESCRIPTION,
            value=n_desc,
            threshold=f"1..{MAX_DESCRIPTION}",
            fix_hint=f"the description must be non-empty and at most {MAX_DESCRIPTION} characters",
        )
    )

    # M7 no links in the title
    url = _URL_RE.search(title)
    items.append(
        _item(
            "M7",
            url is None,
            value=url.group(0) if url else "none",
            threshold="no url",
            fix_hint="move links into the description; the title must not contain a URL",
        )
    )
    return CheckReport.build("visual", items)


def _squash(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------------------- payload
def build_payload(
    plan: PublishPlan,
    cfg: Config,
    *,
    publish_at: str | None,
    privacy_status: str = "private",
) -> dict[str, Any]:
    """The ``videos.insert`` request body (§14.3). ``publishAt`` schedules the private video."""
    status: dict[str, Any] = {
        "privacyStatus": privacy_status,
        "selfDeclaredMadeForKids": False,
        # Human policy decision, never decided in code (§14.3).
        "containsSyntheticMedia": bool(cfg.publish.contains_synthetic_media),
    }
    if publish_at:
        status["publishAt"] = publish_at
    return {
        "snippet": {
            "title": plan.title.strip(),
            "description": plan.description,
            "tags": list(plan.tags),
            "categoryId": str(cfg.publish.category_id),
            "defaultLanguage": "en",
        },
        "status": status,
    }


__all__ = [
    "BANNED_CLAIMS",
    "CHECK_NAMES",
    "LINT_IDS",
    "MAX_DESCRIPTION",
    "MAX_TAGS",
    "MAX_TAGS_CHARS",
    "MAX_TITLE",
    "PURPOSE_KEYWORDS",
    "WARN_TITLE",
    "banned_terms",
    "build_payload",
    "duration_regex",
    "find_banned",
    "lint_metadata",
    "tags_chars",
]
