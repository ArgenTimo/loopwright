"""Threshold calibration of the hashing embedder on the labelled pairs (ARCHITECTURE §13, §16).

Duplicate pairs must land at or above the review threshold (so a duplicate is at least judged);
distinct pairs must stay below the reject threshold (so a distinct concept is never auto-rejected).
The measured ranges are printed so a re-tuning has numbers to look at.
"""

from __future__ import annotations

import json
from pathlib import Path

from loopwright.registry.embed import HASHING_NAME, HashingEmbedder
from loopwright.registry.store import THRESHOLDS, thresholds_for

PAIRS = Path(__file__).parent / "fixtures" / "pairs.json"


def _scores(emb: HashingEmbedder, pairs: list[dict[str, str]]) -> list[tuple[float, str]]:
    out = []
    for p in pairs:
        v = emb.encode([p["a"], p["b"]])
        out.append((float(v[0] @ v[1]), p["note"]))
    return out


def test_pairs_file_is_large_enough_and_canonical() -> None:
    data = json.loads(PAIRS.read_text())
    assert len(data["duplicate"]) >= 12 and len(data["distinct"]) >= 12
    from loopwright.registry.store import validate_dedup_text

    for kind in ("duplicate", "distinct"):
        for p in data[kind]:
            validate_dedup_text(p["a"])
            validate_dedup_text(p["b"])
            assert p["a"] != p["b"], p["note"]


def test_hashing_thresholds_separate_the_labelled_pairs(capsys) -> None:
    data = json.loads(PAIRS.read_text())
    emb = HashingEmbedder()
    reject, review = thresholds_for(emb.name)
    assert (reject, review) == THRESHOLDS[HASHING_NAME] and review < reject

    dups = _scores(emb, data["duplicate"])
    dist = _scores(emb, data["distinct"])
    dup_min, dup_max = min(s for s, _ in dups), max(s for s, _ in dups)
    dist_min, dist_max = min(s for s, _ in dist), max(s for s, _ in dist)
    with capsys.disabled():
        print(
            f"\n[calibration {emb.name}] duplicates {dup_min:.3f}..{dup_max:.3f} (n={len(dups)}), "
            f"distinct {dist_min:.3f}..{dist_max:.3f} (n={len(dist)}); "
            f"review={review}, reject={reject}; "
            f"auto-rejected duplicates {sum(s >= reject for s, _ in dups)}/{len(dups)}, "
            f"distinct sent to judge {sum(s >= review for s, _ in dist)}/{len(dist)}"
        )

    below_review = [(round(s, 3), n) for s, n in dups if s < review]
    assert not below_review, f"duplicates that would pass unjudged: {below_review}"
    auto_rejected = [(round(s, 3), n) for s, n in dist if s >= reject]
    assert not auto_rejected, f"distinct pairs that would be auto-rejected: {auto_rejected}"
    # Some margin on both sides so a small wording change does not flip the rule.
    assert dup_min - review >= 0.015, (dup_min, review)
    assert reject - dist_max >= 0.015, (dist_max, reject)
    # The rule must do real work: a clear share of duplicates is caught without an LLM call and
    # unrelated concepts are nowhere near the review band.
    assert sum(s >= reject for s, _ in dups) >= len(dups) // 2
    assert dist_min < 0.2


def test_config_thresholds_used_for_other_embedders() -> None:
    from loopwright.config import Config

    cfg = Config()
    assert thresholds_for("st:sentence-transformers/all-MiniLM-L6-v2", cfg) == (0.85, 0.75)
    cfg.dedup.reject, cfg.dedup.review = 0.9, 0.8
    assert thresholds_for("st:whatever", cfg) == (0.9, 0.8)
    assert thresholds_for("hashing-v1-256", cfg) == THRESHOLDS[HASHING_NAME]
