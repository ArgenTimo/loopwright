from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from loopwright import ENGINE_API_VERSION
from loopwright.schema.reports import CheckItem, CheckReport


def _item(cid: str, passed: bool, warning: bool = False) -> CheckItem:
    return CheckItem(id=cid, name=f"check {cid}", passed=passed, warning=warning, value=1.5)


def test_build_all_passed() -> None:
    rep = CheckReport.build("visual", [_item("V1", True), _item("V2", True)], job_id="j1")
    assert rep.passed is True
    assert rep.summary == "2/2 passed"
    assert rep.failed_ids() == []
    assert rep.engine_api_version == ENGINE_API_VERSION
    assert rep.job_id == "j1" and rep.git_sha is None
    assert rep.created_at.endswith("+00:00")


def test_build_with_failures_and_warnings() -> None:
    items = [_item("V1", True), _item("V6", False), _item("V7", False), _item("V8", True, True)]
    rep = CheckReport.build("visual", items, git_sha="abc123")
    assert rep.passed is False
    assert rep.failed_ids() == ["V6", "V7"]
    assert rep.warning_ids() == ["V8"]
    assert rep.summary == "2/4 passed; failed: V6, V7; warnings: V8"
    assert rep.git_sha == "abc123"
    assert rep.get("V6").passed is False
    with pytest.raises(KeyError):
        rep.get("V99")


def test_item_defaults_and_scalar_types() -> None:
    it = CheckItem(id="V1", name="x", passed=True)
    assert it.value is None and it.threshold is None and it.details == {}
    assert it.fix_hint is None and it.duration_s == 0.0 and it.warning is False
    assert (
        CheckItem(id="V7", name="x", passed=False, value="skipped", threshold=1.5).value
        == "skipped"
    )
    with pytest.raises(ValidationError):
        CheckItem(id="V1", name="x", passed=True, bogus=1)  # type: ignore[call-arg]


def test_json_roundtrip() -> None:
    rep = CheckReport.build("audio", [_item("A1", False)], job_id="job")
    text = json.dumps(rep.model_dump(mode="json"))
    back = CheckReport.model_validate_json(text)
    assert back == rep
    with pytest.raises(ValidationError):
        CheckReport.model_validate({**rep.model_dump(mode="json"), "kind": "other"})
