---
name: external-integrations
description: Rules for Loopwright code that leaves the process — the `claude -p` LLM bridge, YouTube Data API upload, Freesound API — covering environment scrubbing, LW_RUNTIME, timeouts, error classes, retries, quota, credentials, and testing with fakes and recorded fixtures instead of mocks. Use when writing or changing src/loopwright/llm/, publish/youtube.py, audio/assets.py fetch, or their tests. Builder-only.
---

## Common rules
- Every call has a timeout. Every retry has a budget. No silent `except: return None`.
- Distinguish **absent** (return `None` / empty) from **could not ask** (raise). Error classes:
  `CredentialInvalid` (never retried), `RateLimited(retry_after)`, `UpstreamError` (5xx/timeouts
  after retries), `ContractError` (response didn't match expected shape).
- Log method, endpoint shape, status, latency, job id. Never bodies, never credentials.
- Credentials only from environment or files outside the repo; never in argv, logs, prompts,
  reports, or test fixtures.

## `claude -p` bridge
- Build the child env from `os.environ` minus `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`; add
  `LW_RUNTIME=1`. Warn once if the parent had those keys.
- `cwd` = the job directory. Prompt passed via argv is fine (no secrets in it); if a prompt is
  very long, pass it on stdin — verify the installed CLI supports that (`claude --help`) and record
  the choice in DECISIONS.md.
- Run in its own process group; on timeout kill the group.
- Parse `--output-format json`; extract the last fenced ```json block from the result text;
  validate with pydantic; one `--resume` retry with the validation error.
- Usage-limit detection → `RateLimited` → pipeline state `WAITING_QUOTA`. Keep the detection
  patterns in one place with a test per known message.
- **Testing:** `tests/fakes/fake_claude.py` installed as an executable on `PATH` in tests. Scenario
  chosen by env `FAKE_CLAUDE_SCENARIO` (`ok_author`, `bad_json_then_ok`, `usage_limit`, `timeout`,
  `writes_outside_sandbox`, …). It really writes files into cwd like the real CLI would. Real CLI
  tests are `@pytest.mark.external` and consume the subscription — run them deliberately.

## YouTube Data API
- OAuth installed-app flow; token at `~/.config/loopwright/youtube_token.json` (0600), never in
  the repo. Request the minimum scope (`youtube.upload`); add a broader scope only if
  `thumbnails.set` rejects it, and record that in DECISIONS.md.
- Resumable upload with chunking; retry 5xx and connection resets with exponential backoff;
  never retry 4xx except 429.
- Quota counter in SQLite incremented **before** the call (a failed insert still costs quota).
- Upload private with `publishAt`; the human decides publication policy fields via config.
- **Testing:** a fake with real state (videos dict, quota counter, injectable failures including
  "upload succeeded but response lost"); contract tests run against the fake and recorded fixtures
  of the real API (`tests/fixtures/youtube/*.json`, scrubbed of ids/tokens).

## Freesound
- API key from `FREESOUND_API_KEY` env. Search with license filter for CC0 only; re-check the
  license field on each result before download.
- Respect rate limits (429 + retry-after). Cache search responses by query for a day during
  development to spare quota.
- Store provenance in the manifest: id, url, author, license, download date.
- **Testing:** recorded fixtures for search/download; a fake for pipeline tests.
