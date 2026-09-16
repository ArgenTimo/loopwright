# `.claude/settings.json` — rationale

Solo-developer profile for Loopwright. One person owns the repo, commits go straight to `main`,
there are no pull requests, no tracker, no reviewers to protect. The harness is tuned for speed:
**allow almost everything, deny only what is irreversible or leaks a credential.**

## What was removed from the universal harness and why

| Removed | Why it doesn't apply here |
|---|---|
| `scope-guard.sh` (worktree + protected paths) | single checkout, no CI config to protect, no parallel tickets |
| `pre-push-guard.sh` (no push to default branch) | pushing to `main` IS the workflow |
| `pr-create-guard.sh` (draft-first) | no PRs |
| deny on `git checkout main`, `git tag`, `gh release`, `curl`, `wget` | all legitimate for a solo dev (Freesound/HF downloads, releases) |
| deny on editing `.claude/settings.json` / hooks | you own the guard rails; change them when they get in the way |
| project-profile / capabilities / bootstrap machinery | one project, commands are written directly in `CLAUDE.md` |
| arbiter, ticket intake/plan, tracker report, PR lifecycle, correction rounds | replaced by one rule: decide → log in `docs/DECISIONS.md` → continue |

## What stays

| Entry | Why |
|---|---|
| `defaultMode: acceptEdits` + broad `allow` | no permission prompts during long build sessions |
| deny `sudo`, `rm -rf /`, `rm -rf ~` | irreversible |
| deny `git push --force` | the only way an agent can destroy history on the remote; do it yourself if ever needed |
| deny `env`, `printenv`, reads of `.env*`, `client_secret*.json`, `youtube_token*.json` | YouTube OAuth and Freesound credentials never enter the model context |
| `PostToolUse` → `py-autoformat.sh` | runs `ruff format` + `ruff check --fix` on the edited `.py` file. Never blocks. Removes a whole class of lint round-trips |
| `PreToolUse` → `secret-scan.sh` | only acts on `git commit`; blocks only on a real credential-shaped match in the staged diff |
| `Stop` → `stop-gate.sh` | fast tier only (`ruff check` + `pytest -m "not slow" -x`), skipped when no Python changed since the last green run, blocks **at most once** per stop. Also regenerates `docs/EFFECTS.md` when effects changed |

## Kill switches (environment variables)

| Variable | Effect |
|---|---|
| `LW_STOP_GATE=off` | disable the stop gate for this session |
| `LW_RUNTIME=1` | set by the Loopwright LLM bridge for runtime `claude -p` calls — all hooks become no-ops so scene authoring is never slowed by build-time checks |
