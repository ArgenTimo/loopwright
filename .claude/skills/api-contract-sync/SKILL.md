---
name: api-contract-sync
description: Keep every contract the runtime LLM depends on consistent across code and docs — engine/audio public API, effect names and params, SceneSpec and report schemas, CLI commands and flags, output contracts, prompt templates, the golden example. Use whenever such a name, signature, field or flag is added, renamed, removed or changes meaning. Builder-only.
---

The runtime model only knows what `docs/SCENE_AUTHORING.md`, `lw effects list --json`, the prompt
templates and the golden example tell it. Code that drifts from them produces scenes that fail in
ways that look like model stupidity.

## Contract surfaces and where each is documented
| Surface | Code | Must also update |
|---|---|---|
| Engine API (`Layer`, `FrameCtx`, `SceneCtx`, `P.*`, sprites) | `engine/` | ARCHITECTURE §7, SCENE_AUTHORING §5, §6, §14 |
| Effect names / params | `effects/` | `lw effects doc` → EFFECTS.md; SCENE_AUTHORING §5 list, §6 recipes, §14 |
| Audio API | `audio/` | ARCHITECTURE §8.2, SCENE_AUTHORING §7 |
| SceneSpec / reports / output contracts | `schema/`, `llm/contracts.py` | ARCHITECTURE §9, §10.4; SCENE_AUTHORING §11, §13, §14 |
| CLI commands / flags used by roles | `cli.py` | ARCHITECTURE §15, §10.2 tools; SCENE_AUTHORING §7.4, §8; `prompts/*.j2` |
| Check ids / thresholds | `checks/` | ARCHITECTURE §8.5, §12; SCENE_AUTHORING §4.5, §7.2 if purpose bands change |

## Procedure
1. Prefer **additive** changes: new optional param with a default, new effect, new flag. Renames
   and removals are allowed (solo project) but must be done everywhere in the same commit.
2. Update the table's documents. Then grep for stragglers:
   ```bash
   rg -n "<old_name>" docs prompts examples src tests
   ```
3. Bump `loopwright.ENGINE_API_VERSION` (minor for additive, major for breaking) and note it in
   DECISIONS.md.
4. Re-run the golden scene (`uv run pytest -m golden`) — it is the executable form of the
   SCENE_AUTHORING example.
5. If the change is breaking, existing `jobs/*/scene/*.py` may no longer build. Either leave them
   (they are pinned to the engine SHA recorded in the job) or run `uv run lw check` on the recent
   ones and fix — decide and log.
