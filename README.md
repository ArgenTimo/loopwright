# Loopwright

Turns a short text prompt into a finished, upload-ready **long-form (3–10 h) seamlessly looping
pixel-art ambience video with a non-repeating soundscape**, and schedules it on YouTube.

The video is produced by **code, not by generative video models**: an LLM (Claude, through the
`claude` CLI in headless mode) composes each scene from a tested effect library and writes a small
amount of scene-specific Python. Audio is procedural synthesis plus CC0 field recordings, rendered
for the full duration so it never audibly loops. Every job is fully described by `spec.json` +
`scene/*.py` + a seed, so any video can be re-rendered bit-identically.

## How to use

### Install

```bash
git clone <this repo> && cd loopwright
uv sync                      # Python 3.12 toolchain + dependencies
uv run lw --version
```

Requirements: [uv](https://docs.astral.sh/uv/), **ffmpeg/ffprobe with libx264** (`ffmpeg -encoders |
grep libx264`), and the **`claude` CLI** signed in to your Claude subscription (`claude --version`).
Loopwright never calls the Anthropic HTTP API and never needs an API key; it drives your
subscription through `claude -p`. A machine with 8+ cores and ~20 GB free disk is comfortable.

### The UI (recommended)

```bash
uv run lw ui                 # http://127.0.0.1:8765, bound to localhost only
uv run lw ui --port 8801     # if something else already owns 8765
```

If the port is taken, Loopwright says so and names the program holding it rather than starting
and sending you to someone else's page.

Type a prompt, pick a purpose (auto / sleep / focus / relax) and press Start. The scene fills the
window as it is built; the stage chip shows where the pipeline is (SPEC → DEDUP → AUTHOR → CHECK →
CRITIQUE → AUDIO → …). When a preview exists it plays looped and muted. **Stop** cancels the current
stage immediately and keeps the workspace, **Resume** continues from the last completed stage, and
typing a note with a job selected sends it as a revision. **Save video** renders the full-length
file (1 / 3 / 8 / 10 h) and offers a download; **Upload** appears only once YouTube credentials are
configured. The left drawer is the job history, the right drawer shows the spec, the critic's
scores, the check tables, pending assets and the LLM call log.

### The CLI

The UI and the CLI share one database and one pipeline, so a job started in either is visible in the
other.

```bash
uv run lw new "night shift in an orbital observatory, for focus"   # create + run to the approval gate
uv run lw status [<job>]            # where everything stands
uv run lw review <job>              # one-screen summary before you approve
uv run lw approve <job> [--publish-at ISO8601]
uv run lw revise  <job> --note "make the planet smaller and dim the LEDs"
uv run lw reject  <job> --reason "concept is a duplicate"
uv run lw render  <job> [--hours 8] # final loop + audio + mux + render QC
uv run lw upload  <job>             # private, scheduled
uv run lw stop <job> | run <job>    # cancel / resume
uv run lw ideas --n 10 --create     # let the ideator propose fresh concepts
uv run lw gc --older-than 14d       # delete render/ of uploaded jobs
```

Exit codes: `0` ok, `2` validation failure, `3` check failure, `4` quota or rate limit, `1` other.

### Where files go

```
jobs/<YYYYMMDD>-<slug>-<hex>/    one job
├── spec.json                    the scene plan (committed)
├── scene/scene.py, audio.py     LLM-written code (committed)
├── preview/                     contact/motion/seam sheets, keyframes, preview.mp4
├── reports/                     check.json, critique_N.json, audio_qc.json, render_qc.json …
├── render/                      loop.mp4, audio.flac, final.mp4, thumbnail.jpg (disposable)
└── llm/                         one JSON log per LLM call
data/loopwright.db               jobs, events, dedup registry, upload quota
assets/audio/                    CC0 recordings + manifest.jsonl (procedural assets need no files)
```

`render/` is gitignored and safe to delete after upload (`lw gc`). Everything needed to re-render a
video is committed.

### Credentials (optional)

Both are optional; without them Loopwright still produces finished videos, using procedurally
synthesised audio and leaving the upload step to you.

**Freesound** (extra CC0 field recordings). Get a free API key at
<https://freesound.org/apiv2/apply/> and export it:

```bash
export FREESOUND_API_KEY=...      # name configurable via [freesound] api_key_env
uv run lw assets fetch "hull creak" --tags creak,metal --limit 5
uv run lw assets approve <asset_id>   # fetched assets are pending until you approve them
```

**YouTube** (scheduled uploads). Create an OAuth 2.0 **Desktop app** client in a Google Cloud project
with the YouTube Data API v3 enabled, download the client secret, and place it at
`~/.config/loopwright/client_secret.json` (or point `LW_YOUTUBE_CLIENT_SECRET` at it). The first
`lw upload` opens the consent flow and stores the token at `~/.config/loopwright/youtube_token.json`
(mode 0600). Review `[publish]` in `loopwright.toml` first: `contains_synthetic_media` and
`category_id` are policy decisions Loopwright deliberately leaves to you.

### Configuration

`loopwright.toml` in the repository root (all keys optional, see `src/loopwright/config.py` for
defaults): LLM model and timeouts, render workers and budgets, audio loudness targets per purpose,
check thresholds, dedup thresholds, publishing cadence and quota.

## Documentation

| File | What it is |
|---|---|
| `docs/ARCHITECTURE.md` | Source of truth: invariants, engine/audio APIs, schemas, pipeline, UI, milestones |
| `docs/SCENE_AUTHORING.md` | What the runtime LLM reads when it writes a scene |
| `docs/EFFECTS.md` | Generated effect catalogue (`lw effects doc`) |
| `docs/DECISIONS.md` | Why things are the way they are |
| `docs/PROGRESS.md` | Milestone status and evidence |

## Development

```bash
uv run pytest -m "not slow"        # fast tier
uv run pytest                      # everything incl. slow, golden, perf
uv run ruff check --fix . && uv run ruff format .
uv run mypy                        # strict on engine, audio, schema
uv run lw effects doc              # regenerate docs/EFFECTS.md
```
