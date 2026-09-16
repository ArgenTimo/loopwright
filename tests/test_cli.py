from __future__ import annotations

from loopwright.cli import app


def test_version(cli_runner) -> None:
    r = cli_runner.invoke(app, ["--version"])
    assert r.exit_code == 0 and "loopwright" in r.output


def test_status_empty(cli_runner, lw_root) -> None:
    r = cli_runner.invoke(app, ["status"])
    assert r.exit_code == 0 and "no jobs" in r.output
    r = cli_runner.invoke(app, ["status", "--json"])
    assert r.exit_code == 0 and r.output.strip() == "[]"


def test_new_without_run_then_status(cli_runner, lw_root) -> None:
    r = cli_runner.invoke(
        app,
        [
            "new",
            "night shift in an orbital observatory",
            "--purpose",
            "focus",
            "--run-until",
            "none",
        ],
    )
    assert r.exit_code == 0, r.output
    assert "created" in r.output
    r = cli_runner.invoke(app, ["status"])
    assert "CREATED" in r.output and "focus" in r.output
    job_id = r.output.split()[0]
    r = cli_runner.invoke(app, ["status", job_id, "--json"])
    assert r.exit_code == 0 and '"state": "CREATED"' in r.output


def test_unknown_job_exit_2(cli_runner, lw_root) -> None:
    r = cli_runner.invoke(app, ["status", "nope"])
    assert r.exit_code == 2


def test_config_defaults_and_toml(lw_root) -> None:
    from loopwright.config import load_config

    cfg = load_config()
    assert cfg.llm.model == "opus" and cfg.ui.port == 8765
    (lw_root / "loopwright.toml").write_text('[llm]\nmodel = "sonnet"\n[ui]\nport = 9000\n')
    cfg = load_config()
    assert cfg.llm.model == "sonnet" and cfg.ui.port == 9000
