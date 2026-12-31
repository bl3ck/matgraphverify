"""Unit tests for CI-authoritative RC calculation and RC-to-final promotion."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from release_version import compute_next_rc, resolve_current_version, resolve_promote  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "tag.gpgsign", "false")
    (repo / "README.md").write_text("init\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "chore: release v0.2.0")
    _git(repo, "tag", "-a", "v0.2.0", "-m", "release v0.2.0")
    return repo


def _commit(repo: Path, filename: str, message: str) -> str:
    (repo / filename).write_text(f"{message}\n", encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def test_next_rc_progression_and_current_version(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    # Already tagged HEAD skips RC creation and resolves stable PEP 440 version.
    skip = compute_next_rc(repo)
    assert skip["should_release"] == "false"
    assert resolve_current_version(repo)["pep440_version"] == "0.2.0"

    # First patch/fix commit creates v0.2.1-rc.1.
    _commit(repo, "a.txt", "fix(units): preserve meV prefix scaling")
    res1 = compute_next_rc(repo)
    assert res1["should_release"] == "true"
    assert res1["rc_tag"] == "v0.2.1-rc.1"
    assert res1["pep440_version"] == "0.2.1rc1"
    assert res1["target_final_tag"] == "v0.2.1"
    assert resolve_current_version(repo)["pep440_version"] == "0.2.1.dev1"
    _git(repo, "tag", "-a", res1["rc_tag"], "-m", "rc1")
    assert resolve_current_version(repo)["pep440_version"] == "0.2.1rc1"

    # Another fix commit increments to v0.2.1-rc.2.
    _commit(repo, "b.txt", "docs(readme): clarify quickstart")
    res2 = compute_next_rc(repo)
    assert res2["rc_tag"] == "v0.2.1-rc.2"
    _git(repo, "tag", "-a", res2["rc_tag"], "-m", "rc2")

    # Adding a feature upgrades target to v0.3.0-rc.1.
    _commit(repo, "c.txt", "feat(bench): add CrabNet baseline")
    res3 = compute_next_rc(repo)
    assert res3["bump"] == "minor"
    assert res3["rc_tag"] == "v0.3.0-rc.1"
    assert res3["pep440_version"] == "0.3.0rc1"
    _git(repo, "tag", "-a", res3["rc_tag"], "-m", "rc3")

    # Subsequent fix keeps minor level (v0.3.0-rc.2) because feat exists ahead of v0.2.0.
    _commit(repo, "d.txt", "fix(ui): reset scroll on tab change")
    res4 = compute_next_rc(repo)
    assert res4["bump"] == "minor"
    assert res4["rc_tag"] == "v0.3.0-rc.2"
    _git(repo, "tag", "-a", res4["rc_tag"], "-m", "rc4")

    # Breaking commit jumps target to major v1.0.0-rc.1.
    _commit(repo, "e.txt", "feat(verifier)!: update output schema")
    res5 = compute_next_rc(repo)
    assert res5["bump"] == "major"
    assert res5["rc_tag"] == "v1.0.0-rc.1"
    assert res5["pep440_version"] == "1.0.0rc1"


def test_resolve_promote_latest_and_explicit_rc(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    c1 = _commit(repo, "feat1.txt", "feat(judge): add multi-vendor suite")
    _git(repo, "tag", "-a", "v0.3.0-rc.1", "-m", "rc1")
    c2 = _commit(repo, "fix2.txt", "fix(ui): render 3-seed MAE table")
    _git(repo, "tag", "-a", "v0.3.0-rc.2", "-m", "rc2")
    _commit(repo, "post.txt", "docs: work after rc2")

    # Auto-resolution picks latest unpromoted RC (v0.3.0-rc.2) pinned to c2, not HEAD.
    promo = resolve_promote(repo, requested_rc="", ref="HEAD")
    assert promo["rc_tag"] == "v0.3.0-rc.2"
    assert promo["rc_commit"] == c2
    assert promo["final_tag"] == "v0.3.0"
    assert promo["pep440_version"] == "0.3.0"
    assert promo["previous_stable_tag"] == "v0.2.0"

    # Explicit older RC still pins exact c1.
    promo_c1 = resolve_promote(repo, requested_rc="v0.3.0-rc.1", ref="HEAD")
    assert promo_c1["rc_commit"] == c1
    assert promo_c1["final_tag"] == "v0.3.0"

    # After creating final v0.3.0, auto-resolution refuses until a newer RC exists.
    _git(repo, "tag", "-a", "v0.3.0", "-m", "final", c2)
    with pytest.raises(ValueError, match="No unpromoted RC tag"):
        resolve_promote(repo, requested_rc="", ref="HEAD")
