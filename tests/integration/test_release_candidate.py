"""Exercise the TestPyPI reference policy against actual Git commits."""

import subprocess
import sys
from pathlib import Path

import pytest

BINDINGS = "rust/crates/behave-py/Cargo.toml"
LOCK = "rust/Cargo.lock"
POLICY = Path(__file__).resolve().parents[2] / "tools/check_release_candidate.py"
REF = "refs/heads/release/python-0.9.0rc1"
BASE_REF = "refs/remotes/origin/pre_release"


# ---- helpers ----

def _check(root, ref=REF):
    return subprocess.run([sys.executable, str(POLICY), ref, _git(root, "rev-parse", "HEAD")],
                          cwd=root, text=True, capture_output=True, check=False)


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=True).stdout.strip()


def _write_versions(root, binding, dependency="1.0.0"):
    (root / BINDINGS).write_text(f'[package]\nname = "behave-py"\nversion = "{binding}"\n', encoding="utf-8")
    (root / LOCK).write_text(
        f'version = 3\n\n[[package]]\nname = "behave-py"\nversion = "{binding}"\n'
        f'\n[[package]]\nname = "fixture"\nversion = "{dependency}"\n', encoding="utf-8")


@pytest.fixture
def source(tmp_path, monkeypatch):
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Release test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "127547449+gagreene@users.noreply.github.com")
    _git(tmp_path, "init", "--quiet")
    (tmp_path / BINDINGS).parent.mkdir(parents=True)
    _write_versions(tmp_path, "0.9.0")
    _git(tmp_path, "add", "--", BINDINGS, LOCK)
    _git(tmp_path, "commit", "--quiet", "-m", "Release source")
    _git(tmp_path, "update-ref", BASE_REF, "HEAD")
    return tmp_path


# ---- release policy tests ----

def test_accepts_a_version_only_candidate_on_pre_release(source):
    _write_versions(source, "0.9.0-rc.1")
    _git(source, "commit", "--quiet", "-am", "Prepare RC")
    result = _check(source)
    assert result.returncode == 0, result.stderr


def test_rejects_a_ref_that_disagrees_with_the_candidate_version(source):
    _write_versions(source, "0.9.0-rc.1")
    _git(source, "commit", "--quiet", "-am", "Prepare RC")
    result = _check(source, "refs/heads/release/python-0.9.0rc2")
    assert result.returncode != 0
    assert "candidate branch" in result.stderr


def test_rejects_an_extra_commit_outside_pre_release(source):
    _git(source, "commit", "--quiet", "--allow-empty", "-m", "Unreviewed source")
    _write_versions(source, "0.9.0-rc.1")
    _git(source, "commit", "--quiet", "-am", "Prepare RC")
    result = _check(source)
    assert result.returncode != 0
    assert "pre_release" in result.stderr


def test_rejects_dependency_updates_disguised_as_an_rc_bump(source):
    _write_versions(source, "0.9.0-rc.1", dependency="1.1.0")
    _git(source, "commit", "--quiet", "-am", "Prepare RC")
    result = _check(source)
    assert result.returncode != 0
    assert LOCK in result.stderr


def test_rejects_other_files_in_the_candidate_commit(source):
    _write_versions(source, "0.9.0-rc.1")
    (source / "unexpected").write_text("extra change", encoding="utf-8")
    _git(source, "add", "--", BINDINGS, LOCK, "unexpected")
    _git(source, "commit", "--quiet", "-m", "Prepare RC")
    result = _check(source)
    assert result.returncode != 0
    assert "change only" in result.stderr
