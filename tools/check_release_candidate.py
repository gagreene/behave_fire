"""Validate a version-only TestPyPI candidate commit against its release source."""

import argparse
import re
import subprocess
import tomllib

from build_pure_wheel import python_version

BINDINGS = "rust/crates/behave-py/Cargo.toml"
LOCK = "rust/Cargo.lock"


def _git(*args):
    """Read output from Git without translating line endings in committed files.

    :param args: Arguments passed to Git in the current checkout.
    :return: UTF-8 command output.
    """
    return subprocess.run(["git", *args], check=True, stdout=subprocess.PIPE).stdout.decode("utf-8")


def _validate_version_change(path, before, after, final, candidate):
    """Require the binding version to be the only changed line in a file.

    :param path: Name of the file being checked.
    :param before: File contents on the release source commit.
    :param after: File contents on the candidate commit.
    :param final: Final binding version.
    :param candidate: Cargo spelling of the release-candidate version.
    :return: None. Raises ValueError for any other change.
    """
    pattern = rf'(?m)(^name = "behave-py"\r?\n(?:#[^\n]*\n)*version = )"{re.escape(final)}"(?=\r?$)'
    expected, count = re.subn(pattern, lambda match: f'{match[1]}"{candidate}"', before)
    if count != 1 or after != expected:
        raise ValueError(f"{path} must change only the behave-py version from {final} to {candidate}")


def main():
    """Report candidate validity to the release workflow.

    :return: None. Exits nonzero with a diagnostic on a rejected candidate.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref")
    parser.add_argument("sha")
    args = parser.parse_args()
    try:
        validate(args.ref, args.sha)
    except (ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Invalid TestPyPI candidate: {error}\n")


def validate(ref, sha):
    """Match a candidate branch to its version and an approved release source.

    :param ref: Full GitHub branch reference.
    :param sha: Candidate commit used by the release workflow.
    :return: None. Raises an error if the candidate is outside the release policy.
    """
    manifest = _git("show", f"{sha}:{BINDINGS}")
    version = tomllib.loads(manifest)["package"]["version"]
    match = re.fullmatch(r"(\d+\.\d+\.\d+)-rc\.[1-9]\d*", version)
    if not match or ref != f"refs/heads/release/python-{python_version(version)}":
        raise ValueError("the candidate branch must match the Python RC version")

    commits = _git("rev-list", "--parents", "-n", "1", sha).split()
    if len(commits) != 2:
        raise ValueError("the candidate must have exactly one parent")
    parent = commits[1]
    ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", parent, "origin/pre_release"], check=False)
    if ancestry.returncode:
        raise ValueError("the candidate parent must be in pre_release history")
    paths = set(_git("diff", "--name-only", "-z", parent, sha).strip("\0").split("\0"))
    if paths != {BINDINGS, LOCK} or _git("diff", "--summary", parent, sha):
        raise ValueError(f"the candidate must change only the version in {BINDINGS} and {LOCK}")

    _validate_version_change(BINDINGS, _git("show", f"{parent}:{BINDINGS}"), manifest, match[1], version)
    _validate_version_change(LOCK, _git("show", f"{parent}:{LOCK}"), _git("show", f"{sha}:{LOCK}"), match[1], version)


if __name__ == "__main__":
    main()
