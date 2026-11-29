# Standalone Rust packaging and publication

`rust/crates/behave-fire` is the independently versioned Rust library. The
`behave-py` crate is private and is never published to crates.io. The core has
no normal or build dependencies, Python callbacks, build-time data generation,
or external runtime tables. Its license is `MIT AND BSD-3-Clause`; the archive
retains the project license and historical NumPy/Intel notices. The current core
forbids unsafe code and contains no float32/SVML emulation.

The initial core version is `0.1.0`. Publication requires separate approval.
Changing only the core version (with its `rust/Cargo.lock` entry and the
version requirement in `behave-py`) is a version-only change. No manifest or lock
change needs new C++ comparison evidence unless it changes the pinned C++ reference.
A read-only crates.io query on 2026-11-04 returned no existing `behave-fire`
package. This does not reserve the name or establish ownership. Recheck both
before the first upload. Python rehearses on a temporary candidate branch from
`pre_release` and uses `v*` tags for production. The crate has its own version and
release tag. [Python release procedure](RELEASING.md)

## Local artifact verification

Use the Rust minimum declared in `rust/Cargo.toml` to generate the archive's
normalized manifest and lockfile. CI reads that declaration rather than
duplicating the version. From the repository root, run:

```text
cargo package --manifest-path rust/Cargo.toml -p behave-fire --locked
cargo package --list --manifest-path rust/Cargo.toml -p behave-fire --locked
python tools/check_crate_package.py rust/target/package/behave-fire-0.1.0.crate
cargo publish --dry-run --manifest-path rust/Cargo.toml -p behave-fire --locked
```

Run release verification from the exact clean commit being approved. The
checker enforces a 5 MiB compressed budget, embedded tables, notices, compact
fixtures, archive-local includes, and a self-contained normalized manifest.
Cargo's documented registry limit is currently 10 MB; recheck it when releasing.
The repository budget stays smaller. [Cargo publishing documentation](https://doc.rust-lang.org/cargo/reference/publishing.html)

`crate-validation.yml` extracts the archive in a separate Rust container with
no checkout and no Python interpreter. It runs packaged tests and doctests
(the `#[ignore]`d pinned C++ comparisons run only with `--include-ignored`, when the pinned reference changes),
the standalone example, and a separate downstream consumer. The consumer uses
default/custom fuels, embedded species, surface fire, mortality, and worker
counts 0/1/2/4. Its dependency points only at the extracted package. Linux
link inspection rejects Python and C++ runtime dependencies. These checks
establish archive independence; they do not prove registry installation.

## Pre-promotion rehearsal

Verify the standalone crate at the exact final `pre_release` SHA before promotion. Use the package and consumer results for the same source from full CI. For a local rehearsal, run the package and dry-run commands above and follow the independent consumer steps in crate-validation.yml against the extracted archive. Where manual dispatch is available, the following owner-authorized run executes the standalone validation without uploading a crate.

```sh
gh workflow run release-crate.yml --ref pre_release -f publish=false
```

Record the core version, tested SHA, package checks, and downstream consumer result in the promotion PR. The Python TestPyPI run also executes crate validation through full CI. It provides standalone evidence when the candidate changes only the Python binding version and matching lock entry.

## First publication

Approve the package name, independent version, released `master` commit, and upload separately. Complete crates.io account verification and confirm ownership before obtaining a scoped publication credential. Keep credentials out of source files, command output, and Git metadata.

Bootstrap the first upload from the approved released commit using the explicit `cargo publish --manifest-path rust/Cargo.toml -p behave-fire --locked` command after direct authorization. A first upload establishes the crate before its trusted publisher can be registered. Run the clean registry installation checks below, then obtain separate authorization to create and push the annotated `behave-fire-v0.1.0` tag on the uploaded commit. [Rust trusted publishing announcement](https://blog.rust-lang.org/2025/07/11/crates-io-development-update-2025-07/)

After the first upload, configure the crates.io trusted publisher for `gagreene/behave_fire`, workflow `release-crate.yml`, and GitHub environment `crates-io`. Protect that environment with the repository's release approval policy. Subsequent workflow runs use a short-lived OIDC credential. [Official authentication action](https://github.com/rust-lang/crates-io-auth-action)

## Subsequent releases

A crate release does not need C++ comparison evidence. That evidence is produced only when the
pinned upstream C++ reference changes (see
[local comparison receipts](CPP_VALIDATION.md#local-comparison-receipts)), and `release-crate.yml`
does not wait on it.

The manual workflow defaults to `publish=false`, which runs checks only. An
authorized publication uses `publish=true` on the exact
annotated `behave-fire-vX.Y.Z` tag matching the core manifest. The workflow requires that
tag's commit to be in released `master` history, then waits for the protected
`crates-io` environment. It reuses package validation before authentication and
upload. Creating the tag, configuring the environment, and publishing remain
separate owner actions.

After an authorized upload, verify registry installation in a new consumer
outside the checkout. Use a version-only dependency such as
`behave-fire = "=0.1.0"`, with no path dependency or `[patch]` override. Run
the same downstream smoke program and inspect `cargo tree` to confirm crates.io
resolution. Record the actual published version and results before describing
crates.io installation as verified.
