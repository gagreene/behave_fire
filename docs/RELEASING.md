# Python package release procedure

Python package versions come from `rust/crates/behave-py/Cargo.toml` and use `MAJOR.MINOR.PATCH`. A release such as Cargo `0.1.0` builds Python `0.1.0` with tag `v0.1.0`. TestPyPI rehearsals use release candidates: Cargo `0.1.0-rc.1` builds Python `0.1.0rc1`, and each rehearsal upload needs the next `rcN`. The standalone core version (`rust/crates/behave-fire/Cargo.toml`, currently `0.1.0`) is independent. Never bump the core solely to match Python. Version-only edits to these first-party version fields are ordinary version bumps. No manifest or lock change needs new C++ comparison evidence unless it changes the pinned C++ reference.

Build-only validation is safe on an unmerged branch. CI for a promotion or hotfix pull request into `master` calls `.github/workflows/wheel-validation.yml` through a local reusable-workflow reference, so the branch's own scripts and workflow run before merge. Pull requests into `pre_release` run only the quick tier, so validate wheel or packaging changes on such a branch with a manual `scope=full` or targeted dispatch. The registered CI workflow also accepts manual dispatch on a selected ref; it builds and tests artifacts without publishing. Manual `release.yml` dispatch defaults to `build-only`. No package upload is authorized by implementing or testing these files.

## Build wheels on GitHub

Push the implementation branch and open its PR to run CI, or dispatch the registered CI workflow on a ref that contains `workflow_dispatch`:

```sh
gh workflow run CI --ref pre_release -f scope=full
gh run list --workflow CI --branch pre_release --event workflow_dispatch --limit 5
gh run watch RUN_ID --exit-status
gh run download RUN_ID --name distributions --dir dist
python tools/check_wheel_metadata.py dist
```

Replace `RUN_ID` with the run reported by GitHub. Use a feature branch instead of `pre_release` when validating changes before merge. Pushes to `pre_release` run only the quick tier; the full platform and packaging checks run on promotion and hotfix pull requests into `master`, and the following `master` push reuses that result when its tree is identical (see the CI tiers in `docs/CONTRIBUTION_PROCEDURES.md`). The manual command with `scope=full` runs the full CI pipeline, including all seven native wheel targets, pure wheel, sdist, isolated installation tests and Rust/package checks. A targeted scope (`musl`, `sdist`, or `musl-and-sdist`) builds and tests only those artifacts and does not produce the complete `distributions` artifact. Every manual run has read-only repository permissions and no publication job.

Use the `distributions` artifact from a successful run; individual `distributions-*` artifacts are intermediate build outputs. The combined artifact contains seven `cp311-abi3` native wheels, one universal `py3-none-any` wheel and one source archive. Test evidence is uploaded separately per platform/interpreter. All installation tests run outside the source checkout on CPython 3.11–3.14, with both the exact NumPy floor and a current allowed version. On every platform the complete artifact set selects Rust; a separate pure-only install selects Python and captures exactly one fallback warning. Discovery stays silent and does not consume the warning.

The GitHub UI's Run workflow button depends on the workflow being available on the default branch. These build commands use the existing registered CI workflow; they do not require changing the default branch, promoting unreleased code into `master`, creating a release tag or enabling either publisher. The first validation of a newly added workflow remains its PR CI run.

## Local dependency-only source tests

Install uv, then run from the checkout:

```sh
uv sync --locked --no-install-project --extra test --extra dev
uv run --no-sync python -c 'import importlib.util,sys; import pytest,build,twine; sys.path.insert(0,"src"); assert importlib.util.find_spec("behave_fire._rust") is None'
uv run --no-sync python -m pytest
```

The test extra includes pytest and PyYAML for the collected regression and workflow tests, without raster libraries. The examples extra is optional and its dependency-wheel availability is outside the base-package compiler-free claim. `uv run --no-sync` prevents an implicit editable project install. Native development uses `uv sync --locked --extra test --extra dev` with Rust installed, followed by `uv run --no-sync python -m pytest --require-rust`.

## Build and inspect artifacts

Use a clean authorized release commit. A release does not need new C++ comparison evidence; that is produced only when the pinned upstream C++ reference changes (see [local C++ receipts](CPP_VALIDATION.md#local-comparison-receipts)). All Rust manifests, sources, embedded tables, and notices must be tracked by Git before a git-mode sdist build. `git ls-files` includes staged new files. The tracking gate checks archive inputs.

```sh
uv run --no-sync python tools/check_sdist.py --check-tracked .
uv build --sdist --out-dir dist
uv build --wheel --out-dir dist
uv run --no-sync python tools/build_pure_wheel.py --out-dir dist
uv run --no-sync python tools/check_sdist.py dist/behave_fire-0.1.0rc1.tar.gz
uv run --no-sync python -m twine check dist/*
```

These local commands build the current host's native wheel, the universal pure wheel and the source distribution. They do not build or certify the complete platform set. Run `tools/check_wheel_metadata.py` on the assembled CI artifact: it requires exactly one native wheel per tested platform family, one universal pure wheel and one matching source distribution. It rejects missing/duplicate families, incorrect interpreter/ABI/platform tags, mismatched project versions, metadata or license payloads. Equivalent manylinux alias tags count as one wheel.

Maturin builds the native wheels using `rust/crates/behave-py/Cargo.toml`, PyO3 `abi3-py311`, and `src/behave_fire`. Source/git/editable/`--no-binary` project builds require Rust and a native linker. The pure builder uses a temporary setuptools project and never changes root metadata or invokes Rust. The pure wheel contains the same Python sources, project metadata, license expression, and notices, without a native extension or Rust sources.

The universal project wheel itself requires no Rust compiler. A complete compiler-free install also requires binary NumPy availability for the particular interpreter/platform. Use `pip install --only-binary=:all: <wheel>` to enforce that condition. Project-wheel selection and dependency resolution are separate checks: the validation runner preinstalls binary NumPy, selects the exact project version using `--no-deps --no-index --find-links`, and then repeats a complete binary-only install in another fresh venv. Both native and pure artifacts run with `python -I` outside the checkout. Never infer support from a wheel filename alone.

Extract the sdist into an external directory without `.git`, the original repository, or sibling checkouts, then build and install its wheel there. CI performs this step and checks both crates' source inventory. A release also runs from a clean authorized commit, so ignored or untracked files cannot fill archive gaps.

## Certification matrix

Every row runs CPython 3.11, 3.12, 3.13, and 3.14. All rows remain **unverified until their real CI jobs pass**. No PyPy, free-threaded CPython (`3.13t`/`3.14t`), or optional-extra support is implied. ABI3 wheels do not cover free-threaded interpreters.

| Target | Project selected | Exact NumPy floor | Required evidence |
| --- | --- | --- | --- |
| manylinux 2_17 x86-64 | native abi3 | 2.1.3 (3.11-3.13); 2.3.3 (3.14) | native plus pure checks |
| manylinux 2_17 aarch64 | native abi3 | same | native plus pure checks |
| macOS x86-64 | native abi3 | same | native plus pure checks |
| macOS arm64 | native abi3 | same | native plus pure checks |
| Windows x86-64 | native abi3 | same | native plus pure checks |
| Alpine/musl x86-64 | native musllinux 1_2 abi3 | same | native plus pure checks, measured musl identity, container Python |
| Windows ARM64 | native win_arm64 abi3 | 2.3.3 (all four Pythons) | native plus pure checks, `platform_machine == 'ARM64'`, `win_arm64` pip tags |

Each row tests the exact applicable floor and a current resolver-selected binary release separately, logs interpreter/platform/package provenance and dependency versions, and uploads pip installation reports. Floor metadata uses mutually exclusive markers, including Python 3.14 on Windows ARM64. Alpine jobs pin Docker Hub manifest digests resolved during implementation and force `linux/amd64`; JavaScript actions run on the Ubuntu host. An unavailable runner or missing binary dependency leaves its row unverified. Failing rows block artifact aggregation and publishing. Never remove a row, tolerate its failure, or substitute a source dependency build. Omitting a requested target requires an explicit release-scope revision.

Alpine/musl and Windows ARM64 additionally run the full default `pytest --require-rust -W error` suite, without the `cpp_comparison` tests (deselected by default), on Python 3.12, matching the Python version used by the existing native source-suite jobs. `tools/test_native_wheel_suite.py` selects the compatible built wheel, installs it with binary-only test dependencies and the applicable NumPy floor in a temporary environment, and temporarily stages that wheel's exact native binary and bundled companion libraries into the matching source checkout. This preserves relative loader paths for any bundled companion libraries. The suite receives its complete fixtures and tools without rebuilding a different extension. All staged files are removed afterward; an existing local build or library directory is never overwritten. The separate isolated install tests remain required on all four Python versions.

The musl wheel links the GCC runtime statically: the build redirects the explicit `gcc_s` request of Rust's musl unwinder to the static `libgcc_eh` and passes `-static-libgcc`, and the build job then rejects any `libgcc_s` member or `NEEDED` entry in the repaired wheel. The wheel ships no separate libgcc_s shared library. Any incorporated GCC runtime code is covered by the GCC Runtime Library Exception, provided its eligibility conditions are met.

The corresponding evidence artifact includes a `full-suite` directory with the
full pytest log, JUnit XML, wheel/binary hashes, interpreter/NumPy identity, cast
fingerprints, and direction data. `environment.json` records the actual binding
API version and float64 physical contract. Installed-wheel smoke tests also
verify NaN normalization, int32 missing classifications, false missing flags,
independently shaped outputs, staged field injection/reset, and owned buffers.
No float32 calibration, SVML dispatch, or assembly availability applies to this
float64 core. Retained historical notices describe removed code. Full platform
correctness establishes functional compatibility; speed requires a separate
measured host, as in the Windows acceptance report.
Runner labels and setup-python ARM64 support were checked against [GitHub's runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) and [actions/setup-python](https://github.com/actions/setup-python). Recheck platform availability when certifying a release.

## Owner-only publisher setup

1. Confirm ownership of `behave-fire` on PyPI and TestPyPI, or register the pending project with its correct owner. Project ownership and namespace registration require owner approval.
2. Create protected GitHub environments `testpypi` and `pypi` and require owner
   reviewers. Disable self-review as appropriate. Restrict `testpypi` deployments
   to `testpypi-v*` tags and `pypi` deployments to `v*` tags.
3. Register trusted publishers on each index: GitHub owner `gagreene`, repository `behave_fire`, workflow `release.yml`, and the matching environment (`testpypi` or `pypi`). See [PyPI trusted publisher documentation](https://docs.pypi.org/trusted-publishers/).
4. After explicit owner authorization, enable only the intended repository variable: `TESTPYPI_PUBLISHING_ENABLED=true` or `PYPI_PUBLISHING_ENABLED=true`. These switches default to disabled when absent and prevent an unconfigured tag from publishing. The protected environment remains the final approval gate.

## TestPyPI rehearsal from pre_release

1. Land the RC version on `pre_release` through a version-bump PR. Confirm the
   intended commit, the version in the bindings manifest, and that the RC version
   is available on TestPyPI. Review the trusted publisher and `testpypi` environment
   settings before enabling the TestPyPI switch.
2. Set `RC_SHA` to the reviewed `pre_release` commit. Obtain separate authorization
   for creating and pushing the matching annotated tag. For Python `0.1.0rc1` the
   commands are:

   ```sh
   git tag -a testpypi-v0.1.0rc1 "$RC_SHA" -m "TestPyPI rehearsal for 0.1.0rc1"
   git push origin refs/tags/testpypi-v0.1.0rc1
   ```

   The tag push runs `release.yml` from that commit. The policy checks the
   annotation, `pre_release` ancestry, and the exact RC version. TestPyPI
   publication requires full CI, the enabled TestPyPI switch, and approval for
   the protected `testpypi` deployment. Verify the run's ref and SHA before approval.
   If the release workflow is registered for manual dispatch, an authorized
   `target=testpypi` dispatch also requires the matching RC tag.
3. Download the publishing run's `distributions` artifact. Match the TestPyPI
   filenames and SHA-256 digests against it. Verify installs from the native
   wheel, pure wheel, and sdist in separate clean environments, with dependencies
   obtained from PyPI. Record the tag, SHA, run URL, artifacts, and install results.
4. Keep work on `pre_release` through the rehearsal. After a failure, land the fix
   and use the next `rcN` for any new upload. After a successful rehearsal, land
   the final version bump before promoting the release.

## Publish the final Python release

Follow the [promotion procedure](CONTRIBUTION_PROCEDURES.md#releasing). Verify the
landed `master` tree and full Linux, macOS, and Windows checks before creating and
pushing the authorized annotated production tag, for example `v0.1.0`.
The workflow checks annotation, `master` ancestry, and exact Python-version
spelling. Production publication requires the approved tag, every CI, package,
wheel, and MSRV gate, the enabled production switch, and protected deployment
approval. C++ comparison evidence applies when the pinned C++ reference changes.
Any change to the requested certification matrix needs explicit scope approval.

Crates.io publication is separate (`release-crate.yml`, independent `behave-fire-vX.Y.Z` tags and core version). Standalone archive validation is a required CI gate and therefore also gates Python release validation. Publishing the crate is not a prerequisite for Python publication: Python source archives bundle both crates and build through their relative path dependency. See [standalone crate verification](CRATES_IO.md) for package, Rust-only consumer, and separately authorized registry steps.
## Build backend minimum

The supported backend range is `maturin>=1.10,<2`. Maturin's [primary changelog](https://www.maturin.rs/changelog) records full PEP 639 support in 1.9.0, the `License-Expression` correction in 1.9.2, and sdist license inclusion fixes in 1.9.3. A direct Windows CPython 3.12 metadata build with 1.9.3 still failed while creating `licenses/LICENSES/NumPy-BSD-3-Clause.txt`; the identical operation with 1.10.0 succeeded and preserved all notice bytes. Native CI pins 1.10.0 to exercise this tested minimum, while isolated source builds resolve the supported 1.x range.
