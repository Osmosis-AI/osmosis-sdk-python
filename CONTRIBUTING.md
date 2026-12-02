# Contributing

## Quick Start

**Using uv (recommended):**

```bash
git clone https://github.com/Osmosis-AI/osmosis-sdk-python
cd osmosis-sdk-python
uv sync --all-extras --group dev
pre-commit install
uv run pytest
```

**Using pip:**

```bash
git clone https://github.com/Osmosis-AI/osmosis-sdk-python
cd osmosis-sdk-python
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[full]" --group dev
pre-commit install
pytest
```

## Commands Reference

The table below lists all development commands. If you installed with **pip**, drop the `uv run` prefix.

| Task | Command |
|------|---------|
| Run all tests | `uv run pytest` |
| Run a single file | `uv run pytest tests/unit/rollout/test_result_registry.py` |
| Run tests by name | `uv run pytest -k "test_name"` |
| Run with coverage | `uv run pytest --cov=osmosis_ai --cov-report=term-missing` |
| Run tests with CI parallelism | `uv run pytest -n 4 --dist worksteal` |
| Lint | `uv run ruff check .` |
| Lint + autofix | `uv run ruff check --fix .` |
| Format | `uv run ruff format .` |
| Check formatting | `uv run ruff format --check .` |
| Type check (ty) | `uv run ty check --error-on-warning osmosis_ai/` |
| Compare with Pyright | `uv run pyright osmosis_ai/` |
| Verify public API types | `uv run --no-editable pyright --verifytypes osmosis_ai --ignoreexternal` |

## Verification

Use the [task map](docs/README.md#task-map) to select focused tests before the full suite. For dependency changes, start with [Dependency changes](#dependency-changes). The commands above and [type-checking guidance](#type-checking) are the shared verification reference for agent instructions, PR preparation, and releases; copy checklist items from the current [PR template](.github/PULL_REQUEST_TEMPLATE.md).

Before handing off a code or dependency change, run Ruff lint and format checks, ty, Pyright public API verification, and pytest from the command table, plus `git diff --check`. For documentation-only changes, run `python -I -S tests/unit/docs/test_doc_links.py` and `git diff --check`; inspect changed inline paths and heading anchors because the link test checks file targets only. Report commands actually run and any unverified gates. [CI](.github/workflows/tests.yml) additionally checks the supported Python matrix, coverage, built artifacts, and isolated wheel installations; local focused tests do not establish those results or deployment acceptance.

## Dependency changes

Direct optional dependencies connect three surfaces: [pyproject.toml](pyproject.toml) declares distributions, [EXTRA_MODULES](osmosis_ai/_imports.py) maps their import names to installation hints, and [wheel validation](.github/scripts/verify-wheel-install.py) checks published metadata and isolated installs. Update the affected surfaces together and refresh [uv.lock](uv.lock). Pure version changes need not alter the import mapping.

The [Harbor compatibility job](.github/workflows/tests.yml) installs the SDK with its `harbor` and `server` extras, then installs `harbor[daytona,opensandbox]` from a pinned commit on the fork's [`osmosis-sdk` branch](https://github.com/Osmosis-AI/harbor/tree/osmosis-sdk). The job uses an isolated environment because the fork and the SDK's `strands` extra require different MCP versions. To use the fork for a rollout, add that same Git requirement to the rollout's dependency manifest alongside a compatible `osmosis-ai[server,harbor]` release or commit. Public wheels keep a versioned Harbor dependency in their metadata.

1. Identify which extra or development group owns the dependency and preserve unrelated version constraints. For a compatibility upgrade, verify the candidate actually resolves to the intended version and source; an upstream release, a fork, and a downstream container can contain different code under the same version string. See [runtime boundaries](docs/architecture.md#runtime-boundaries).
2. Sync the candidate environment with `uv sync --locked --all-extras --group dev`, then run `uv run --no-sync pytest tests/unit/test_public_api_imports.py::test_extra_modules_table_matches_pyproject_extras` before the full suite. This existing check catches missing import-hint updates; all extras must be installed for it to work.
3. Run the affected adapter/backend tests from the [task map](docs/README.md#task-map), then the [verification gates](#verification). For published dependency or packaging changes, use the existing build and wheel-smoke jobs in [CI](.github/workflows/tests.yml); record the resolved candidate versions. Installation/import smoke alone does not verify a new transport or sandbox lifecycle.

## Testing

Coverage configuration is in `pyproject.toml` under `[tool.coverage.*]`. CI enforces a minimum coverage threshold of 70%.

Coverage is a regression signal, not a reason to add repetitive tests to reach 90% or higher. Test distinct behavior and failure modes; when expensive integration tests use identical inputs and setup, consolidate their assertions into one real execution. Preserve independent installation checks, subprocess lifecycle, recovery and security contracts.

When changing remote run commands, preserve the naming convention: bare verbs act on a group's primary noun. `train` and `eval` manage runs with top-level `submit`, `list`, `info`, `logs`, and `stop` because the run is their noun; `benchmark list|info` act on benchmarks themselves (workspace list and benchmark page), with run lifecycle nested under `osmosis benchmark runs list|info|logs|stop|download`. Eval and benchmark downloads share the manifest transfer engine in `osmosis_ai/platform/cli/run_download.py`; add domain-specific routes and fixed path classifiers instead of copying the transfer loop.

## Linting & Formatting

This project uses [Ruff](https://docs.astral.sh/ruff/) for both linting and code formatting. Configuration lives in `pyproject.toml` under `[tool.ruff]`.

Ruff is pinned to one version across `pyproject.toml`, `.pre-commit-config.yaml`, and CI so local checks, pre-commit hooks, and GitHub Actions produce the same results.

## Type Checking

[ty](https://docs.astral.sh/ty/) is the primary type checker. [Pyright](https://microsoft.github.io/pyright/) remains responsible for public API type completeness; both are pinned in the `dev` dependency group.

- **ty** — must pass without errors or warnings across `osmosis_ai/`.
- **Pyright `--verifytypes`** — must pass. Ensures all public API symbols have complete type annotations.

Configuration lives in `pyproject.toml` under `[tool.ty]` and `[tool.pyright]`. CI retains the required check name `typecheck-pyright`; that job runs ty followed by Pyright's public API verification. The existing exception for Harbor's untyped `BaseInstalledAgent` remains limited to `harbor.harness_agent` symbols in the workflow.

> **Note:** `--verifytypes` requires a non-editable install. The `--no-editable` flag in `uv run` handles this automatically — it temporarily installs the package from a built wheel for the duration of the command.

## Pre-commit Hooks

[Pre-commit](https://pre-commit.com/) runs `ruff check --fix` and `ruff format` automatically on every commit. Make sure hooks are installed before submitting a pull request:

```bash
pre-commit install
```

> **Tip:** Run `uv run ty check --error-on-warning osmosis_ai/` before pushing to catch type errors early. Also run `uv run --no-editable pyright --verifytypes osmosis_ai --ignoreexternal` and inspect any errors against the narrow Harbor exception above.

CI runs all tests on Python 3.12, 3.13, 3.14, and 3.15 with four pytest-xdist workers using `worksteal` scheduling. Branch coverage runs on Python 3.14, where coverage.py uses the lower-overhead `sys.monitoring` core; the 70% threshold is unchanged. Wheel installation checks cover every extra on Python 3.12 and bare/full installations on Python 3.15. Local `uv run pytest` remains serial for debugging.

The Python 3.12 job also reruns the [OpenAI SDK wire tests](tests/unit/eval/test_openai_sdk_wire.py) on the newest openai 3.x. The lock keeps openai 2.x for `openai-agents`, but the `harbor`, `rubric`, and `eval` extras resolve openai 3.x through LiteLLM, so this step is deliberately unpinned.

PRs that change only Markdown under `docs/`, `AGENTS.md`, or `CONTRIBUTING.md` run Ruff and documentation link checks. The link checks run with `python -I -S tests/unit/docs/test_doc_links.py` using only the standard library, without installing the SDK or its dependencies. The [scope classifier](.github/scripts/ci-scope.py) checks the actual merge diff, including both paths of a rename, and defaults to the full suite for empty or unverifiable diffs. README, dependency, source, test, and CI changes still run all checks, as do main pushes and releases. Required Python matrix checks remain present on documentation-only PRs; `typecheck-pyright` checks their documentation links. The required `build` check aggregates all applicable jobs, including Python 3.14 coverage and wheel installations, while `package` produces the release artifacts. uv caches are separated by job purpose and install scenario so a small build cannot populate the test cache first.

## Pull Requests

### PR Title Format

All PR titles **must** follow this format (enforced by CI):

```
[module] type: description
[mod1][mod2] type: description          # multi-module (up to 3)
```

- **Modules**: `rollout`, `server`, `cli`, `auth`, `eval`, `misc`, `ci`, `doc`
- **Types**: `feat`, `fix`, `refactor`, `chore`, `test`, `doc`

For breaking changes, add `[BREAKING]` before the modules:

```
[BREAKING][module] type: description
```

For a stacked PR, prefix the whole title with its position in the stack:

```
[N/M][module] type: description
```

Use positive integers without leading zeroes, with `1 <= N <= M` and `M >= 2`.

A title prefix alone does not create a stack. Each PR must be based on the branch directly below it, with only `[1/M]` targeting `main`, and the PRs must be linked in GitHub from bottom to top. Use `gh stack submit` from the `github/gh-stack` extension when managing the stack locally, or link existing PRs without local tracking state:

```bash
gh stack link 291 292
```

**Examples:**

```
[rollout] feat: add streaming support for chat completions
[rollout][auth] refactor: extract LifecycleManager
[server] fix: handle timeout in rollout init
[cli] chore: update dependency versions
[BREAKING][rollout] refactor: change Grader.grade signature
[2/5][rollout] fix: surface harbor agent failures
```

PR titles appear directly in auto-generated GitHub Release Notes, so keep them clear and descriptive.

### Labels

**You do not need to add labels.** They are derived from the PR title and draft state and re-derived whenever the title changes, which is what keeps Release Notes categorized correctly:

| Label | Derived from |
|-------|--------------|
| `enhancement` | `feat:` |
| `bug` | `fix:` |
| `documentation` | `doc:` or `[doc]` |
| `refactor` | `refactor:` |
| `chore` | `chore:` or `test:` |
| `breaking` | a leading `[BREAKING]` |
| `stacked-pr` | a leading `[N/M]` |
| `wip` | the PR being a draft |
| `rollout` / `server` / `cli` / `auth` / `eval` / `ci` | the matching `[module]` bracket |

`[misc]` has no label of its own. `stacked-pr` and `wip` are filtering metadata and do not change the Release Notes category. Rollout work typically touches `osmosis_ai.rollout` and related CLI commands.

Labels you add yourself are never removed — priority and triage labels, `dependencies`, `reward`, and also any label the table above can produce. Adding `documentation` to a `[ci] fix:` PR that happens to touch the docs works and sticks; the workflow only reaps labels it applied itself. The flip side is that a label you add by hand is yours to remove by hand.

If the title does not match the convention, the labeling job fails rather than reconciling, so a malformed title cannot strip a PR's labels.

### Workflow

1. Fork the repository and create a feature branch
2. Make your changes
3. Complete the applicable [verification](#verification)
4. Submit a pull request with a properly formatted title; title-derived labels are added automatically

CI runs linting, type checking (ty and Pyright public API verification), tests on supported Python versions (see `requires-python` in `pyproject.toml`), PR title validation, and build validation on code PRs. Documentation-only PRs use the fast path described above, with the same required check names.
