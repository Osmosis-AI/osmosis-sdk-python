# Changelog

This file records changes to `osmosis-ai`. For earlier versions, see [GitHub Releases](https://github.com/Osmosis-AI/osmosis-sdk-python/releases).

## 0.3.14 - 2026-12-02

### Changed

- The `harbor` extra now supports Harbor `>=0.20.0,<0.28` and requires `daytona<1` to avoid startup failures in Daytona-backed rollouts ([#498](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/498), [#494](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/494)).

### Fixed

- Harbor task phases set to `no-network` stay offline even when the rollout configures inference hosts ([#498](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/498)).
- Native and fallback Pi trajectories include subagent tokens and costs in their totals, and fallback conversion reads large session logs incrementally ([#498](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/498)).
- Redacting large Harbor logs and removing credentials from retained trial files before archiving now use less peak memory ([#496](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/496), [#497](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/497)).
- The `server`, `strands`, and `harbor` extras require `opentelemetry-api>=1.45.2` to prevent excessive CPU use when parsing untrusted `traceparent` headers ([#493](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/493)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.13...v0.3.14)

## 0.3.14rc1 - 2026-12-01

See the [0.3.14rc1 release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.14rc1).

## 0.3.13 - 2026-11-17

### Added

- Support Python 3.15 while retaining Python 3.12 as the minimum version ([#490](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/490)).
- Rollout servers add `err_category` and stage durations to the terminal ownership event: the server computes `total_sec`, `startup_sec`, `agent_sec`, and `grading_sec` from UTC timestamps and omits any whose stage never started, while backends report their own `phase_<name>_sec` durations through the new `RolloutContext.record_phase_timings`. All durations are clamped at zero and rounded to milliseconds ([#488](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/488)).
- Rollout servers write an empty `.osmosis-released` file in a rollout's directory (`~/.osmosis/<rollout_id>/`, not its `artifacts/` subdirectory) once its result retention ends and cleanup has finished, signalling that the server no longer needs it ([#489](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/489)).

### Changed

- Extras that use LiteLLM now require `>=1.109.0,<2.0.0` to avoid fastuuid's unsupported Python 3.15 native build. On Python 3.15, some optional dependencies build from source and can require a C compiler; on Linux with glibc older than 2.39, extras that install orjson also require a Rust toolchain ([#490](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/490)).
- With the new LiteLLM floor, fresh installs of the `harbor`, `rubric`, and `eval` extras can resolve OpenAI Python 3.x ([#490](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/490), [#491](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/491)).

### Fixed

- `osmosis eval run` no longer fails with HTTP 400 on Gemini 3 and newer models when an agent replays tool calls without their thought signatures ([#486](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/486)).
- Rollout result polling retries dropped connections, connect and read timeouts, and HTTP 502/503/504 until the polling lease deadline instead of giving up within about 16 seconds ([#487](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/487)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.12...v0.3.13)

## 0.3.12 - 2026-11-11

### Breaking Changes

- Direct local-eval integrations must replace `EvalRunSpec(batch_size=...)` with `max_concurrent_attempts=...` and update custom `DatasetFetcher.download_to()` implementations to accept the described dataset ID instead of its name ([#482](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/482), [#480](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/480)).
- New dataset names cannot contain `@`; rename source files before uploading and use `name@version` to pin a version, while existing names containing `@` remain usable and exact-name lookup takes precedence over version parsing ([#480](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/480)).

### Added

- On platforms with dataset versioning, uploading an existing name creates a new version without `--overwrite`; pin `dataset = "name@version"` in run configs to keep a fixed version, since bare names follow the newest version that finished processing ([#480](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/480)).
- `osmosis dataset versions <name>` lists version history, and dataset upload, info, list, and JSON output expose version details when supported by the platform ([#480](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/480)).
- Benchmark configs accept `[execution].verifier_timeout_multiplier` to adjust verifier timeouts independently of agent timeouts on supported platforms; older platforms ignore this field ([#485](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/485)).

### Changed

- Use `[evaluation].max_concurrent_attempts` instead of `batch_size`; the old config key remains accepted, setting both is rejected, and older platforms may accept cloud submissions while silently ignoring the new field ([#482](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/482)).
- Local eval defaults to 8 concurrent attempts, capped at the backend's capacity; `--max-in-flight` overrides the configured `max_concurrent_attempts` ([#482](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/482)).
- Managed OpenSandbox settings and rollout telemetry prefer the platform's `_OSMOSIS_` environment variables while retaining the previous names as fallbacks ([#479](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/479)).

### Fixed

- Dataset downloads and local eval fetch the exact dataset version they inspected, keeping size checks and cached data consistent when a newer version becomes ready during the download ([#480](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/480)).
- `osmosis quickstart` benchmark prompts reference the Osmosis plugin's `run-benchmarks` skill instead of the removed `submit-benchmarks` skill ([#484](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/484)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.11...v0.3.12)

## 0.3.11 - 2026-11-06

### Added

- Use `HarborBackend(agent="pi")` to run Pi with subagents, live previews, and ATIF trajectories that include subagent usage ([#475](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/475)).
- Local eval records `max_context_tokens` in `index.jsonl` when usage is available: the largest prompt-plus-output token count for a single model call in each rollout ([#471](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/471)).
- `osmosis benchmark info` shows when a benchmark requires a model input limit; set `max_input_tokens` in `[agents.model]` for provider or endpoint models ([#473](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/473)).
- Use a rollout's polling lease to fetch its saved trajectory from `GET /rollout/{id}/trajectory` as soon as the rollout finishes ([#474](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/474)).

### Changed

- Harbor uses the platform's per-run trial limit unless you set a lower limit with `TrialQueue`; local runs default to 8 concurrent trials, and local eval caps submissions at the server's limit ([#474](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/474)).

### Fixed

- Platform commands that do not read rollout source now work in connected repositories without the Osmosis scaffold, and `osmosis --workspace <name> eval upload` sends the run to the named workspace ([#472](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/472)).
- In template mode, native Harbor agents receive plain system and user messages as task text in `instruction.md`; structured prompts keep their JSON representation ([#470](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/470)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.10...v0.3.11)

## 0.3.10 - 2026-11-02

### Breaking Changes

- `osmosis eval upload` and `eval run --upload` now use archive imports instead of individual file uploads, with no per-file upload fallback ([#466](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/466)).
- Direct eval-import integrations must replace `files=` with `archive=` in `OsmosisClient.start_eval_run_import()`, upload `files.jsonl` and `run.zip`, and wait for extraction to reach `ready` using `start_eval_run_import_extraction()` and `get_eval_run_import_extraction()` before finalizing ([#466](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/466)).
- Eval-import results require `upload_mode`, list upload slots in `files` for archive imports, and allow slot `sha256` values to be `None`; update model constructors and result handling accordingly ([#466](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/466)).

### Changed

- Local eval uploads stream a ZIP64 archive one part at a time without writing a temporary archive to disk, replacing per-file requests and skipping completed upload slots on retry ([#466](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/466)).

### Fixed

- Strands rollouts preserve earlier assistant reasoning in follow-up requests, live previews, and ATIF trajectories instead of dropping `reasoning_content` ([#465](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/465)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.9...v0.3.10)

## 0.3.9 - 2026-10-27

### Breaking Changes

- Source digests now prevent ambiguous file-name/content matches, rebuilding bundle caches once and blocking resume and `--retry-failed` for named local eval runs created with the previous format, including SDK 0.3.8; finish those runs with their original SDK, choose a new run name, or use `--fresh` to archive results and restart ([upgrade guidance](docs/eval-run-local.md#source-digest-upgrades), [#458](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/458)).

### Added

- Rollout results expose `agent_started_at` to distinguish setup failures from attempts whose agent started, including cancelled, expired, and crashed results ([#459](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/459)).
- Built-in OpenSandbox environments accept a positive `OPENSANDBOX_REQUEST_TIMEOUT_SEC` default for client requests while preserving explicit timeout settings ([#459](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/459)).
- Local eval writes and uploads `dataset_rows.jsonl` for prompt and ground-truth search and ground-truth sorting in Evaluation Samples; uploads containing this file require matching platform support ([#460](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/460)).
- `osmosis eval download` supports paged manifests with progress reporting and `--type summary` for downloading only the per-sample index; the new type requires platform support, while existing downloads remain compatible with older platforms ([#461](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/461)).

### Changed

- The `strands`, `openai-agents`, `harbor`, `rubric`, and `eval` extras require LiteLLM `>=1.103.1,<2.0.0` excluding `1.104.0rc1`, and filelock `>=4.2.1`, to exclude vulnerable releases; update conflicting pins, refresh lockfiles, and rebuild affected runtime images ([#464](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/464)).
- The `strands` extra requires Strands Agents `>=1.48.0,<2.0.0`, and the `server`, `strands`, `harbor`, and `eval` extras require OpenTelemetry API `>=1.45.1,<2.0.0` for security fixes; `full` includes all updated requirements ([#464](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/464)).

### Fixed

- Known credentials, including escaped and multiline values, are more consistently redacted from CLI output, platform errors, local eval logs, and provider diagnostics, including debug traces and Rich hyperlinks ([#458](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/458)).
- Malformed provider responses use sanitized error handling, and HTTP 426 responses with a non-string `status` show the standard upgrade message instead of crashing ([#458](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/458)).
- Rubric dataset loading skips non-object messages and reports a line-numbered CLI error when no usable assistant response remains ([#458](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/458)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.8...v0.3.9)

## 0.3.8 - 2026-10-21

### Breaking Changes

- Removed `RolloutInfo.is_active` and the `is_active` field from `osmosis rollout list --json`; remove reads and constructor arguments for this always-true flag, and use `description` and `last_synced_at` for descriptive and sync metadata ([#450](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/450)).

### Added

- Harbor prewarm supports configurable modes, progress logs, automatic dataset task discovery, and OpenSandbox concurrency limits, while allowing startup after isolated task failures and rejecting systemic failures ([#449](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/449)).
- Train, eval, and benchmark submit confirmations identify the selected workspace or its source repository, including in JSON confirmation details ([#451](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/451)).
- Base model info shows cached-input pricing, preserves small prices, and includes all three price fields in JSON with `null` for unavailable rates ([#454](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/454)).

### Changed

- The `harbor` extra accepts Harbor `>=0.20.0,<0.25`, and native OpenCode reuses compatible runtimes prebaked under `/opt/osmosis-agent/bin` instead of reinstalling them ([#453](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/453)).
- The `strands`, `openai-agents`, `harbor`, `rubric`, and `eval` extras require `aiohttp>=3.14.4` and `multidict>=6.9.1`, and the agent adapters require MCP `>=1.30.0` excluding `2.0.*` and `2.1.*`; update conflicting pins, regenerate lockfiles, and rebuild affected runtime images ([#455](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/455)).
- The base installation requires `certifi>=2026.10.19`, and the `harbor` and `eval` extras require `uv>=0.13.4,<0.14`, so neither CA bundle trusts the emSign root whose intermediate CA keys were compromised; update conflicting pins, regenerate lockfiles, and rebuild affected runtime images ([#457](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/457)).

### Fixed

- `osmosis train info --output <path>` preserves existing files unless `--overwrite` is passed, and metrics exports are written atomically ([#452](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/452)).
- Local eval releases worker slots without waiting for nonexistent trajectories after rollouts return no sample, and its live pass rate excludes skipped samples to match final metrics ([#443](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/443), [#445](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/445)).
- A second Ctrl-C during local eval skips the long shutdown waits and gives the rollout server five seconds before force-stopping it, while still stopping the tunnel and listener; sandbox cleanup may remain incomplete ([#444](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/444)).
- New training scaffolds omit unsupported `eval_interval` examples and direct users to `osmosis model list --type base` for supported models ([#447](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/447), [#448](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/448)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.7...v0.3.8)

## 0.3.7 - 2026-10-08

### Added

- The `harbor` extra includes OpenSandbox support, and `HarborBackend` applies protocol and managed proxy defaults for built-in OpenSandbox environments while preserving explicit kwargs ([#437](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/437), [#438](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/438)).

### Changed

- The `strands`, `openai-agents`, `harbor`, `rubric`, and `eval` extras (including `full`) require `fsspec>=2026.6.0` for a ReferenceFileSystem code-execution fix; update conflicting application pins, regenerate lockfiles, and rebuild affected runtime images ([#440](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/440)).

### Fixed

- Harbor tasks without a Dockerfile skip SDK pre-install patching instead of failing, allowing prebuilt-image tasks to run with the default bundle setup ([#438](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/438)).
- `RolloutClient` retries result reads that return HTTP 502, 503, or 504 within the polling lease, and new rollout scaffolds and the Harbor source gateway keep connections alive beyond the platform load balancer's idle timeout ([#439](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/439)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.6...v0.3.7)

## 0.3.6 - 2026-10-08

### Breaking Changes

- Removed `POST /drain`, `RolloutClient.drain()`, and the drain request/response models; use `health()` and `wait_idle(process_id=...)` to observe completion, SIGTERM for shutdown, and retain your submitted rollout IDs for evidence verification (`wait_idle()` does not fence admissions or confirm external uploads) ([#433](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/433)).

### Added

- Rollout servers call `ExecutionBackend.shutdown()` to clean up backend resources, including Harbor trials and artifacts; configure the host termination grace period for the server's bounded shutdown stages and Harbor's additional cleanup wait ([#432](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/432)).
- Hosts can enable bounded live trajectory previews for supported local sources, native Harbor agents, and bundled workflows without changing final results or grading; bundled workflows need a preview-capable SDK inside the sandbox ([#428](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/428)).

### Changed

- Support Harbor `>=0.20.0,<0.24` while preserving published `harbor-v1` image identities and Mini-SWE endpoints; when upgrading to Harbor 0.23, review stricter input validation, finite JSON rewards, Mini-SWE's managed Python 3.12 setup, and Terminus ATIF 1.8 consumers ([#405](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/405)).
- Applicable extras require LiteLLM `>=1.94.3,<2.0.0` excluding `1.95.0.*`, `1.96.0.*`, and `1.96.1.*`, urllib3 `>=2.8.0`, and PyJWT `>=2.15.1` for security fixes; update conflicting application pins and regenerate lockfiles ([#416](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/416)).

### Fixed

- Existing Harbor subclasses retain their original `build_trial_config`, `build_agent_config`, and `harness_agent_config` signatures, avoiding startup failures from an unexpected `preview_path` keyword while keeping preview routing internal ([#435](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/435)).
- Unexpected execution-task crashes produce a terminal `internal_error` failure instead of leaving clients polling until lease expiry ([#410](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/410)).
- Native-evidence redaction stays linear on long identifiers, avoiding stalls that delay health checks and result polling ([#411](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/411)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.5...v0.3.6)

## 0.3.5 - 2026-09-28

### Breaking Changes

- The internal `osmosis dev server up|down|list|logs` commands are removed from the public SDK; internal users run the same commands from the private `osmo` CLI as `osmo dev server ...` ([#389](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/389)).
- The dedicated dev-server Python API is removed: the `OsmosisClient` methods `provision_dev_rollout_server`, `teardown_dev_rollout_server`, `get_dev_rollout_server_logs`, `stream_dev_rollout_server_logs`, and `list_dev_rollout_servers`, the `DevRolloutServerInfo` and `PaginatedDevRolloutServers` models, the `DevServerSandboxEnvironment` and `DevServerBackend` enums, and `serialize_dev_rollout_server` ([#389](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/389)).
- `osmosis images` and the `OsmosisClient` methods `submit_image_build`, `get_image_build`, `get_image_build_artifacts`, and `get_image_pull_credentials` are removed; internal users migrate managed image builds to `osmo images` ([#394](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/394)).
- Harbor rollout IDs must no longer contain colons or control characters; use portable IDs for retained evidence paths ([#396](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/396)).

### Added

- Harbor source gateways run pinned GitHub tasks with immutable images and validated `HarborGatewayConfig` settings; `SourceImageManifest` and `SourceImageBuildResult` validate image bindings and task selections ([#387](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/387), [#390](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/390), [#397](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/397)).
- `osmosis_ai.cli.main.create_app()` and `run_cli()` let downstream CLIs reuse the public command tree, root options, and output handling while adding their own commands, version reporting, and upgrade command ([#389](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/389)).
- Rollout servers support optional bearer authentication, and `RolloutClient.health()`, `wait_idle()`, and `drain()` expose process identity and wait for admitted work to finish before shutdown ([#395](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/395)).
- Harbor retains sanitized native results and logs with checksum inventories and process-bound verification, excluding OpenCode databases and snapshots from native-log exports ([#396](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/396), [#399](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/399)).

### Changed

- JSON error envelopes resolve `command` from the invoked command tree: unknown subcommands are kept (for example `dataset lst`), `--workspace` values are no longer reported as the command, and `osmosis_ai.cli.output.command_path_for_error()` without `root_command` no longer reads `sys.argv` ([#389](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/389)).

### Fixed

- Local eval and the OpenAI Agents and Strands integrations preserve custom inference parameters, including OpenRouter `reasoning` and `provider` fields, while rejecting bridge-control overrides; upgrade each relevant SDK environment, and cloud eval also requires its controller integration ([#400](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/400)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.4...v0.3.5)

## 0.3.5rc1 - 2026-09-24

See the [0.3.5rc1 release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.5rc1).

## 0.3.4 - 2026-09-23

### Added

- `osmosis images build --repo URL` builds connected job repositories and downloads verified task bundles with resumable requests; `osmosis images info` and Python client methods expose progress and artifacts ([#378](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/378)).
- `osmosis eval retry <name|id>` retries failed and skipped hosted samples while preserving graded results; local retries can replace uploaded results with `eval upload --replace` or `eval run --retry-failed --upload` ([#368](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/368)).
- `osmosis model info` and `OsmosisClient.get_base_model()` accept base model names or Hugging Face paths and expose parameter counts, context windows, and available inference pricing ([#370](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/370)).
- `osmosis dev server up` accepts `--backend ecs|gke` and `--sandbox-environment daytona|opensandbox` to select deployment placement and sandbox providers independently ([#371](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/371)).
- `HarborBackend(agent="opencode")` runs native OpenCode through the rollout chat-completions endpoint with compaction and pruning disabled; native agent options, including version pins, also apply during prewarm ([#374](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/374)).
- Rollout servers can export ownership and lifecycle logs over OTLP/HTTP by setting `OSMOSIS_ROLLOUT_OTLP_ENDPOINT`, with server and optional training-run attribution ([#375](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/375)).

### Changed

- The SDK now requires `anyio>=4.14.2` for security fixes; update older AnyIO pins when upgrading ([#384](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/384)).

### Fixed

- Harbor artifact archiving no longer blocks the event loop or stalls result polling on slow storage; rollouts still wait for archiving to finish before returning results ([#386](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/386)).
- `RolloutClient` retries transient result-polling disconnects and read timeouts up to twice within the last confirmed polling lease deadline; remove custom result-GET retry wrappers to avoid nested retries ([#366](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/366), [#374](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/374)).
- Identifiable sandbox provider failures now report `HTTP_ERROR`; task-level API errors and generic Harbor API errors without structured status remain `AGENT_ERROR` ([#373](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/373)).
- CLI failures now show actionable platform and login explanations with consistent HTTP error categories, and skipped rollout preflight warnings include installation guidance for the CLI's environment ([#369](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/369), [#376](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/376)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.3...v0.3.4)

## 0.3.4rc3 - 2026-09-23

See the [0.3.4rc3 release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.4rc3).

## 0.3.4rc2 - 2026-09-21

See the [0.3.4rc2 release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.4rc2).

## 0.3.4rc1 - 2026-09-15

See the [0.3.4rc1 release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.4rc1).

## 0.3.3 - 2026-09-14

### Breaking Changes

- Rollout completion now uses leased long polling: upgrade callers and servers together, replace `HttpRolloutDriver` and callback models with `RolloutClient`, and supply a unique `rollout_id` plus `llm_api_key` when the chat endpoint requires authentication ([#347](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/347)).
- Custom backends must return `ExecutionOutcome` from `execute(request)` and publish progress with `await RolloutContext.set_status()`; move local LLM bridge imports from `osmosis_ai.rollout.controller` to `osmosis_ai.eval.local` ([#347](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/347), [#355](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/355)).
- Local eval's protocol fingerprint is now `0.4`, so runs recorded with the previous protocol require a new run name or the previous SDK to resume ([#347](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/347)).
- Managed SkyPilot placement is removed: migrate to `EnvironmentConfig(type=EnvironmentType.DAYTONA)` with Daytona credentials; `HARBOR_SKYPILOT_CONTEXT` is no longer read and the `harbor` extra no longer installs `dockerfile-parse` ([#362](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/362)).

### Added

- `RolloutClient` handles lease renewal, HTTP 429 retries, cancellation, and optional `grade=False`; `await run_rollout_async()` returns an awaitable `RolloutHandle` with live status and `wait_for_running()`, `wait_for_grading()`, and `wait_for_completion()` methods ([#346](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/346), [#354](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/354), [#355](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/355)).
- `osmosis eval upload` and `osmosis eval run --upload` include `logs.txt` in the platform Logs tab, with known ambient provider and platform credentials of at least eight characters redacted during logging and again before upload ([#353](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/353)).

### Changed

- Built-in Daytona environments with `delete=True` default to stopping after 60 minutes of Daytona-observed inactivity and immediate deletion; increase `environment_config.kwargs["auto_stop_interval_mins"]` for longer idle periods or set it to `0` to disable ([#361](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/361)).
- Expanded support to Harbor `>=0.20.0,<0.23` and OpenAI Agents `>=0.18.1,<0.21`; when upgrading Harbor, remove top-level `trajectory.json` inputs from SDK workflow tasks and ensure Docker hosts pass the nftables probe for restricted-network trials ([#344](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/344)).

### Fixed

- Polling preserves completed rewards and failure details, applies admission deadlines to HTTP requests and retries, bounds cancellation cleanup, and leaves local eval work without a recorded terminal result pending for resume ([#348](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/348), [#349](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/349), [#351](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/351)).
- Login falls back to an owner-only credentials file when the system keyring is unavailable; set `OSMOSIS_TOKEN_STORE=keyring` to require the keyring or `file` to select file storage explicitly ([#364](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/364)).
- `osmosis train info` lists checkpoints for running training runs ([#360](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/360)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.2...v0.3.3)

## 0.3.3rc3 - 2026-09-11

See the [0.3.3rc3 release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.3rc3).

## 0.3.3rc2 - 2026-09-09

See the [0.3.3rc2 release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.3rc2).

## 0.3.3rc1 - 2026-09-07

See the [0.3.3rc1 release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.3rc1).

## 0.3.2 - 2026-08-31

### Breaking Changes

- Removed the public `MessageResult`, `GraderInitRequest`, `GraderInitResponse`, `RolloutDriver`, and `resolve_workspace_directory_from_cwd()` APIs; replace `MessageResult` with `OperationResult`, `RolloutDriver` with `HttpRolloutDriver`, and workspace lookup with `resolve_workspace_directory()` ([#328](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/328)).
- The SDK no longer declares `requests` as a base dependency or `tqdm` in the `rubric` extra; declare either package directly if your project imports it ([#328](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/328)).

### Added

- `osmosis eval run` now reaches Daytona, SkyPilot, and other cloud sandboxes through a managed `cloudflared` or bring-your-own tunnel, started automatically when the sandbox cannot reach host loopback ([#327](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/327), [#335](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/335)).
- Added a root `--workspace <name>` selector for workspace-scoped platform commands; benchmark operations can now run without a local repository, while training and evaluation submit accept an absolute config path when its Git repository matches the selected workspace ([#332](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/332)).
- `osmosis eval upload <run-name>` now resolves completed runs from `.osmosis/evals`, while explicit custom directories remain supported ([#335](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/335)).
- Documented the `eval` installation extra and declared Python 3.14 support ([#337](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/337)).

### Changed

- Local `osmosis eval run --dataset-file ...` no longer loads platform credentials unless `--upload` is also requested ([#332](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/332)).
- Local eval output, retry, resume, and upload paths are now shown relative to the invocation directory when possible, keeping generated commands copyable from workspace subdirectories ([#335](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/335)).
- Newly scaffolded rollouts now depend on the stable `osmosis-ai[server]>=0.3.0,<0.4` release line instead of an RC baseline ([#337](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/337)).

### Fixed

- Hardened local eval startup and tunneling: the model and rollout server are validated before a tunnel opens, slow non-streaming responses stay alive, a registered Cloudflare connection is accepted when the host cannot probe the tunnel URL, and unreachable endpoints fail fast instead of hanging ([#327](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/327), [#335](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/335), [#337](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/337)).
- Local evaluation now warns when the CLI and rollout environments use different `osmosis-ai` versions ([#330](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/330)).
- The `harbor` extra now installs Harbor's Daytona dependencies so Daytona environments work without separate dependency setup ([#331](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/331)).
- Secrets-file values now override the process environment only for the local eval run and are restored on every exit path, and orphan cleanup rejects symlinked run directories and state files ([#337](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/337)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.1...v0.3.2)

## 0.3.2rc3 - 2026-08-31

[Incremental release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.2rc3)

## 0.3.2rc2 - 2026-08-31

[Incremental release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.2rc2)

## 0.3.2rc1 - 2026-08-28

[Incremental release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.2rc1)

## 0.3.1 - 2026-08-24

### Breaking Changes

- `RolloutDriver.run` now takes a single `RolloutRunRequest` argument; update custom drivers and callers to pass the request object ([#307](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/307)).
- Removed `ExecutionBackend.max_concurrency` and the import-time `osmosis_ai.platform.auth.PLATFORM_URL`; use the rollout server's `/health` capacity and `get_platform_url()` for the active platform URL ([#315](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/315)).
- Removed unused server-owned fields from the public API record types; stop reading `UploadInfo.s3_key` / `.upload_id`, `DatasetFile.df_stats` / `.organization_id`, `TrainingRunMetrics.training_run_id`, `EvalRunMetrics.eval_run_id`, `RolloutInfo.last_synced_at`, and `TrainingRunCheckpoints.training_run_id` ([#315](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/315)).

### Added

- Added crash-safe `osmosis eval run` through the new `eval` extra for local evaluation from the same TOML used by managed runs, with dataset slicing, resumable output, uv-managed rollout environments, Local and Harbor Docker backends, readable run names, official OpenAI Responses routing, bounded admission, and orphan-server cleanup ([#307](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/307), [#310](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/310), [#316](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/316), [#317](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/317), [#318](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/318), [#321](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/321), [#322](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/322), [#323](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/323)).
- Added server-authoritative, idempotent `osmosis eval upload <run-dir>` and `eval run --upload` to import completed local runs without launching a managed evaluation ([#319](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/319), [#321](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/321)).

### Changed

- Standardized the CLI machine contract so `--json` and `--plain` never prompt, JSON errors use stable `{code, message, details}` envelopes on stderr, machine-readable warnings use JSON Lines, and non-finite values cannot produce invalid JSON ([#304](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/304)).
- Platform-scoped logins now persist in the operating-system keyring across directories and environments, keep credentials after HTTP 401 responses, and validate non-production environment tokens against `OSMOSIS_TOKEN_PLATFORM_URL` before network access ([#320](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/320)).

### Fixed

- Aligned Mini SWE-agent benchmark credential validation with the Platform while preserving Cursor CLI harness-key requirements ([#306](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/306)).
- `osmosis dev server up` now prints the one-time API key returned by the Platform so the provisioned server can be used immediately ([#305](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/305)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.3.0...v0.3.1)

## 0.3.0 - 2026-08-11

### Breaking Changes

- Each rollout now produces exactly one `RolloutSample` and reward through rollout-scoped URLs; migrate `samples`, `register_sample_source()`, and `set_sample_reward()` to `sample`, `set_sample_source()`, and `set_reward()`, remove per-call routing headers, and adopt the single-sample artifact contract ([#235](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/235)).
- Runtime integrations now use the `server`, `strands`, `openai-agents`, `harbor`, `rubric`, and `parquet` extras with explicit feature imports; update `AgentWorkflow.run()` to return one message history, replace `save_trajectories()` with `save_trajectory()`, and remove dependencies on the deleted `osmosis_ai.eval.common` and `osmosis_ai.rollout.validator` modules ([#270](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/270), [#277](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/277)).
- `HarborBackend` now refers to the container-native implementation previously named `HarborBackendV2`; the legacy backend, its constructor arguments, `OsmosisInstalledAgent`, and `HarborAgentWorkflowContext` are removed ([#272](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/272), [#291](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/291), [#292](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/292)).
- Datasets now use one uniform prompt or metadata schema across every row, and benchmark detail consumers must replace `required_secret_names` with `requires_judge_api_key` ([#282](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/282), [#290](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/290)).

### Added

- Added benchmark catalog, submission, run inspection, logs, cancellation, and output downloads through the `osmosis benchmark` CLI ([#265](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/265)).
- Added the container-native Harbor backend with installable workflow bundles, native agents, template and dataset task modes, prewarming, lifecycle diagnostics, artifact collection, admission control, status polling, and cancellation ([#272](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/272), [#285](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/285), [#286](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/286), [#287](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/287)).
- `osmosis train submit`, `eval submit`, and `benchmark submit` can supply per-run secrets from a dotenv file, standard input, the process environment, or an interactive prompt without saving them to the platform secret store ([#290](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/290)).
- `osmosis quickstart` now guides users through authentication, workspace repository setup, cloning, billing checks, and a ready-to-paste agent prompt, with matching workspace and quickstart APIs on `OsmosisClient` ([#299](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/299)).

### Fixed

- Hardened rollout packaging, finite LocalBackend deadlines, reward validation and callback delivery, Harbor credential and artifact handling, native-agent diagnostics, ATIF trajectory preservation, and secrets-file parsing ([#277](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/277), [#279](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/279), [#280](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/280), [#281](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/281), [#298](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/298)).

See [Migrating from 0.2.31 to 0.3](docs/migrating-to-0.3.md) for the complete upgrade checklist.

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.2.31...v0.3.0)

## 0.3.0rc4 - 2026-08-11

[Incremental release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.0rc4)

## 0.3.0rc3 - 2026-08-07

[Incremental release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.0rc3)

## 0.3.0rc2 - 2026-08-07

[Incremental release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.0rc2)

## 0.3.0rc1 - 2026-07-28

[Incremental release notes](https://github.com/Osmosis-AI/osmosis-sdk-python/releases/tag/v0.3.0rc1)

## 0.2.31 - 2026-07-28

### Changed

- LiteLLM 1.91.1 is now the minimum supported version for the SDK's model integrations ([#268](https://github.com/Osmosis-AI/osmosis-sdk-python/pull/268)).

[Full changelog](https://github.com/Osmosis-AI/osmosis-sdk-python/compare/v0.2.30...v0.2.31)
