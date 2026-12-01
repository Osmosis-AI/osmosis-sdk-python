"""Sanitize and finalize native trial evidence before its working copy is removed."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from osmosis_ai.rollout.backend.harbor.diagnostics import (
    REDACTED,
    redact_secrets,
    sensitive_key,
)
from osmosis_ai.rollout.utils.evidence import (
    EVIDENCE_SCHEMA,
    MAX_EVIDENCE_FILE_BYTES,
    _open_directory,
    _open_regular,
    evidence_path,
    evidence_rollout_id,
)

# Credentials in structured records, shell assignments, HTTP headers and URLs.
# Each identifier is tried once from its first character; the lookahead finds the
# keyword without rescanning the identifier from every later offset, so long
# identifier-like runs stay linear instead of backtracking quadratically. An
# existing redaction is matched whole, so sanitizing again changes nothing.
_ASSIGNMENT = re.compile(
    r"""(?ix)(?<![\w-])((?=[\w-]*(?:api[_-]?key|authorization|password|credential|secret|token))[\w-]+\s*[=:]\s*)(\[REDACTED\]|"[^"\n]*"|'[^'\n]*'|[^\s,;\]}]+)"""
)
_AUTH_TOKEN = re.compile(r"(?i)\b(Bearer|Basic)\s+[^\s\"',;]+")
# Start a scheme only where its run starts; leading digits and punctuation stay
# in the retained group, so "1http://u:p@h" still becomes "1http://[REDACTED]@h".
_URL_USERINFO = re.compile(
    r"(?<![a-z0-9+.-])([0-9+.-]*[a-z][a-z0-9+.-]*://)(?=[^\s/@]+:[^\s/@])[^\s/@]+@",
    re.IGNORECASE,
)
MAX_NATIVE_FILE_BYTES = MAX_EVIDENCE_FILE_BYTES
NATIVE_SELECTION_POLICY = "harbor-native-logs-v1"

# Each rule keeps capture group 1 and appends the given suffix.
_REDACTION_RULES = (
    (_AUTH_TOKEN, " " + REDACTED),
    (_ASSIGNMENT, REDACTED),
    (_URL_USERINFO, REDACTED + "@"),
)


def _write_utf8(output: io.BytesIO, text: str, start: int, end: int) -> None:
    # A single non-BMP character can widen a whole str to four bytes per character.
    # Keep the slices small even when matches are megabytes apart.
    step = 64 * 1024
    for offset in range(start, end, step):
        chunk = text[offset : min(offset + step, end)]
        # Preserve escaped lone surrogates in JSON strings until json.dumps.
        output.write(chunk.encode(errors="surrogatepass"))


def _replace_log_matches(
    text: str, pattern: re.Pattern[str], suffix: str
) -> bytes | None:
    """Return the redacted bytes, or None if the pattern has no matches."""
    output = io.BytesIO()
    previous_end = 0
    replacement = suffix.encode()
    for match in pattern.finditer(text):
        # Copy through the prefix (e.g. "password="), then skip the secret.
        _write_utf8(output, text, previous_end, match.end(1))
        output.write(replacement)
        previous_end = match.end()
    if previous_end == 0:
        return None
    _write_utf8(output, text, previous_end, len(text))
    return output.getvalue()


def _application_state(name: str) -> str | None:
    """Recognize application storage, without excluding its sibling text logs."""
    parts = name.split("/")
    if parts[:1] != ["logs"]:
        return None
    if len(parts) > 2 and parts[1] in {"agent", "user-agent"}:
        relative = parts[2:]
    elif len(parts) > 4 and parts[1] == "steps" and parts[3] in {"agent", "user-agent"}:
        relative = parts[4:]
    else:
        return None
    if relative[:3] != ["opencode", "xdg-data", "opencode"] or len(relative) != 4:
        return None
    if relative[3] in {"opencode.db", "opencode.db-wal", "opencode.db-shm"}:
        return "opencode_database"
    if relative[3] == "snapshot":
        return "opencode_snapshot"
    return None


def sanitized_text(data: bytes, api_key: str | None) -> bytes:
    def clean(source: str | bytes) -> bytes | None:
        """Return redacted bytes, or None when the original can be reused."""
        redacted = None
        if api_key:
            if isinstance(source, bytes):
                key = api_key.encode(errors="surrogatepass")
                if key in source:
                    redacted = source.replace(key, REDACTED.encode())
            elif api_key in source:
                redacted = source.replace(api_key, REDACTED).encode(
                    errors="surrogatepass"
                )
            if redacted is not None:
                source = redacted

        # Keep each replacement in bytes until the next regex needs Unicode text.
        for pattern, suffix in _REDACTION_RULES:
            if isinstance(source, bytes):
                if pattern is _URL_USERINFO and b"://" not in source:
                    continue
                source = source.decode(errors="surrogatepass")
            updated = _replace_log_matches(source, pattern, suffix)
            if updated is not None:
                source = updated
                redacted = updated
        return redacted

    def clean_json_string(value: str) -> str:
        updated = clean(value)
        return value if updated is None else updated.decode(errors="surrogatepass")

    def strings(value: Any) -> Any:
        if isinstance(value, dict):
            result = {}
            for key, child in value.items():
                normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()
                normalized = normalized.replace("-", "_")
                credential = sensitive_key(normalized) or normalized.endswith(
                    ("access_key", "access_key_id", "private_key")
                )
                result[clean_json_string(key)] = (
                    REDACTED if credential else strings(child)
                )
            return result
        if isinstance(value, list):
            return [strings(child) for child in value]
        return clean_json_string(value) if isinstance(value, str) else value

    text = data.decode("utf-8")  # Binary files cannot be safely inspected as logs.
    try:
        value = json.loads(text)
    except ValueError:
        del text  # The exception releases its reference when we leave this handler.
    else:
        del text  # The parsed value now holds the document contents.
        value = redact_secrets(value, api_key)
        value = strings(value)
        return (json.dumps(value, ensure_ascii=True, indent=2) + "\n").encode()

    updated = clean(data)
    return data if updated is None else updated


def retain_trial_evidence(
    trial_dir: Path,
    artifact_root: Path,
    rollout_id: str,
    *,
    api_key: str | None = None,
    trial_result: Any = None,
    process_id: str | None = None,
) -> bool:
    """Publish a manifest last; unreadable selected evidence stays incomplete.

    Only native result/log records are selected. Configuration, task sources and
    recognized application storage never enter the export. Every selected byte
    is sanitized again even after upstream credential scrubbing. Existing private
    diagnostic retention remains a separate surface.
    """
    evidence_rollout_id(rollout_id)
    if any(path.is_symlink() for path in (artifact_root, *artifact_root.parents)):
        raise ValueError("Linked artifact root")
    artifact_root.mkdir(parents=True, exist_ok=True)
    rollout_root = artifact_root / rollout_id
    if rollout_root.is_symlink():
        raise ValueError("Linked rollout evidence destination")
    rollout_root.mkdir(exist_ok=True)
    destination = rollout_root / "harbor"
    if destination.is_symlink():
        raise ValueError("Linked native evidence destination")
    errors: list[str] = []
    files: list[dict[str, Any]] = []
    excluded: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix=".harbor-", dir=rollout_root) as temporary:
        staged = Path(temporary) / "evidence"
        staged.mkdir(mode=0o700)

        def write(name: str, data: bytes) -> None:
            evidence_path(name)
            if len(data) > MAX_EVIDENCE_FILE_BYTES:
                raise ValueError("Sanitized native file exceeds the size limit")
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            target.write_bytes(data)
            target.chmod(0o600)
            files.append(
                {
                    "path": name,
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )

        def copy(path: Path, name: str) -> None:
            try:
                evidence_path(name)
                if api_key and api_key in name:
                    raise ValueError("credential in filename")
                if path.is_symlink():
                    raise ValueError("linked source")
                if kind := _application_state(name):
                    descriptor = _open_directory(trial_dir)
                    relative = path.relative_to(trial_dir)
                    try:
                        if kind == "opencode_snapshot":
                            child = _open_directory(relative, dir_fd=descriptor)
                            os.close(child)
                        else:
                            with _open_regular(descriptor, relative.as_posix()):
                                pass
                    finally:
                        os.close(descriptor)
                    # Fixed categories and counts avoid exposing dynamic step or
                    # source names. Private trial-log retention is separate.
                    excluded[kind] = excluded.get(kind, 0) + 1
                    return
                if path.is_dir():
                    if name == "result.json":
                        raise ValueError("native result must be a regular file")
                    for child in sorted(path.iterdir()):
                        copy(child, name + "/" + child.name)
                else:
                    descriptor = _open_directory(trial_dir)
                    try:
                        stream = _open_regular(
                            descriptor, path.relative_to(trial_dir).as_posix()
                        )
                    finally:
                        os.close(descriptor)
                    with stream:
                        data = stream.read(MAX_NATIVE_FILE_BYTES + 1)
                        if len(data) > MAX_NATIVE_FILE_BYTES:
                            raise ValueError("native file exceeds sanitization limit")
                        if name == "result.json" and not isinstance(
                            json.loads(data), dict
                        ):
                            raise ValueError("invalid native result")
                        write(name, sanitized_text(data, api_key))
            except (OSError, ValueError, RecursionError):
                # Do not expose an untrusted filename or exception containing a credential.
                errors.append("unreadable_or_unsafe_native_file")

        if trial_dir.is_symlink() or not trial_dir.is_dir():
            errors.append("native_trial_missing")
        else:
            result = trial_dir / "result.json"
            if result.exists() or result.is_symlink():
                copy(result, "result.json")
            elif trial_result is not None and hasattr(trial_result, "model_dump"):
                try:
                    write(
                        "result.json",
                        sanitized_text(
                            json.dumps(trial_result.model_dump(mode="json")).encode(),
                            api_key,
                        ),
                    )
                except (TypeError, ValueError, RecursionError):
                    errors.append("native_result_invalid")
            else:
                errors.append("native_result_missing")
            for name in (
                "trial.log",
                "exception.txt",
                "agent",
                "user-agent",
                "verifier",
            ):
                source = trial_dir / name
                if source.exists() or source.is_symlink():
                    copy(source, "logs/" + name)
            steps = trial_dir / "steps"
            if steps.is_symlink():
                errors.append("unsafe_native_steps")
            elif steps.is_dir():
                try:
                    step_directories = sorted(steps.iterdir())
                except OSError:
                    errors.append("unreadable_native_steps")
                    step_directories = []
                for step in step_directories:
                    if step.is_symlink() or not step.is_dir():
                        errors.append("unsafe_native_step")
                        continue
                    for name in ("agent", "user-agent", "verifier"):
                        source = step / name
                        if source.exists() or source.is_symlink():
                            copy(source, f"logs/steps/{step.name}/{name}")
        manifest = {
            "schema_version": EVIDENCE_SCHEMA,
            "rollout_id": rollout_id,
            "process_id": process_id,
            "selection_policy": NATIVE_SELECTION_POLICY,
            "excluded": dict(sorted(excluded.items())),
            "complete": not errors,
            "files": sorted(files, key=lambda item: item["path"]),
            "errors": errors,
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (staged / "manifest.json").chmod(0o600)
        previous = Path(temporary) / "previous"
        if destination.exists():
            destination.rename(previous)
        staged.rename(destination)
        # TemporaryDirectory removes any replaced partial attempt only after publication.
    return not errors
