"""Disk-streamed downloads for Harbor's built-in OpenSandbox environment."""

from __future__ import annotations

import stat
import tempfile
from contextlib import aclosing, suppress
from pathlib import Path, PurePosixPath

from harbor.environments.opensandbox import OpenSandboxEnvironment


class _StreamingOpenSandboxEnvironment(OpenSandboxEnvironment):
    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Publish only complete files. Cancellation or a failed remote read must
        # leave any previous download intact and discard the partial copy.
        with tempfile.TemporaryDirectory(
            dir=target.parent, prefix=".osmosis-download-"
        ) as tmp:
            partial = Path(tmp) / "download"
            with partial.open("wb") as output:
                chunks = await self._sandbox.files.read_bytes_stream(source_path)
                async with aclosing(chunks):
                    async for chunk in chunks:
                        output.write(chunk)
            with suppress(FileNotFoundError):
                mode = target.lstat().st_mode
                if stat.S_ISREG(mode):
                    partial.chmod(stat.S_IMODE(mode))
            partial.replace(target)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        target = Path(target_dir).resolve()
        target.mkdir(parents=True, exist_ok=True)
        search = self._load_opensandbox()["SearchEntry"]
        entries = await self._sandbox.files.search(
            search(path=source_dir, pattern="**")
        )
        for entry in entries:
            relative = PurePosixPath(entry.path).relative_to(source_dir)
            path = target / relative
            if ".." in relative.parts or not path.resolve().is_relative_to(target):
                raise ValueError("Sandbox download path escapes its destination")
            kind = str(getattr(entry, "entry_type", "") or "").lower()
            unknown = kind in {"", "unknown"}
            if kind.endswith("directory") or (
                unknown and await self.is_dir(entry.path)
            ):
                path.mkdir(parents=True, exist_ok=True)
            elif kind.endswith("file") or (unknown and await self.is_file(entry.path)):
                try:
                    await self.download_file(entry.path, path)
                except OSError:
                    # Surface local storage failures to Harbor.
                    raise
                except Exception as exc:
                    self.logger.warning(
                        "Skipping unreadable entry %s: %s", entry.path, exc
                    )
            else:
                self.logger.warning(
                    "Skipping non-regular entry %s (type=%s)", entry.path, kind
                )
