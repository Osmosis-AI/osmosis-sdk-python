"""Disk-streamed downloads for Harbor's built-in OpenSandbox environment."""

from __future__ import annotations

import codecs
import stat
import tempfile
from collections import deque
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from harbor.environments.opensandbox import OpenSandboxEnvironment

_VERIFIER_DIR = PurePosixPath("/logs/verifier")
_LOG_EDGE_BYTES = 4 * 1024 * 1024


async def _write_verifier_log(chunks: AsyncIterator[bytes], output: BinaryIO) -> None:
    """Keep both ends of large test logs before Harbor's whole-text scrub."""
    head_left = _LOG_EDGE_BYTES
    head_end = b""
    tail: deque[bytes] = deque()
    tail_bytes = total = 0
    async for chunk in chunks:
        total += len(chunk)
        if head_left:
            n = min(len(chunk), head_left)
            output.write(chunk[:n])
            head_end = (head_end + chunk[max(0, n - 4) : n])[-4:]
            head_left -= n
            chunk = chunk[n:]
        if chunk:
            chunk = chunk[-_LOG_EDGE_BYTES:]
            tail.append(chunk)
            tail_bytes += len(chunk)
            while tail_bytes - len(tail[0]) >= _LOG_EDGE_BYTES:
                tail_bytes -= len(tail.popleft())
    omitted = total - 2 * _LOG_EDGE_BYTES
    if omitted > 0:
        # Keep valid UTF-8 logs decodable by Harbor's text credential scrub,
        # even if either edge lands in the middle of a multibyte character.
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        decoder.decode(head_end)
        pending = len(decoder.getstate()[0])
        if pending:
            output.seek(-pending, 1)
        tail[0] = tail[0][tail_bytes - _LOG_EDGE_BYTES :]
        dropped = 0
        while dropped < 3 and tail and tail[0][0] & 0xC0 == 0x80:
            piece = tail.popleft()[1:]
            if piece:
                tail.appendleft(piece)
            dropped += 1
        omitted += pending + dropped
        output.write(
            f"\n[osmosis: {omitted} bytes of verifier output omitted]\n".encode()
        )
    output.writelines(tail)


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
                    source = PurePosixPath(source_path)
                    if source.parent == _VERIFIER_DIR and (
                        source.suffix == ".log"
                        or source.name in {"test-stdout.txt", "test-stderr.txt"}
                    ):
                        await _write_verifier_log(chunks, output)
                    else:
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
