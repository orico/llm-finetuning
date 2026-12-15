"""Writes that never leave a half-written file behind.

Whole files are written under a temporary name in the same folder, flushed to
disk, then renamed over the target, so a reader sees either the old or the new
content. A crash can leave the temporary file behind; nothing removes it.
Line logs are appended one complete line per write and flushed.
"""

import json
import os
from pathlib import Path
from typing import Any

import yaml


def _fsync_write(path: Path, data: bytes, mode: str) -> None:
    with path.open(mode) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def write_bytes(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` atomically."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    _fsync_write(temporary, data, "wb")
    temporary.replace(path)


def write_text(path: Path, text: str) -> None:
    write_bytes(path, text.encode())


def write_json(path: Path, value: Any) -> None:
    write_text(path, json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def write_yaml(path: Path, value: Any) -> None:
    write_text(path, yaml.safe_dump(value, sort_keys=True, allow_unicode=True))


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON record as one line."""
    line = json.dumps(record, sort_keys=True, default=str) + "\n"
    _fsync_write(path, line.encode(), "ab")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every record of a line log; a missing file has none."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
