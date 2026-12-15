"""The datasets the bench uses, each pinned to one exact version, and their local copies."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from ftbench.settings import Settings


@dataclass(frozen=True)
class DataSource:
    """A Hugging Face dataset repository pinned to a commit."""

    name: str
    repo_id: str
    revision: str


BANKING77 = DataSource("banking77", "PolyAI/banking77", "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6")
HELLASWAG = DataSource("hellaswag", "Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76")
PIQA = DataSource("piqa", "baber/piqa", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1")
SQL_CREATE_CONTEXT = DataSource(
    "sql-create-context", "b-mc2/sql-create-context", "9d80a6a118b838d9defc3798d659a54a2ac2ff37"
)
"""Text-to-SQL: 78,577 questions with their table descriptions and SQL answers (CC BY 4.0)."""
SOURCES = (BANKING77, HELLASWAG, PIQA, SQL_CREATE_CONTEXT)


def local_dir(source: DataSource, settings: Settings) -> Path:
    """``data/raw/<name>/<revision>/``: every file of the repository as it was downloaded."""
    return settings.data_dir / "raw" / source.name / source.revision


def fetch(source: DataSource, settings: Settings) -> Path:
    """Download every file of the pinned revision (already present files are kept)."""
    token = settings.hf_token.get_secret_value() if settings.hf_token else None
    target = local_dir(source, settings)
    snapshot_download(
        source.repo_id,
        repo_type="dataset",
        revision=source.revision,
        local_dir=target,
        token=token,
    )
    return target


def file_manifest(folder: Path) -> dict[str, dict[str, object]]:
    """Size and SHA-256 of every file under ``folder``, except Hugging Face's own cache."""
    manifest: dict[str, dict[str, object]] = {}
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.is_file() and relative.parts[0] != ".cache":
            manifest[str(relative)] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    return manifest
