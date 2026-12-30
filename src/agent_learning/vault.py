"""Strict read-only local Obsidian vault connector with symlink-safe path sandboxing.

Safety guarantees:
- Resolves `os.path.realpath()` on the root and every discovered/requested file.
- Hard-rejects path traversal (`..`), symlinks resolving outside `allowed_root`,
  hidden files/directories (e.g. `.obsidian`, `.git`, `.env`), and non-`.md`/`.txt` files.
- Exposes zero write, rename, or delete operations against the vault.
- Auto-detects genre, publication date, authority prior, tags, and `supersedes` edges
  from Obsidian YAML frontmatter, folder conventions, content heuristics, and filenames.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .config import ValuePolicy
from .models import SourceGenre

ALLOWED_EXTENSIONS = {".md", ".txt"}
FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")
DATE_YMD_RE = re.compile(r"\b(20\d{2}|19\d{2})[-_](\d{2})[-_](\d{2})\b")
YEAR_RE = re.compile(r"\b(20[0-3]\d|19[89]\d)\b")
ARXIV_ID_RE = re.compile(r"\b(?:arxiv[:/\s]*)?(\d{4}\.\d{4,5})\b", re.IGNORECASE)
HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


class VaultSecurityError(PermissionError):
    """Raised when a path escapes the allowed vault root or violates sandbox allowlists."""


class VaultReadOnlyError(PermissionError):
    """Raised if any mutation attempt is ever invoked on the vault connector."""


@dataclass(frozen=True)
class ParsedVaultNote:
    doc_id: str
    rel_path: str
    title: str
    body: str
    frontmatter: dict[str, Any]
    source_genre: SourceGenre
    published_at_epoch: int
    authority_score: float
    tags: list[str]
    supersedes_targets: list[str]
    provenance_uri: str


@dataclass(frozen=True)
class RawChunk:
    chunk_id: str
    doc_id: str
    rel_path: str
    title: str
    content: str
    token_count: int
    source_genre: SourceGenre
    published_at_epoch: int
    authority_score: float
    tags: list[str]
    supersedes_targets: list[str]
    provenance_uri: str


def estimate_token_count(text: str) -> int:
    """Fast deterministic token count approximation (~1.3 tokens per whitespace word)."""
    words = re.findall(r"\S+", text)
    if not words:
        return 1
    return max(1, int(round(len(words) * 1.32)))


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Extract optional YAML frontmatter from an Obsidian markdown file."""
    match = FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    fm_raw = match.group(1)
    body = raw_text[match.end() :]
    try:
        parsed = yaml.safe_load(fm_raw)
        if not isinstance(parsed, dict):
            parsed = {}
    except yaml.YAMLError:
        parsed = {}
    return parsed, body


def _normalize_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        items = [x.strip() for x in val.split(",") if x.strip()]
    elif isinstance(val, (list, tuple, set)):
        items = [str(x).strip() for x in val if str(x).strip()]
    else:
        items = [str(val).strip()]
    cleaned: list[str] = []
    for item in items:
        m = WIKILINK_RE.search(item)
        if m:
            item = m.group(1).strip()
        item = Path(item).stem if item.endswith((".md", ".txt")) else item
        cleaned.append(item)
    return cleaned


def _detect_genre(rel_path: str, frontmatter: dict[str, Any], body: str) -> SourceGenre:
    valid_genres: set[str] = {
        "foundational_paper",
        "empirical_paper",
        "survey_review",
        "engineering_blog",
        "news_commentary_blog",
    }
    for key in ("source_genre", "genre", "doc_type", "type"):
        raw = str(frontmatter.get(key, "")).strip().lower().replace("-", "_").replace(" ", "_")
        if raw in valid_genres:
            return raw  # type: ignore[return-value]
        if raw in {"foundational", "classic", "theory", "seminal"}:
            return "foundational_paper"
        if raw in {"survey", "review", "systematic_review", "meta_analysis"}:
            return "survey_review"
        if raw in {"paper", "arxiv", "preprint", "research_paper", "empirical"}:
            return "empirical_paper"
        if raw in {"engineering", "postmortem", "docs", "technical_blog"}:
            return "engineering_blog"
        if raw in {"news", "commentary", "recap", "digest", "opinion", "newsletter", "blog"}:
            return "news_commentary_blog"

    lower_path = rel_path.lower()
    lower_head = body[:800].lower()
    tags = {t.lower() for t in _normalize_str_list(frontmatter.get("tags"))}

    if "foundational" in lower_path or "seminal" in tags or "theory" in tags:
        return "foundational_paper"
    if (
        "survey" in lower_path
        or "review" in lower_path
        or "systematic review" in lower_head
        or "meta-analysis" in lower_head
        or "survey" in tags
    ):
        return "survey_review"
    if (
        "arxiv" in lower_path
        or "papers/" in lower_path
        or frontmatter.get("arxiv_id")
        or ARXIV_ID_RE.search(body[:500])
        or ("abstract" in lower_head and ("methodology" in lower_head or "empirical" in lower_head))
    ):
        return "empirical_paper"
    if (
        "engineering" in lower_path
        or "postmortem" in lower_path
        or "engineering" in tags
        or "postmortem" in tags
    ):
        return "engineering_blog"
    if (
        "news" in lower_path
        or "recap" in lower_path
        or "digest" in lower_path
        or "hot_take" in lower_path
        or "news" in tags
        or "recap" in tags
    ):
        return "news_commentary_blog"
    return "engineering_blog"


def _parse_published_epoch(
    frontmatter: dict[str, Any], rel_path: str, title: str, file_mtime: float
) -> int:
    for key in ("published", "published_at", "date", "created", "year"):
        val = frontmatter.get(key)
        if val is None:
            continue
        if isinstance(val, datetime):
            dt = val if val.tzinfo else val.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        if hasattr(val, "year") and hasattr(val, "month") and hasattr(val, "day"):
            dt = datetime(val.year, val.month, val.day, tzinfo=timezone.utc)
            return int(dt.timestamp())
        s = str(val).strip()
        if re.fullmatch(r"\d{4}", s):
            return int(datetime(int(s), 6, 15, tzinfo=timezone.utc).timestamp())
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
            try:
                dt = datetime.strptime(s[:19], fmt[: len(s[:19])])
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return int(dt.timestamp())
            except ValueError:
                continue

    for probe in (rel_path, title):
        m = DATE_YMD_RE.search(probe)
        if m:
            try:
                dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
                return int(dt.timestamp())
            except ValueError:
                pass
        y = YEAR_RE.search(probe)
        if y:
            return int(datetime(int(y.group(1)), 6, 15, tzinfo=timezone.utc).timestamp())

    return int(file_mtime)


def _compute_authority(
    genre: SourceGenre, frontmatter: dict[str, Any], policy: ValuePolicy
) -> float:
    if "authority" in frontmatter or "authority_score" in frontmatter:
        raw = frontmatter.get("authority_score", frontmatter.get("authority"))
        try:
            return max(0.0, min(1.0, float(raw)))
        except (TypeError, ValueError):
            pass

    base = policy.source_priors[genre].base_authority
    citations = frontmatter.get("citations")
    boost = 0.0
    if citations is not None:
        try:
            c = max(0, int(citations))
            # Smooth log boost up to +0.08 for highly cited papers
            boost = min(0.08, 0.025 * math.log10(c + 1))
        except (TypeError, ValueError):
            pass

    venue = str(frontmatter.get("venue", "")).lower()
    if any(v in venue for v in ("neurips", "icml", "iclr", "acl", "emnlp", "aaai", "acm", "nature")):
        boost += 0.03
    return round(max(0.0, min(1.0, base + boost)), 4)


def _extract_title(frontmatter: dict[str, Any], body: str, rel_path: str) -> str:
    if frontmatter.get("title"):
        return str(frontmatter["title"]).strip()
    m = HEADING_RE.search(body)
    if m:
        return m.group(1).strip()
    return Path(rel_path).stem.replace("_", " ").replace("-", " ").strip().title()


def _split_markdown_chunks(body: str, max_tokens: int = 420) -> list[str]:
    """Split markdown into coherent section/paragraph chunks without mid-sentence tearing."""
    text = body.strip()
    if not text:
        return []
    if estimate_token_count(text) <= max_tokens:
        return [text]

    sections = re.split(r"(?m)(?=^#{1,4}\s+)", text)
    chunks: list[str] = []
    current = ""
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if estimate_token_count(sec) > max_tokens:
            if current:
                chunks.append(current.strip())
                current = ""
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", sec) if p.strip()]
            buf = ""
            for para in paragraphs:
                candidate = f"{buf}\n\n{para}".strip() if buf else para
                if estimate_token_count(candidate) <= max_tokens or not buf:
                    buf = candidate
                else:
                    chunks.append(buf)
                    buf = para
            if buf:
                chunks.append(buf)
        else:
            candidate = f"{current}\n\n{sec}".strip() if current else sec
            if estimate_token_count(candidate) <= max_tokens or not current:
                current = candidate
            else:
                chunks.append(current.strip())
                current = sec
    if current:
        chunks.append(current.strip())
    return chunks


class ReadOnlyObsidianVault:
    """Strict read-only, symlink-safe local Obsidian vault reader."""

    def __init__(
        self,
        vault_path: str | Path,
        allowed_subfolder: str | None = None,
    ) -> None:
        raw_root = Path(vault_path)
        if not raw_root.exists() or not raw_root.is_dir():
            raise FileNotFoundError(f"Obsidian vault directory does not exist: {raw_root}")

        self._vault_root = Path(os.path.realpath(raw_root))
        if allowed_subfolder:
            if ".." in Path(allowed_subfolder).parts:
                raise VaultSecurityError("Path traversal '..' is forbidden in allowed_subfolder")
            candidate_sub = self._vault_root / allowed_subfolder
            resolved_sub = Path(os.path.realpath(candidate_sub))
            self._assert_within_root(resolved_sub, self._vault_root)
            if not resolved_sub.exists() or not resolved_sub.is_dir():
                raise FileNotFoundError(f"Allowed subfolder does not exist: {allowed_subfolder}")
            self._allowed_root = resolved_sub
        else:
            self._allowed_root = self._vault_root

    @property
    def allowed_root(self) -> Path:
        return self._allowed_root

    @staticmethod
    def _assert_within_root(resolved_path: Path, root: Path) -> None:
        try:
            resolved_path.relative_to(root)
        except ValueError as exc:
            raise VaultSecurityError(
                f"Access denied: resolved path escapes allowed vault root ({resolved_path.name})"
            ) from exc

    @staticmethod
    def _has_hidden_segment(rel_path: Path) -> bool:
        return any(part.startswith(".") for part in rel_path.parts)

    def validate_and_resolve(self, relative_path: str | Path) -> Path:
        """Validate a relative path against traversal, hidden dotfiles, symlinks, and extensions."""
        rel = Path(relative_path)
        if rel.is_absolute():
            raise VaultSecurityError("Absolute paths are forbidden; supply a vault-relative path")
        if ".." in rel.parts:
            raise VaultSecurityError("Path traversal ('..') is forbidden")
        if self._has_hidden_segment(rel):
            raise VaultSecurityError(f"Hidden dotfiles/directories are forbidden: {rel.as_posix()}")

        candidate = self._allowed_root / rel
        resolved = Path(os.path.realpath(candidate))
        self._assert_within_root(resolved, self._allowed_root)

        if resolved.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise VaultSecurityError(
                f"Disallowed file extension '{resolved.suffix}'; allowlist is {sorted(ALLOWED_EXTENSIONS)}"
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"Vault file not found: {rel.as_posix()}")
        return resolved

    def read_text(self, relative_path: str | Path) -> str:
        """Read a validated note strictly in read-only mode."""
        resolved = self.validate_and_resolve(relative_path)
        with open(resolved, mode="r", encoding="utf-8") as fh:
            return fh.read()

    def write_text(self, *args: Any, **kwargs: Any) -> None:
        """Fail-closed guard preventing accidental writes to the Obsidian vault."""
        raise VaultReadOnlyError("ReadOnlyObsidianVault forbids all write operations.")

    def delete_file(self, *args: Any, **kwargs: Any) -> None:
        """Fail-closed guard preventing accidental deletions in the Obsidian vault."""
        raise VaultReadOnlyError("ReadOnlyObsidianVault forbids all delete operations.")

    def rename_file(self, *args: Any, **kwargs: Any) -> None:
        """Fail-closed guard preventing accidental renames in the Obsidian vault."""
        raise VaultReadOnlyError("ReadOnlyObsidianVault forbids all rename operations.")

    def iter_allowed_relative_paths(self) -> list[str]:
        """Deterministically list all sandbox-safe `.md` and `.txt` files relative to allowed_root."""
        discovered: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self._allowed_root, followlinks=False):
            # Prune hidden directories (.obsidian, .git, .trash, etc.) and escaping symlink dirs
            safe_dirs: list[str] = []
            for d in sorted(dirnames):
                if d.startswith("."):
                    continue
                full_dir = Path(dirpath) / d
                resolved_dir = Path(os.path.realpath(full_dir))
                try:
                    self._assert_within_root(resolved_dir, self._allowed_root)
                    safe_dirs.append(d)
                except VaultSecurityError:
                    continue
            dirnames[:] = safe_dirs

            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                full_file = Path(dirpath) / fname
                rel = full_file.relative_to(self._allowed_root)
                try:
                    self.validate_and_resolve(rel)
                    discovered.append(rel.as_posix())
                except (VaultSecurityError, FileNotFoundError):
                    continue
        return sorted(discovered)

    def compute_vault_manifest_sha256(self) -> dict[str, str]:
        """Hash every regular file in the vault (including hidden/non-md) to verify 0 mutations."""
        manifest: dict[str, str] = {}
        for dirpath, dirnames, filenames in os.walk(self._vault_root, followlinks=False):
            dirnames.sort()
            for fname in sorted(filenames):
                full_path = Path(dirpath) / fname
                if full_path.is_symlink() or not full_path.is_file():
                    continue
                rel = full_path.relative_to(self._vault_root).as_posix()
                digest = hashlib.sha256(full_path.read_bytes()).hexdigest()
                manifest[rel] = digest
        return manifest

    def load_notes(self, policy: ValuePolicy) -> list[ParsedVaultNote]:
        """Parse all allowed notes into structured ParsedVaultNote instances."""
        notes: list[ParsedVaultNote] = []
        for rel_path in self.iter_allowed_relative_paths():
            resolved = self.validate_and_resolve(rel_path)
            raw_text = self.read_text(rel_path)
            frontmatter, body = parse_frontmatter(raw_text)
            doc_id = Path(rel_path).stem
            title = _extract_title(frontmatter, body, rel_path)
            genre = _detect_genre(rel_path, frontmatter, body)
            published_at_epoch = _parse_published_epoch(
                frontmatter, rel_path, title, resolved.stat().st_mtime
            )
            authority = _compute_authority(genre, frontmatter, policy)
            tags = _normalize_str_list(frontmatter.get("tags"))
            supersedes_targets = _normalize_str_list(frontmatter.get("supersedes"))
            provenance_uri = str(
                frontmatter.get("url")
                or frontmatter.get("source")
                or (
                    f"https://arxiv.org/abs/{frontmatter['arxiv_id']}"
                    if frontmatter.get("arxiv_id")
                    else f"vault://{rel_path}"
                )
            )
            notes.append(
                ParsedVaultNote(
                    doc_id=doc_id,
                    rel_path=rel_path,
                    title=title,
                    body=body.strip(),
                    frontmatter=frontmatter,
                    source_genre=genre,
                    published_at_epoch=published_at_epoch,
                    authority_score=authority,
                    tags=tags,
                    supersedes_targets=supersedes_targets,
                    provenance_uri=provenance_uri,
                )
            )
        return notes

    def load_chunks(self, policy: ValuePolicy, max_tokens: int = 450) -> list[RawChunk]:
        """Load and deterministically chunk all allowed Obsidian vault notes."""
        chunks: list[RawChunk] = []
        for note in self.load_notes(policy):
            parts = _split_markdown_chunks(note.body, max_tokens=max_tokens)
            for idx, part in enumerate(parts):
                chunk_id = note.doc_id if len(parts) == 1 else f"{note.doc_id}::c{idx + 1}"
                chunks.append(
                    RawChunk(
                        chunk_id=chunk_id,
                        doc_id=note.doc_id,
                        rel_path=note.rel_path,
                        title=note.title,
                        content=part,
                        token_count=estimate_token_count(part),
                        source_genre=note.source_genre,
                        published_at_epoch=note.published_at_epoch,
                        authority_score=note.authority_score,
                        tags=note.tags,
                        supersedes_targets=note.supersedes_targets,
                        provenance_uri=note.provenance_uri,
                    )
                )
        return chunks


def assert_sidecar_outside_vault(sidecar_path: str | Path, vault_path: str | Path) -> None:
    """Ensure the sidecar database never writes inside OBSIDIAN_VAULT_PATH."""
    resolved_vault = Path(os.path.realpath(vault_path))
    resolved_sidecar = Path(os.path.realpath(Path(sidecar_path).parent)) / Path(sidecar_path).name
    try:
        resolved_sidecar.relative_to(resolved_vault)
    except ValueError:
        return
    raise VaultSecurityError(
        "Sidecar database path must live strictly OUTSIDE OBSIDIAN_VAULT_PATH."
    )


def sanitize_vault_display_name(vault_path: str | Path) -> str:
    """Return a non-PII display label (directory basename only, never absolute home paths)."""
    return Path(vault_path).name or "vault"
