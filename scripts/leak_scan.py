#!/usr/bin/env python3
"""Static anti-leakage scanner for public repository safety.

Checks tracked repository files (or explicit paths) for:
- API keys / secrets (cloud tokens, private keys, bearer credentials)
- Personal email addresses and phone numbers
- Absolute local machine home directories (macOS, Linux, Windows)
- Corporate/internal URL or proprietary marker leakage
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# Patterns designed to catch accidental PII, secrets, or local path leaks.
# Rules are deliberately structured so this scanner file itself does not self-trigger.
LEAK_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "secret_api_key",
        re.compile(
            r"(?:AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36}|"
            r"github_pat_[A-Za-z0-9_]{40,}|AKIA[0-9A-Z]{16}|"
            r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
        ),
    ),
    (
        "email_address",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@(?!example\.com\b|example\.org\b)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "phone_number",
        re.compile(r"(?<!\d)(?:\+1[\s\-.]?)?\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4}(?!\d)"),
    ),
    (
        "macos_home_path",
        re.compile(r"/Users/[A-Za-z0-9._\-]+/"),
    ),
    (
        "linux_home_path",
        re.compile(r"/home/[A-Za-z0-9._\-]+/"),
    ),
    (
        "windows_home_path",
        re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._\-]+\\"),
    ),
    (
        "internal_corp_domain",
        re.compile(r"https?://[A-Za-z0-9.\-]+\.(?:corp|internal|intranet)\b", re.IGNORECASE),
    ),
]

SKIP_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".db", ".sqlite", ".pyc"}
SELF_PATH = Path(__file__).resolve()


@dataclass(frozen=True)
class LeakFinding:
    file_path: str
    line_number: int
    rule: str
    excerpt: str


def scan_text(text: str, file_path: str = "<memory>") -> list[LeakFinding]:
    """Scan raw text and return all anti-leakage violations."""
    findings: list[LeakFinding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if "leak-scan: ignore" in line:
            continue
        for rule_name, pattern in LEAK_RULES:
            match = pattern.search(line)
            if match:
                excerpt = line.strip()[:120]
                findings.append(
                    LeakFinding(
                        file_path=file_path,
                        line_number=line_no,
                        rule=rule_name,
                        excerpt=excerpt,
                    )
                )
    return findings


def scan_files(paths: Iterable[Path], repo_root: Path | None = None) -> list[LeakFinding]:
    """Scan a sequence of file paths on disk."""
    findings: list[LeakFinding] = []
    for path in paths:
        resolved = path.resolve()
        if resolved == SELF_PATH:
            continue
        if not resolved.is_file() or resolved.suffix.lower() in SKIP_EXTENSIONS:
            continue
        try:
            content = resolved.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        display = str(resolved.relative_to(repo_root.resolve())) if repo_root else str(path)
        findings.extend(scan_text(content, file_path=display))
    return findings


def list_repo_files(repo_root: Path) -> list[Path]:
    """Return tracked + untracked non-ignored files if in a git repo, else walk directory."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard"],
            check=True,
            capture_output=True,
            text=True,
        )
        return [repo_root / rel for rel in proc.stdout.splitlines() if rel.strip()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return [
            p
            for p in repo_root.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(repo_root).parts)
        ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan repository for accidental PII, secrets, or local path leaks.")
    parser.add_argument("paths", nargs="*", help="Optional files or directories to scan (default: repo root).")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    if args.paths:
        targets: list[Path] = []
        for raw in args.paths:
            p = Path(raw)
            if p.is_dir():
                targets.extend([f for f in p.rglob("*") if f.is_file()])
            else:
                targets.append(p)
        findings = scan_files(targets)
    else:
        findings = scan_files(list_repo_files(repo_root), repo_root=repo_root)

    if findings:
        print(f"LEAK SCAN FAILED: {len(findings)} finding(s):", file=sys.stderr)
        for f in findings:
            print(f"  - {f.file_path}:{f.line_number} [{f.rule}] {f.excerpt}", file=sys.stderr)
        return 1

    print("LEAK SCAN PASSED: 0 findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
