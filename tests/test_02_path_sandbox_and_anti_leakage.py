"""Suite 2: Path Sandboxing, Symlink Escape Rejection & Anti-Leakage Scanner Tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from agent_learning.vault import ReadOnlyObsidianVault, VaultSecurityError

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import leak_scan  # noqa: E402


def test_path_sandbox_rejects_traversal_symlinks_dotfiles_and_bad_extensions(tmp_path: Path) -> None:
    vault_dir = tmp_path / "obsidian_vault"
    outside_dir = tmp_path / "outside_secrets"
    vault_dir.mkdir()
    outside_dir.mkdir()

    # Valid public markdown + txt files
    (vault_dir / "public_note.md").write_text("# Public Paper\nValid content.\n", encoding="utf-8")
    (vault_dir / "notes.txt").write_text("Plain text research note.\n", encoding="utf-8")

    # Hidden dotfiles / .obsidian config directory
    (vault_dir / ".obsidian").mkdir()
    (vault_dir / ".obsidian" / "workspace.md").write_text("hidden config", encoding="utf-8")
    (vault_dir / ".env").write_text("SECRET=123", encoding="utf-8")

    # Disallowed extensions
    (vault_dir / "private_export.json").write_text('{"a": 1}', encoding="utf-8")
    (vault_dir / "mail_dump.eml").write_text("From: test", encoding="utf-8")
    (vault_dir / "script.py").write_text("print('hi')", encoding="utf-8")

    # Symlink escaping outside OBSIDIAN_VAULT_PATH
    outside_secret = outside_dir / "secret.md"
    outside_secret.write_text("# Secret Outside Vault", encoding="utf-8")
    escape_link = vault_dir / "symlink_escape.md"
    os.symlink(outside_secret, escape_link)

    # Symlink directory escaping outside vault
    escape_dir_link = vault_dir / "linked_outside"
    os.symlink(outside_dir, escape_dir_link)

    vault = ReadOnlyObsidianVault(vault_dir)
    discovered = vault.iter_allowed_relative_paths()
    assert discovered == ["notes.txt", "public_note.md"]

    # Explicit validation checks must fail closed with VaultSecurityError
    with pytest.raises(VaultSecurityError):
        vault.validate_and_resolve("../outside_secrets/secret.md")
    with pytest.raises(VaultSecurityError):
        vault.validate_and_resolve("symlink_escape.md")
    with pytest.raises(VaultSecurityError):
        vault.validate_and_resolve(".obsidian/workspace.md")
    with pytest.raises(VaultSecurityError):
        vault.validate_and_resolve(".env")
    with pytest.raises(VaultSecurityError):
        vault.validate_and_resolve("private_export.json")
    with pytest.raises(VaultSecurityError):
        vault.validate_and_resolve("mail_dump.eml")


def test_allowed_subfolder_enforces_strict_boundary(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    (vault_dir / "public_articles").mkdir(parents=True)
    (vault_dir / "personal_journal").mkdir(parents=True)
    (vault_dir / "public_articles" / "arxiv_paper.md").write_text("# Paper", encoding="utf-8")
    (vault_dir / "personal_journal" / "diary.md").write_text("# Diary", encoding="utf-8")

    vault = ReadOnlyObsidianVault(vault_dir, allowed_subfolder="public_articles")
    assert vault.iter_allowed_relative_paths() == ["arxiv_paper.md"]
    with pytest.raises(VaultSecurityError):
        vault.validate_and_resolve("../personal_journal/diary.md")


def test_leak_scanner_catches_synthetic_leaks_and_passes_on_real_repo() -> None:
    # Build synthetic forbidden strings dynamically so this test file stays 100% leak-clean
    bad_samples = "\n".join(
        [
            "key=" + "AIza" + "0" * 35,
            "contact=" + "alice.researcher" + "@" + "privatecorp.io",
            "phone=" + "415" + "-555-" + "0199",
            "mac_path=" + "/" + "Users" + "/developer/vault",
            "win_path=" + "C:\\" + "Users" + "\\developer\\vault",
            "corp=" + "https://wiki.acme." + "corp/docs",
        ]
    )
    findings = leak_scan.scan_text(bad_samples, file_path="<synthetic-bad>")
    rules_hit = {f.rule for f in findings}
    assert "secret_api_key" in rules_hit
    assert "email_address" in rules_hit
    assert "phone_number" in rules_hit
    assert "macos_home_path" in rules_hit
    assert "windows_home_path" in rules_hit
    assert "internal_corp_domain" in rules_hit

    # Real repository must have ZERO findings
    repo_findings = leak_scan.scan_files(leak_scan.list_repo_files(REPO_ROOT), repo_root=REPO_ROOT)
    assert repo_findings == [], f"Unexpected anti-leakage findings in repository: {repo_findings}"
