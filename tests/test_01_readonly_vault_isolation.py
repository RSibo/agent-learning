"""Suite 1: Strict Read-Only Obsidian Vault Isolation Tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agent_learning.api import WorkbenchRuntime
from agent_learning.vault import ReadOnlyObsidianVault, VaultReadOnlyError, VaultSecurityError

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_VAULT = REPO_ROOT / "demo_vault"
POLICY_FILE = REPO_ROOT / "config" / "rag_value_policy.yaml"
GOLDEN_FILE = REPO_ROOT / "demo_vault_eval" / "golden_queries.json"


def test_vault_fail_closed_mutation_guards(tmp_path: Path) -> None:
    vault_copy = tmp_path / "vault"
    shutil.copytree(DEMO_VAULT, vault_copy)
    vault = ReadOnlyObsidianVault(vault_copy)

    with pytest.raises(VaultReadOnlyError):
        vault.write_text("papers/test.md", "should fail")
    with pytest.raises(VaultReadOnlyError):
        vault.delete_file("papers/test.md")
    with pytest.raises(VaultReadOnlyError):
        vault.rename_file("a.md", "b.md")


def test_sidecar_cannot_live_inside_vault(tmp_path: Path) -> None:
    vault_copy = tmp_path / "vault"
    shutil.copytree(DEMO_VAULT, vault_copy)
    illegal_db = vault_copy / "sidecar.db"

    with pytest.raises(VaultSecurityError):
        WorkbenchRuntime(
            vault_path=vault_copy,
            sidecar_db_path=illegal_db,
            policy_path=POLICY_FILE,
            provider_override="local",
        )


def test_zero_sha256_vault_changes_after_full_pipeline(tmp_path: Path) -> None:
    vault_copy = tmp_path / "vault"
    shutil.copytree(DEMO_VAULT, vault_copy)
    vault = ReadOnlyObsidianVault(vault_copy)
    before_manifest = vault.compute_vault_manifest_sha256()
    assert len(before_manifest) >= 20

    rt = WorkbenchRuntime(
        vault_path=vault_copy,
        sidecar_db_path=tmp_path / "sidecar" / "workbench.db",
        policy_path=POLICY_FILE,
        golden_eval_path=GOLDEN_FILE,
        provider_override="local",
        auto_bootstrap=True,
    )
    # Run additional metabolism, sleep/dream, retrieval, and golden eval passes
    rt.metabolism.run_metabolism(dry_run=False, stage_cold_for_approval=False)
    rt.metabolism.run_sleep_dream_cycle(max_dreams=3)
    rt.retriever.retrieve("How does Zero-RAG prune passages?", task_mode="qa", log_telemetry=True)
    rt.store.close()

    after_manifest = vault.compute_vault_manifest_sha256()
    assert after_manifest == before_manifest, "Vault files must have 0 SHA-256 checksum mutations!"
