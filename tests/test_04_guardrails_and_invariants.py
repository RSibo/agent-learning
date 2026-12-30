"""Suite 4: Guardrail & Invariant Tests (Sleeping Beauties, Cold-Start Exploration, Echo Collapse, Gist Faithfulness)."""

from __future__ import annotations

from pathlib import Path

from agent_learning.config import load_policy
from agent_learning.metabolism import MetabolismEngine, compute_gist_faithfulness
from agent_learning.models import TIER_ORDER
from agent_learning.providers.factory import ProviderSuite
from agent_learning.providers.local_zero_key import (
    HashedNgramTfIdfEmbedder,
    HeuristicIntelligenceProvider,
)
from agent_learning.retrieval import RetrievalEngine
from agent_learning.store import SidecarStore
from agent_learning.vault import ReadOnlyObsidianVault

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_VAULT = REPO_ROOT / "demo_vault"
POLICY_FILE = REPO_ROOT / "config" / "rag_value_policy.yaml"


def test_sleeping_beauty_guardrail_protects_rare_foundational_papers(tmp_path: Path) -> None:
    policy = load_policy(POLICY_FILE)
    # Push thresholds very high to stress-test Sleeping Beauty guardrail even when utility is 0
    policy.metabolism.tier_thresholds.hot_min_retention = 0.90
    policy.metabolism.tier_thresholds.warm_gist_min_retention = 0.78
    policy.metabolism.tier_thresholds.cold_archive_min_retention = 0.65

    store = SidecarStore(tmp_path / "sidecar.db")
    providers = ProviderSuite(HashedNgramTfIdfEmbedder(), HeuristicIntelligenceProvider())
    metab = MetabolismEngine(store, providers, policy)
    metab.ingest_vault(ReadOnlyObsidianVault(DEMO_VAULT))

    # Simulate zero utility (never cited, old ingest) on foundational sleeping-beauty papers
    for chunk in store.list_chunks():
        if chunk.metadata.source_genre == "foundational_paper":
            chunk.metadata.utility_ema = 0.05
            chunk.ingested_at_epoch = chunk.metadata.published_at_epoch
            store.upsert_chunk(chunk)

    metab.run_metabolism(policy=policy, dry_run=False, stage_cold_for_approval=False)

    sb_cfg = policy.metabolism.sleeping_beauty_guardrail
    protected_found = 0
    for chunk in store.list_chunks():
        if (
            chunk.metadata.authority_score >= sb_cfg.min_authority
            and chunk.metadata.parametric_novelty >= sb_cfg.min_novelty
        ):
            assert TIER_ORDER[chunk.metadata.memory_tier] >= TIER_ORDER[sb_cfg.protected_min_tier], (
                f"Sleeping Beauty {chunk.metadata.chunk_id} dropped to {chunk.metadata.memory_tier}!"
            )
            protected_found += 1
    assert protected_found >= 3
    store.close()


def test_echo_cluster_elects_primary_paper_as_canonical_anchor(tmp_path: Path) -> None:
    policy = load_policy(POLICY_FILE)
    # Threshold 0.70 cleanly groups Zero-RAG primary paper with its two derivative recap blogs
    policy.metabolism.echo_cluster_cosine_threshold = 0.70

    store = SidecarStore(tmp_path / "sidecar.db")
    providers = ProviderSuite(HashedNgramTfIdfEmbedder(), HeuristicIntelligenceProvider())
    metab = MetabolismEngine(store, providers, policy)
    metab.ingest_vault(ReadOnlyObsidianVault(DEMO_VAULT))
    res = metab.run_metabolism(policy=policy, dry_run=False, stage_cold_for_approval=True)

    multi_clusters = [c for c in res["clusters"] if c["size"] > 1]
    assert len(multi_clusters) >= 2, "Expected echo clusters grouping arXiv papers with derivative recap blogs"

    zero_rag_cluster = next(
        (c for c in multi_clusters if "zero_rag" in c["anchor"]["chunk_id"]),
        None,
    )
    assert zero_rag_cluster is not None
    assert zero_rag_cluster["anchor"]["source_genre"] == "empirical_paper"
    assert all(d["source_genre"] == "news_commentary_blog" for d in zero_rag_cluster["derivatives"])
    store.close()


def test_cold_start_prior_and_exploration_slot_surfaces_untested_docs(tmp_path: Path) -> None:
    policy = load_policy(POLICY_FILE)
    store = SidecarStore(tmp_path / "sidecar.db")
    providers = ProviderSuite(HashedNgramTfIdfEmbedder(), HeuristicIntelligenceProvider())
    metab = MetabolismEngine(store, providers, policy)
    metab.ingest_vault(ReadOnlyObsidianVault(DEMO_VAULT))
    metab.run_metabolism(policy=policy, dry_run=False, stage_cold_for_approval=True)

    # All newly ingested chunks must start with cold-start optimistic prior utility_ema = 0.50
    for c in store.list_chunks():
        assert c.metadata.utility_ema == 0.50

    retriever = RetrievalEngine(store, providers, policy)
    res = retriever.retrieve(
        "memory consolidation forgetting and agent retrieval",
        task_mode="research_summary",
        top_k=5,
        force_exploration=True,
    )
    assert any(item.exploration_slot for item in res.items), "Expected an exploration slot for untested novel docs"
    store.close()


def test_gist_faithfulness_gate_enforces_numeric_grounding() -> None:
    source = "Pruning achieves a 41.2% active index reduction and +6.8% F1 improvement across 6 benchmarks."
    faithful_gist = "Thesis: Mastery pruning cuts index by 41.2% and lifts F1 by +6.8%."
    hallucinated_gist = "Thesis: Mastery pruning cuts index by 99.9% and lifts F1 by +42.0%."

    assert compute_gist_faithfulness(source, faithful_gist) >= 0.95
    assert compute_gist_faithfulness(source, hallucinated_gist) < 0.50
