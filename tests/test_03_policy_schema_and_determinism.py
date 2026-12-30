"""Suite 3: Policy Schema Validation, Determinism, Citation-Only ACT-R & Provider Invariants."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from agent_learning.config import default_policy, load_policy, policy_to_yaml
from agent_learning.metabolism import compute_genre_decay
from agent_learning.models import EmbeddingSpec
from agent_learning.providers.base import ProviderTransientError
from agent_learning.providers.factory import ProviderSuite
from agent_learning.providers.gemini import GeminiEmbeddingProvider, GeminiIntelligenceProvider
from agent_learning.providers.local_zero_key import (
    HashedNgramTfIdfEmbedder,
    HeuristicIntelligenceProvider,
)
from agent_learning.retrieval import RetrievalEngine, compute_safe_cosine
from agent_learning.store import EmbeddingSpaceMismatchError, SidecarStore
from agent_learning.vault import ReadOnlyObsidianVault

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_FILE = REPO_ROOT / "config" / "rag_value_policy.yaml"
DEMO_VAULT = REPO_ROOT / "demo_vault"


def test_policy_yaml_validation_and_invariants() -> None:
    policy = load_policy(POLICY_FILE)
    assert policy.policy_version == "1.0.0"

    # Weights must sum to 1.0 ± 0.001
    bad_dict = policy.model_dump(mode="json")
    bad_dict["task_profiles"]["qa"]["weights"]["relevance"] = 0.90
    with pytest.raises(ValidationError):
        policy.model_validate(bad_dict)

    # Monotonic tier thresholds required
    bad_thresh = policy.model_dump(mode="json")
    bad_thresh["metabolism"]["tier_thresholds"]["hot_min_retention"] = 0.20
    bad_thresh["metabolism"]["tier_thresholds"]["warm_gist_min_retention"] = 0.50
    with pytest.raises(ValidationError):
        policy.model_validate(bad_thresh)

    # Deterministic YAML round-trip
    yaml_1 = policy_to_yaml(policy)
    yaml_2 = policy_to_yaml(default_policy())
    assert yaml_1 == yaml_2


def test_decay_floors_and_citation_only_actr_reinforcement(tmp_path: Path) -> None:
    policy = load_policy(POLICY_FILE)
    # Foundational paper must never decay below floor=0.45 even after 50 years
    foundational_floor = compute_genre_decay(365 * 50, policy.source_priors["foundational_paper"])
    assert foundational_floor == pytest.approx(0.45)
    # News blog decays much faster than foundational paper at 1 year
    assert compute_genre_decay(365, policy.source_priors["news_commentary_blog"]) < compute_genre_decay(
        365, policy.source_priors["foundational_paper"]
    )

    # Raw retrieval events MUST NOT increase utility_ema; only citation events do!
    store = SidecarStore(tmp_path / "sidecar.db")
    vault = ReadOnlyObsidianVault(DEMO_VAULT)
    providers = ProviderSuite(HashedNgramTfIdfEmbedder(), HeuristicIntelligenceProvider())
    from agent_learning.metabolism import MetabolismEngine

    metab = MetabolismEngine(store, providers, policy)
    metab.ingest_vault(vault)

    target = store.list_chunks()[0]
    cid = target.metadata.chunk_id
    initial_ema = target.metadata.utility_ema
    assert initial_ema == pytest.approx(0.50)

    # Log 10 raw retrieval hits -> utility_ema must stay completely unchanged
    for _ in range(10):
        store.log_retrieval_event(cid, "test query", "qa", was_cited=False)
    assert store.get_chunk(cid).metadata.utility_ema == pytest.approx(initial_ema)

    # Log 1 verified citation -> utility_ema increases cleanly via EMA
    updated_ema = store.log_citation_event(cid, "test query", "qa", utility_weight=1.0, ema_alpha=0.20)
    assert updated_ema == pytest.approx(0.60)
    assert store.get_chunk(cid).citation_count == 1
    store.close()


def test_gemini_adapter_single_item_concurrent_fanout_mrl_l2_and_task_types() -> None:
    """Verify Gemini adapter issues single-item `contents: str` RPCs, L2 normalizes, and sets task_type."""
    recorded_calls: list[dict[str, Any]] = []

    class FakeModels:
        def embed_content(self, *, model: str, contents: Any, config: Any) -> Any:
            # CRITICAL INVARIANT: contents MUST be a single string, never a list that fuses vectors!
            assert isinstance(contents, str), f"Expected str contents, got {type(contents)}"
            recorded_calls.append({"model": model, "contents": contents, "config": config})
            dims = (
                config.output_dimensionality
                if hasattr(config, "output_dimensionality")
                else config["output_dimensionality"]
            )
            # Return an UN-normalized raw vector to prove adapter performs explicit L2 normalization
            raw = [3.0 if (i % 2 == 0) else 4.0 for i in range(dims)]
            return SimpleNamespace(embeddings=[SimpleNamespace(values=raw)])

    fake_client = SimpleNamespace(models=FakeModels())
    adapter = GeminiEmbeddingProvider(
        model="gemini-embedding-2",
        dims=768,
        max_concurrency=4,
        client=fake_client,
    )

    doc_res = adapter.embed_documents({"c1": "First paper chunk", "c2": "Second paper chunk", "c3": "Third chunk"})
    assert doc_res.spec == EmbeddingSpec("gemini", "gemini-embedding-2", 768)
    assert doc_res.mode == "llm"
    assert len(recorded_calls) == 3
    for call in recorded_calls:
        assert call["model"] == "gemini-embedding-2"
        cfg = call["config"]
        task_t = cfg.task_type if hasattr(cfg, "task_type") else cfg["task_type"]
        out_dims = cfg.output_dimensionality if hasattr(cfg, "output_dimensionality") else cfg["output_dimensionality"]
        assert task_t == "RETRIEVAL_DOCUMENT"
        assert out_dims == 768

    for vec in doc_res.vectors.values():
        assert vec.shape == (768,)
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)

    q_res = adapter.embed_query("How does Memory as Metabolism work?")
    assert q_res.vector.shape == (768,)
    assert float(np.linalg.norm(q_res.vector)) == pytest.approx(1.0, abs=1e-5)
    q_cfg = recorded_calls[-1]["config"]
    q_task = q_cfg.task_type if hasattr(q_cfg, "task_type") else q_cfg["task_type"]
    assert q_task == "RETRIEVAL_QUERY"


def test_invariant_1_no_cross_space_cosine_mixing_and_rrf_fallback(tmp_path: Path) -> None:
    """Invariant #1: never mix raw cosine scores across (provider, model, dims) spaces."""
    spec_local = EmbeddingSpec("local_zero_key", "hashed-ngram-tfidf-v1", 384)
    spec_gemini_768 = EmbeddingSpec("gemini", "gemini-embedding-2", 768)
    spec_gemini_1536 = EmbeddingSpec("gemini", "gemini-embedding-2", 1536)

    v1 = np.ones(384, dtype=np.float32) / np.sqrt(384)
    v2 = np.ones(768, dtype=np.float32) / np.sqrt(768)
    with pytest.raises(EmbeddingSpaceMismatchError):
        compute_safe_cosine(v1, spec_local, v2, spec_gemini_768)
    with pytest.raises(EmbeddingSpaceMismatchError):
        compute_safe_cosine(v2, spec_gemini_768, np.ones(1536, dtype=np.float32), spec_gemini_1536)

    # Index store with local_zero_key, then query using a different (gemini, gemini-embedding-2, 768) provider:
    # Retrieval MUST NOT mix raw cosines and MUST flag embedding_space_mismatch + reindex_recommended!
    policy = load_policy(POLICY_FILE)
    store = SidecarStore(tmp_path / "sidecar.db")
    vault = ReadOnlyObsidianVault(DEMO_VAULT)
    local_suite = ProviderSuite(HashedNgramTfIdfEmbedder(), HeuristicIntelligenceProvider())
    from agent_learning.metabolism import MetabolismEngine

    MetabolismEngine(store, local_suite, policy).ingest_vault(vault)

    class FakeGeminiModels:
        def embed_content(self, *, model: str, contents: str, config: Any) -> Any:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768)])

    switched_suite = ProviderSuite(
        embedder=GeminiEmbeddingProvider(model="gemini-embedding-2", dims=768, client=SimpleNamespace(models=FakeGeminiModels())),
        intelligence=HeuristicIntelligenceProvider(),
    )
    retriever = RetrievalEngine(store, switched_suite, policy)
    res = retriever.retrieve("Zero-RAG Mastery-Score pruning", task_mode="qa", top_k=5)
    assert res.embedding_space_mismatch is True
    assert res.reindex_recommended is True
    assert res.fusion_mode == "bm25_rrf_space_isolated"
    assert len(res.items) > 0
    store.close()


def test_invariant_2_explicit_fallback_badge_on_transient_api_failure() -> None:
    """Invariant #2: transient API failures NEVER silently pretend to be LLM outputs."""

    class FailingModels:
        def embed_content(self, **kwargs: Any) -> Any:
            raise RuntimeError("503 Service Unavailable (simulated transient outage)")

        def generate_content(self, **kwargs: Any) -> Any:
            raise RuntimeError("429 Resource Exhausted (simulated quota burst)")

    failing_client = SimpleNamespace(models=FailingModels())
    suite = ProviderSuite(
        embedder=GeminiEmbeddingProvider(model="gemini-embedding-2", dims=768, client=failing_client),
        intelligence=GeminiIntelligenceProvider(model="gemini-2.5-flash", client=failing_client),
        allow_offline_fallback=True,
    )

    nov = suite.score_novelty_and_density("Test Paper", "Reports +9.1% faithfulness improvement.")
    assert nov.mode == "fallback_offline"
    assert nov.fallback_reason and "429 Resource Exhausted" in nov.fallback_reason

    emb = suite.embed_documents({"c1": "Test Paper"})
    assert emb.mode == "fallback_offline"
    # Critically, fallback vectors are tagged with fallback's OWN spec, NOT Gemini's!
    assert emb.spec.provider == "local_zero_key"
    assert emb.fallback_reason and "503 Service Unavailable" in emb.fallback_reason

    # When allow_offline_fallback=False, transient errors must raise loudly
    strict_suite = ProviderSuite(
        embedder=GeminiEmbeddingProvider(model="gemini-embedding-2", dims=768, client=failing_client),
        intelligence=GeminiIntelligenceProvider(model="gemini-2.5-flash", client=failing_client),
        allow_offline_fallback=False,
    )
    with pytest.raises(ProviderTransientError):
        strict_suite.score_novelty_and_density("Test", "Passage")
