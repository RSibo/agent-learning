"""Suite 6: Corpus-Relative Information Surprise Engine & Live Candidate Sandbox Tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from agent_learning.api import WorkbenchRuntime, create_app
from agent_learning.surprise import (
    SurpriseWeights,
    compute_corpus_surprise_profile,
    score_candidate_text_surprise,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_VAULT = REPO_ROOT / "demo_vault"
POLICY_FILE = REPO_ROOT / "config" / "rag_value_policy.yaml"
GOLDEN_FILE = REPO_ROOT / "demo_vault_eval" / "golden_queries.json"


def test_corpus_surprise_separates_unique_papers_from_derivative_echoes(tmp_path: Path) -> None:
    rt = WorkbenchRuntime(
        vault_path=DEMO_VAULT,
        sidecar_db_path=tmp_path / "sidecar" / "surprise.db",
        policy_path=POLICY_FILE,
        provider_override="local",
        auto_bootstrap=True,
    )
    chunks = rt.store.list_chunks()
    spec, vecs = rt.metabolism._select_clustering_vectors()
    profile = compute_corpus_surprise_profile(chunks, vecs, embedding_spec=spec)

    by_id = {item["chunk_id"]: item for item in profile["items"]}
    # Unique foundational/frontier papers must have much higher surprise than derivative blog echoes
    assert by_id["actr_spaced_activation_memory_2016"]["composite_surprise"] >= 0.75
    assert by_id["arxiv_2607_skill_kd_procedural_agents"]["composite_surprise"] >= 0.75
    assert by_id["quick_take_pathrag_graph_pruning"]["composite_surprise"] <= 0.38
    assert by_id["quick_take_pathrag_graph_pruning"]["admission_verdict"]["code"] == "redundant_echo"
    assert by_id["rehash_deterministic_freshness_rag_2026"]["admission_verdict"]["code"] == "redundant_echo"

    # Arrival timeline should be chronological with earliest note at maximum arrival surprise
    timeline = profile["arrival_timeline"]
    assert len(timeline) == len(chunks)
    assert timeline[0]["arrival_surprise"] == 1.0
    for prev, curr in zip(timeline, timeline[1:]):
        assert curr["published_at_epoch"] >= prev["published_at_epoch"]

    # Derivative echoes arriving after primary papers should have lower arrival surprise
    by_arr = {pt["chunk_id"]: pt for pt in timeline}
    assert by_arr["quick_take_pathrag_graph_pruning"]["arrival_surprise"] < by_arr["arxiv_2603_pathrag_flow_pruning"]["arrival_surprise"]
    rt.store.close()


def test_live_candidate_surprise_sandbox_is_readonly_and_discriminative(tmp_path: Path) -> None:
    rt = WorkbenchRuntime(
        vault_path=DEMO_VAULT,
        sidecar_db_path=tmp_path / "sidecar" / "cand.db",
        policy_path=POLICY_FILE,
        provider_override="local",
        auto_bootstrap=True,
    )
    chunks = rt.store.list_chunks()
    before_count = len(chunks)
    spec, vecs = rt.metabolism._select_clustering_vectors()

    novel = score_candidate_text_surprise(
        title="Sparse Autoencoder Feature Steering in Reasoning Models (2026)",
        text=(
            "Mechanistic interpretability via monosemantic sparse autoencoders (SAEs) with "
            "131,072 latents reveals causal steering circuits that reduce sycophancy by 47.3% "
            "on TruthfulQA without degrading GSM8K accuracy (94.8%)."
        ),
        chunks=chunks,
        vectors=vecs,
        embedder=rt.providers,
        embedding_spec=spec,
        weights=SurpriseWeights(semantic=0.40, kl_lexical=0.30, claim_delta=0.30),
    )
    echo = score_candidate_text_surprise(
        title="Yet Another Zero-RAG Mastery Pruning Summary Blog",
        text=(
            "External RAG corpora store millions of tokens of textbook explanations that modern "
            "large language models already encode in parametric weights. Zero-RAG uses a "
            "Mastery-Score >= 0.85 to achieve 41.2% active index reduction and +6.8% F1 gain "
            "on multi-hop QA benchmarks."
        ),
        chunks=chunks,
        vectors=vecs,
        embedder=rt.providers,
        embedding_spec=spec,
        weights=SurpriseWeights(semantic=0.40, kl_lexical=0.30, claim_delta=0.30),
    )

    assert novel["composite_surprise"] >= 0.75
    assert novel["excess_surprisal_bits"] > 1.0
    assert novel["admission_verdict"]["code"] == "admit_hot"
    assert "47.3%" in novel["novel_metrics"]

    assert echo["composite_surprise"] <= 0.35
    assert echo["admission_verdict"]["code"] == "redundant_echo"
    assert any("41.2%" in m for m in echo["redundant_metrics"])

    # Strictly read-only: candidate scoring must never insert into sidecar store
    assert len(rt.store.list_chunks()) == before_count
    rt.store.close()


def test_surprise_fastapi_endpoints(tmp_path: Path) -> None:
    app = create_app(
        vault_path=DEMO_VAULT,
        sidecar_db_path=tmp_path / "sidecar" / "api_surprise.db",
        policy_path=POLICY_FILE,
        golden_eval_path=GOLDEN_FILE,
        provider_override="local",
        auto_bootstrap=True,
    )
    client = TestClient(app)

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "tab-surprise" in r_ui.text

    r_prof = client.get("/api/surprise?w_semantic=0.4&w_lexical=0.3&w_claim=0.3")
    assert r_prof.status_code == 200
    data = r_prof.json()
    assert len(data["items"]) >= 20
    assert len(data["arrival_timeline"]) == len(data["items"])
    assert data["summary"]["redundant_count"] >= 3

    r_cand = client.post(
        "/api/surprise/candidate",
        json={
            "title": "Test Novel Circuit Paper",
            "text": "Superposition geometry in multimodal transformers reveals 88.4% sparse monosemanticity across 64k latents.",
        },
    )
    assert r_cand.status_code == 200
    cand = r_cand.json()["candidate"]
    assert cand["composite_surprise"] > 0.65
    assert cand["computation_mode"] == "heuristic_offline"
    app.state.runtime.store.close()
