"""Suite 5: Golden Eval CI Regression, Counterfactual Pareto Lab, API Smoke & Bit-Identical Rollback Tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from agent_learning.api import WorkbenchRuntime, create_app
from agent_learning.evaluation import load_golden_queries

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_VAULT = REPO_ROOT / "demo_vault"
POLICY_FILE = REPO_ROOT / "config" / "rag_value_policy.yaml"
GOLDEN_FILE = REPO_ROOT / "demo_vault_eval" / "golden_queries.json"


def test_golden_eval_ci_regression_thresholds(tmp_path: Path) -> None:
    """CI regression gate: Regret Rate <= 5%, Stale-Fact Leakage <= 5%, Summary Echo Diversity >= 85%."""
    rt = WorkbenchRuntime(
        vault_path=DEMO_VAULT,
        sidecar_db_path=tmp_path / "sidecar" / "workbench.db",
        policy_path=POLICY_FILE,
        golden_eval_path=GOLDEN_FILE,
        provider_override="local",
        auto_bootstrap=True,
    )
    golden = load_golden_queries(GOLDEN_FILE)
    result = rt.evaluator.evaluate_golden_set(golden, top_k=5)
    m = result["metrics"]

    assert m["regret_rate"] <= 0.05, f"Regret Rate {m['regret_rate']} exceeded 5% gate: {result['regret_cases']}"
    assert m["stale_fact_leakage"] <= 0.05, f"Stale-Fact Leakage {m['stale_fact_leakage']} exceeded 5% gate"
    assert m["temporal_accuracy"] >= 0.95
    assert m["summary_echo_diversity"] >= 0.85
    assert m["gist_faithfulness"] >= 0.95
    assert m["value_density_uplift_pct"] > 0.0, f"Expected positive Value Density uplift vs naive, got {m}"
    for pq in result["per_query"]:
        assert len(set(pq["top_chunk_ids"])) == len(pq["top_chunk_ids"]), "Duplicate chunk_ids in retrieval!"

    pareto = rt.evaluator.run_pareto_sweep(golden)
    assert len(pareto["pareto_points"]) >= 5
    rt.store.close()


def test_bit_identical_audit_log_rollback(tmp_path: Path) -> None:
    """Verify full metabolism demotions can be rolled back bit-identically via audit_log."""
    rt = WorkbenchRuntime(
        vault_path=DEMO_VAULT,
        sidecar_db_path=tmp_path / "sidecar" / "workbench.db",
        policy_path=POLICY_FILE,
        provider_override="local",
        auto_bootstrap=False,
    )
    rt.metabolism.ingest_vault(rt.vault)

    # Snapshot exact chunk states before aggressive metabolism run
    before = {c.metadata.chunk_id: rt.store._snapshot_chunk_state(c) for c in rt.store.list_chunks()}

    aggressive = rt.policy.model_copy(deep=True)
    aggressive.metabolism.tier_thresholds.hot_min_retention = 0.82
    aggressive.metabolism.tier_thresholds.warm_gist_min_retention = 0.52
    aggressive.metabolism.tier_thresholds.cold_archive_min_retention = 0.30

    run_info = rt.metabolism.run_metabolism(
        policy=aggressive, dry_run=False, stage_cold_for_approval=False
    )
    assert run_info["transition_count"] > 0

    after_run = {c.metadata.chunk_id: rt.store._snapshot_chunk_state(c) for c in rt.store.list_chunks()}
    assert after_run != before

    # Execute bit-identical rollback
    rb = rt.store.rollback_run(run_info["run_id"])
    assert rb["restored_count"] == run_info["transition_count"]

    restored = {c.metadata.chunk_id: rt.store._snapshot_chunk_state(c) for c in rt.store.list_chunks()}
    for cid in rb["chunk_ids"]:
        assert restored[cid] == before[cid], f"Rollback mismatch for chunk {cid}"
    rt.store.close()


def test_fastapi_workbench_endpoints_smoke(tmp_path: Path) -> None:
    """Verify the FastAPI Workbench UI and all core REST modules respond cleanly."""
    app = create_app(
        vault_path=DEMO_VAULT,
        sidecar_db_path=tmp_path / "sidecar" / "api_test.db",
        policy_path=POLICY_FILE,
        golden_eval_path=GOLDEN_FILE,
        provider_override="local",
        auto_bootstrap=True,
    )
    client = TestClient(app)

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Agent Learning Workbench" in r_ui.text

    r_status = client.get("/api/status").json()
    assert r_status["read_only_vault"] is True
    assert r_status["chunk_count"] >= 20
    assert r_status["provider_status"]["intelligence_mode"] == "heuristic_offline"

    r_corpus = client.get("/api/corpus").json()
    assert r_corpus["count"] >= 20
    first_cid = r_corpus["chunks"][0]["chunk_id"]

    r_surp = client.get(f"/api/chunk/{first_cid}/surprisal").json()
    assert r_surp["computation_mode"] == "heuristic_offline"
    assert len(r_surp["spans"]) > 0

    r_clusters = client.get("/api/clusters?threshold=0.70").json()
    assert r_clusters["echo_clusters_count"] >= 1

    r_cmp = client.post(
        "/api/retrieve/compare",
        json={"query": "How does PathRAG flow pruning reduce context tokens?", "task_mode": "qa", "top_k": 5},
    ).json()
    assert 2 <= len(r_cmp["policy"]["items"]) <= 5
    assert r_cmp["policy"]["fusion_mode"] == "hybrid_rrf_matched"

    r_sup = client.get("/api/supersession").json()
    assert len(r_sup["edges"]) >= 3

    r_dream = client.post("/api/sleep-dream/run").json()
    assert r_dream["digest"]["computation_mode"] == "heuristic_offline"
    assert r_dream["staged_skill"]["status"] == "staged"

    app.state.runtime.store.close()
