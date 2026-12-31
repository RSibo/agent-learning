"""FastAPI backend serving the 8-module Agent Learning Workbench UI and REST API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import (
    ValuePolicy,
    default_policy,
    diff_policies,
    load_policy,
    policy_to_yaml,
    save_policy,
)
from .evaluation import EvaluationEngine, load_golden_queries
from .metabolism import MetabolismEngine, detect_echo_clusters, simulate_decay_curve_points
from .models import MemoryTier, SkillStatus, TaskMode
from .providers.factory import ProviderSuite, create_provider_suite
from .retrieval import RetrievalEngine
from .store import SidecarStore
from .surprise import (
    SurpriseWeights,
    compute_corpus_surprise_profile,
    score_candidate_text_surprise,
)
from .vault import ReadOnlyObsidianVault, sanitize_vault_display_name

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RetrieveCompareRequest(BaseModel):
    query: str = Field(..., min_length=2)
    task_mode: TaskMode = "qa"
    top_k: int = Field(5, ge=1, le=15)
    policy_override: Optional[dict[str, Any]] = None


class MetabolismRunRequest(BaseModel):
    dry_run: bool = False
    stage_cold_for_approval: bool = True
    policy_override: Optional[dict[str, Any]] = None


class PolicyDiffRequest(BaseModel):
    candidate_policy: dict[str, Any]


class CitationLogRequest(BaseModel):
    chunk_id: str
    query: str = "manual_workbench_upvote"
    task_mode: TaskMode = "qa"
    utility_weight: float = Field(1.0, ge=0.0, le=1.0)


class EdgeVerifyRequest(BaseModel):
    edge_id: str
    verified: bool


class RestoreChunkRequest(BaseModel):
    chunk_id: str
    target_tier: MemoryTier = "hot"


class RollbackRequest(BaseModel):
    run_id: str


class ApproveTransitionRequest(BaseModel):
    audit_id: str
    approver: str = "human"


class SkillStatusRequest(BaseModel):
    skill_id: str
    status: SkillStatus


class DecayCurveRequest(BaseModel):
    horizon_days: int = Field(1825, ge=90, le=7300)
    citation_days: list[float] = Field(default_factory=list)
    policy_override: Optional[dict[str, Any]] = None


class CandidateSurpriseRequest(BaseModel):
    title: str = Field(..., min_length=2)
    text: str = Field(..., min_length=10)
    w_semantic: float = Field(0.40, ge=0.0, le=1.0)
    w_lexical: float = Field(0.30, ge=0.0, le=1.0)
    w_claim: float = Field(0.30, ge=0.0, le=1.0)


class WorkbenchRuntime:
    """Holds live read-only vault, sidecar store, provider suite, and engines."""

    def __init__(
        self,
        vault_path: str | Path,
        sidecar_db_path: str | Path,
        policy_path: str | Path,
        golden_eval_path: str | Path | None = None,
        allowed_subfolder: str | None = None,
        provider_override: str | None = None,
        auto_bootstrap: bool = True,
    ) -> None:
        self.vault_path = Path(vault_path)
        self.policy_path = Path(policy_path)
        self.golden_eval_path = Path(golden_eval_path) if golden_eval_path else None
        self.vault = ReadOnlyObsidianVault(self.vault_path, allowed_subfolder=allowed_subfolder)
        self.policy = load_policy(self.policy_path) if self.policy_path.exists() else default_policy()
        self.store = SidecarStore(sidecar_db_path, vault_path=self.vault_path)
        self.providers: ProviderSuite = create_provider_suite(provider_override=provider_override)
        self.metabolism = MetabolismEngine(self.store, self.providers, self.policy)
        self.retriever = RetrievalEngine(self.store, self.providers, self.policy)
        self.evaluator = EvaluationEngine(self.store, self.retriever)

        if auto_bootstrap and not self.store.list_chunks():
            self.bootstrap()

    def bootstrap(self) -> dict[str, Any]:
        ingest_info = self.metabolism.ingest_vault(self.vault, clear_existing=False)
        metab_info = self.metabolism.run_metabolism(
            policy=self.policy, dry_run=False, stage_cold_for_approval=True
        )
        # Ensure at least one initial Sleep/Dream digest + staged skill card exists for exploration
        if not self.store.list_sleep_digests(limit=1):
            self.metabolism.run_sleep_dream_cycle(max_dreams=3)
        return {"ingest": ingest_info, "metabolism": metab_info}

    def resolve_policy(self, override: Optional[dict[str, Any]]) -> ValuePolicy:
        if override is None:
            return self.policy
        return ValuePolicy.model_validate(override)


def create_app(
    vault_path: str | Path | None = None,
    sidecar_db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    golden_eval_path: str | Path | None = None,
    allowed_subfolder: str | None = None,
    provider_override: str | None = None,
    auto_bootstrap: bool = True,
) -> FastAPI:
    repo_root = Path(__file__).resolve().parent.parent.parent
    v_path = Path(vault_path or os.getenv("OBSIDIAN_VAULT_PATH", str(repo_root / "demo_vault")))
    s_path = Path(sidecar_db_path or os.getenv("SIDECAR_DB_PATH", str(repo_root / "sidecar" / "workbench.db")))
    p_path = Path(policy_path or os.getenv("POLICY_PATH", str(repo_root / "config" / "rag_value_policy.yaml")))
    g_path = Path(
        golden_eval_path
        or os.getenv("GOLDEN_EVAL_PATH", str(repo_root / "demo_vault_eval" / "golden_queries.json"))
    )
    sub = allowed_subfolder if allowed_subfolder is not None else (os.getenv("OBSIDIAN_ALLOWED_SUBFOLDER") or None)

    runtime = WorkbenchRuntime(
        vault_path=v_path,
        sidecar_db_path=s_path,
        policy_path=p_path,
        golden_eval_path=g_path if g_path.exists() else None,
        allowed_subfolder=sub,
        provider_override=provider_override,
        auto_bootstrap=auto_bootstrap,
    )

    app = FastAPI(
        title="Agent Learning Workbench",
        version="0.1.0",
        description="Value-driven knowledge forgetting, memory metabolism, and EVoI retrieval workbench.",
    )
    app.state.runtime = runtime

    @app.get("/", response_class=HTMLResponse)
    def serve_workbench_ui() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if not html_file.exists():
            raise HTTPException(status_code=500, detail="Workbench UI static/index.html not found.")
        return HTMLResponse(content=html_file.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        chunks = runtime.store.list_chunks()
        indexed_specs = runtime.store.list_indexed_embedding_specs()
        active_spec = runtime.providers.active_embedding_spec.to_dict()
        matched_count = next(
            (
                s["vector_count"]
                for s in indexed_specs
                if s["provider"] == active_spec["provider"]
                and s["model"] == active_spec["model"]
                and s["dims"] == active_spec["dims"]
            ),
            0,
        )
        reindex_required = len(chunks) > 0 and matched_count < len(chunks)
        tier_counts = {"hot": 0, "warm_gist": 0, "cold": 0, "tombstone": 0}
        raw_tokens = 0
        eff_tokens = 0
        sb_protected = 0
        for c in chunks:
            t = c.metadata.memory_tier
            tier_counts[t] = tier_counts.get(t, 0) + 1
            raw_tokens += c.metadata.token_count
            if t == "hot":
                eff_tokens += c.metadata.token_count
            elif t == "warm_gist":
                eff_tokens += max(30, int(round(len((c.metadata.gist_text or "").split()) * 1.32)))
            elif t == "cold":
                eff_tokens += 45
            if c.sleeping_beauty_protected:
                sb_protected += 1

        return {
            "vault_label": sanitize_vault_display_name(runtime.vault_path),
            "read_only_vault": True,
            "chunk_count": len(chunks),
            "tier_counts": tier_counts,
            "raw_tokens": raw_tokens,
            "effective_tokens": eff_tokens,
            "token_savings_pct": round((1.0 - eff_tokens / max(1, raw_tokens)) * 100.0, 1),
            "sleeping_beauty_protected_count": sb_protected,
            "provider_status": runtime.providers.status_dict(),
            "indexed_embedding_specs": indexed_specs,
            "reindex_required": reindex_required,
            "rollback_rate": runtime.store.get_rollback_rate(),
            "retrieval_stats": runtime.store.get_retrieval_stats(),
            "pending_approvals": len(runtime.store.list_audit_log(status="pending_approval")),
        }

    @app.get("/api/policy")
    def get_policy() -> dict[str, Any]:
        return {
            "policy": runtime.policy.model_dump(mode="json"),
            "yaml": policy_to_yaml(runtime.policy),
        }

    @app.post("/api/policy/diff")
    def compute_policy_diff(req: PolicyDiffRequest) -> dict[str, Any]:
        try:
            cand = ValuePolicy.model_validate(req.candidate_policy)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return diff_policies(runtime.policy, cand)

    @app.post("/api/policy/save")
    def apply_and_save_policy(req: PolicyDiffRequest) -> dict[str, Any]:
        try:
            cand = ValuePolicy.model_validate(req.candidate_policy)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        runtime.policy = cand
        runtime.metabolism.policy = cand
        runtime.retriever.policy = cand
        save_policy(cand, runtime.policy_path)
        return {"saved": True, "yaml": policy_to_yaml(cand)}

    @app.get("/api/corpus")
    def list_corpus() -> dict[str, Any]:
        chunks = runtime.store.list_chunks()
        items = []
        for c in chunks:
            d = c.to_dict()
            # Compute intrinsic value Y-axis for Value Landscape Quadrant
            d["intrinsic_value"] = round(
                0.45 * c.metadata.parametric_novelty
                + 0.35 * c.metadata.authority_score
                + 0.20 * c.metadata.info_density,
                4,
            )
            items.append(d)
        return {"chunks": items, "count": len(items)}

    @app.post("/api/decay-curve")
    def get_decay_curves(req: DecayCurveRequest) -> dict[str, Any]:
        pol = runtime.resolve_policy(req.policy_override)
        curves: dict[str, Any] = {}
        for genre, prior in pol.source_priors.items():
            curves[genre] = {
                "prior": prior.model_dump(mode="json"),
                "points": simulate_decay_curve_points(
                    prior=prior,
                    horizon_days=req.horizon_days,
                    steps=48,
                    citation_days=req.citation_days,
                ),
            }
        return {"curves": curves, "citation_days": req.citation_days}

    @app.get("/api/clusters")
    def get_echo_clusters(threshold: Optional[float] = None) -> dict[str, Any]:
        tau = threshold if threshold is not None else runtime.policy.metabolism.echo_cluster_cosine_threshold
        chunks = runtime.store.list_chunks()
        spec, vecs = runtime.metabolism._select_clustering_vectors()
        _, clusters = detect_echo_clusters(chunks, vecs, cosine_threshold=float(tau))
        multi = [c for c in clusters if c["size"] > 1]
        return {
            "threshold": tau,
            "embedding_spec": spec.to_dict() if spec else None,
            "total_clusters": len(clusters),
            "echo_clusters_count": len(multi),
            "savable_tokens": sum(c["redundant_tokens_savable"] for c in multi),
            "clusters": clusters,
        }

    @app.get("/api/chunk/{chunk_id}/surprisal")
    def get_chunk_surprisal(chunk_id: str) -> dict[str, Any]:
        chunk = runtime.store.get_chunk(chunk_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail=f"Chunk not found: {chunk_id}")
        assessment = runtime.providers.score_novelty_and_density(chunk.title, chunk.content)
        return {
            "chunk_id": chunk_id,
            "title": chunk.title,
            "token_count": chunk.metadata.token_count,
            "parametric_novelty": assessment.parametric_novelty,
            "mastery_score": round(1.0 - assessment.parametric_novelty, 4),
            "info_density": assessment.info_density,
            "spans": assessment.spans,
            "computation_mode": assessment.mode,
            "provider": assessment.provider,
            "model": assessment.model,
            "fallback_reason": assessment.fallback_reason,
            "gist_text": chunk.metadata.gist_text,
            "gist_mode": chunk.gist_mode,
            "gist_faithfulness": chunk.gist_faithfulness,
        }

    @app.post("/api/retrieve/compare")
    def compare_retrieval(req: RetrieveCompareRequest) -> dict[str, Any]:
        pol = runtime.resolve_policy(req.policy_override)
        naive_res = runtime.retriever.retrieve_naive(
            query=req.query, top_k=req.top_k, task_mode=req.task_mode
        )
        policy_res = runtime.retriever.retrieve(
            query=req.query,
            task_mode=req.task_mode,
            top_k=req.top_k,
            policy=pol,
            log_telemetry=False,
        )
        return {
            "naive": naive_res.to_dict(),
            "policy": policy_res.to_dict(),
            "provider_status": runtime.providers.status_dict(),
        }

    @app.post("/api/eval/pareto")
    def run_pareto_eval(policy_override: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if runtime.golden_eval_path is None or not runtime.golden_eval_path.exists():
            return {"golden_eval_available": False, "pareto_points": [], "current_eval": None}
        pol = runtime.resolve_policy(policy_override)
        golden = load_golden_queries(runtime.golden_eval_path)
        current_eval = runtime.evaluator.evaluate_golden_set(golden, policy=pol, top_k=5)
        pareto = runtime.evaluator.run_pareto_sweep(golden, policy=pol)
        return {
            "golden_eval_available": True,
            "current_eval": current_eval,
            "pareto_points": pareto["pareto_points"],
            "golden_queries": [
                {"query_id": g["query_id"], "task_mode": g["task_mode"], "query": g["query"]}
                for g in golden
            ],
        }

    @app.get("/api/supersession")
    def list_supersession_edges() -> dict[str, Any]:
        edges = runtime.store.list_epistemic_edges()
        chunks = {c.metadata.chunk_id: c for c in runtime.store.list_chunks()}
        enriched = []
        for e in edges:
            src = chunks.get(e["source_chunk_id"])
            tgt = chunks.get(e["target_chunk_id"])
            enriched.append(
                {
                    **e,
                    "verified": bool(e["verified"]),
                    "source_title": src.title if src else e["source_chunk_id"],
                    "target_title": tgt.title if tgt else e["target_chunk_id"],
                    "source_published_epoch": src.metadata.published_at_epoch if src else 0,
                    "target_published_epoch": tgt.metadata.published_at_epoch if tgt else 0,
                }
            )
        return {"edges": enriched}

    @app.post("/api/supersession/verify")
    def verify_supersession_edge(req: EdgeVerifyRequest) -> dict[str, Any]:
        try:
            updated = runtime.store.set_edge_verified(req.edge_id, req.verified)
            return {"edge": updated}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/ingest")
    def trigger_ingest(clear_existing: bool = False) -> dict[str, Any]:
        res = runtime.metabolism.ingest_vault(runtime.vault, clear_existing=clear_existing)
        return {"ingest": res, "provider_status": runtime.providers.status_dict()}

    @app.post("/api/metabolism/run")
    def trigger_metabolism(req: MetabolismRunRequest) -> dict[str, Any]:
        pol = runtime.resolve_policy(req.policy_override)
        res = runtime.metabolism.run_metabolism(
            policy=pol,
            dry_run=req.dry_run,
            stage_cold_for_approval=req.stage_cold_for_approval,
        )
        return {"metabolism": res, "provider_status": runtime.providers.status_dict()}

    @app.get("/api/audit")
    def get_audit_log(status: Optional[str] = None) -> dict[str, Any]:
        return {"entries": runtime.store.list_audit_log(status=status, limit=80)}

    @app.post("/api/metabolism/approve")
    def approve_transition(req: ApproveTransitionRequest) -> dict[str, Any]:
        try:
            return {"approved": runtime.store.approve_staged_transition(req.audit_id, approver=req.approver)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/metabolism/rollback")
    def rollback_run(req: RollbackRequest) -> dict[str, Any]:
        return runtime.store.rollback_run(req.run_id)

    @app.post("/api/chunks/restore")
    def restore_chunk(req: RestoreChunkRequest) -> dict[str, Any]:
        try:
            chunk = runtime.store.restore_chunk(req.chunk_id, target_tier=req.target_tier)
            return {"chunk": chunk.to_dict(), "rollback_rate": runtime.store.get_rollback_rate()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/citations/log")
    def log_citation(req: CitationLogRequest) -> dict[str, Any]:
        try:
            new_ema = runtime.store.log_citation_event(
                chunk_id=req.chunk_id,
                query=req.query,
                task_mode=req.task_mode,
                utility_weight=req.utility_weight,
                ema_alpha=runtime.policy.metabolism.utility_reinforcement.ema_alpha,
            )
            return {"chunk_id": req.chunk_id, "utility_ema": new_ema}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sleep-dream")
    def list_sleep_digests() -> dict[str, Any]:
        return {
            "digests": runtime.store.list_sleep_digests(limit=10),
            "skills": runtime.store.list_skill_cards(),
            "provider_status": runtime.providers.status_dict(),
        }

    @app.post("/api/sleep-dream/run")
    def trigger_sleep_dream() -> dict[str, Any]:
        out = runtime.metabolism.run_sleep_dream_cycle(max_dreams=3)
        return {**out, "provider_status": runtime.providers.status_dict()}

    @app.get("/api/surprise")
    def get_corpus_surprise(
        w_semantic: float = 0.40,
        w_lexical: float = 0.30,
        w_claim: float = 0.30,
    ) -> dict[str, Any]:
        chunks = runtime.store.list_chunks()
        spec, vecs = runtime.metabolism._select_clustering_vectors()
        weights = SurpriseWeights(semantic=w_semantic, kl_lexical=w_lexical, claim_delta=w_claim)
        profile = compute_corpus_surprise_profile(chunks, vecs, embedding_spec=spec, weights=weights)
        return {**profile, "provider_status": runtime.providers.status_dict()}

    @app.post("/api/surprise/candidate")
    def evaluate_candidate_surprise(req: CandidateSurpriseRequest) -> dict[str, Any]:
        chunks = runtime.store.list_chunks()
        spec, vecs = runtime.metabolism._select_clustering_vectors()
        weights = SurpriseWeights(
            semantic=req.w_semantic,
            kl_lexical=req.w_lexical,
            claim_delta=req.w_claim,
        )
        result = score_candidate_text_surprise(
            title=req.title,
            text=req.text,
            chunks=chunks,
            vectors=vecs,
            embedder=runtime.providers,
            embedding_spec=spec,
            weights=weights,
        )
        return {"candidate": result, "provider_status": runtime.providers.status_dict()}

    @app.post("/api/skills/status")
    def update_skill_status(req: SkillStatusRequest) -> dict[str, Any]:
        try:
            return {"skill": runtime.store.set_skill_status(req.skill_id, req.status)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app
