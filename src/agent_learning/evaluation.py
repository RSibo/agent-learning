"""Automated 6-metric RAG evaluation harness and Counterfactual Pareto Forgetting Simulator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from .config import ValuePolicy
from .models import MemoryTier, TaskMode
from .retrieval import RetrievalEngine
from .store import SidecarStore


def load_golden_queries(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Golden evaluation file must contain a JSON array of query objects.")
    return data


def _extract_supported_claims(expected_facts: list[str], text_blob: str) -> int:
    lower = text_blob.lower()
    return sum(1 for fact in expected_facts if fact.lower() in lower)


def _score_grounded_novel_claims(
    expected_facts: list[str],
    items: list[Any],
    all_chunks: dict[str, Any],
    stale_docs: set[str],
    use_gist_when_compact: bool,
) -> float:
    """Credit expected facts grounded in canonical, non-superseded evidence (penalizing echoes/stale docs)."""
    canonical_texts: list[str] = []
    derivative_texts: list[str] = []
    for item in items:
        chunk = all_chunks.get(item.chunk_id)
        if chunk is None:
            continue
        if item.doc_id in stale_docs or item.superseded_by:
            continue
        body = (
            item.snippet
            if use_gist_when_compact and item.snippet.startswith("[WARM GIST")
            else (
                (chunk.metadata.gist_text or chunk.content)
                if item.memory_tier == "warm_gist" and use_gist_when_compact
                else chunk.content
            )
        )
        if item.is_canonical:
            canonical_texts.append(body.lower())
        else:
            derivative_texts.append(body.lower())

    canon_blob = "\n".join(canonical_texts)
    deriv_blob = "\n".join(derivative_texts)
    score = 0.0
    for fact in expected_facts:
        f_low = fact.lower()
        if f_low in canon_blob:
            score += 1.0
        elif f_low in deriv_blob:
            score += 0.25
    return score


class EvaluationEngine:
    """Computes all 6 metrics from Section 6 and runs What-If Counterfactual Pareto sweeps."""

    def __init__(self, store: SidecarStore, retriever: RetrievalEngine) -> None:
        self.store = store
        self.retriever = retriever

    def evaluate_golden_set(
        self,
        golden_queries: list[dict[str, Any]],
        policy: Optional[ValuePolicy] = None,
        top_k: int = 5,
        tier_override: Optional[dict[str, MemoryTier]] = None,
        now_epoch: Optional[int] = None,
    ) -> dict[str, Any]:
        pol = policy or self.retriever.policy
        ts = now_epoch or int(time.time())
        all_chunks = {c.metadata.chunk_id: c for c in self.store.list_chunks()}

        policy_supported_claims = 0.0
        policy_total_tokens = 0
        naive_supported_claims = 0.0
        naive_total_tokens = 0

        regret_cases: list[dict[str, Any]] = []
        total_retrieved_k = 0
        uncited_retrieved_k = 0
        time_sensitive_claims = 0
        temporal_accurate_claims = 0
        precision_scores: list[float] = []
        diversity_scores: list[float] = []
        summary_diversity_scores: list[float] = []
        per_query: list[dict[str, Any]] = []

        for gq in golden_queries:
            mode: TaskMode = gq.get("task_mode", "qa")
            query = gq["query"]
            critical_docs = set(gq.get("critical_doc_ids", []))
            expected_facts = list(gq.get("expected_facts", []))
            stale_docs = set(gq.get("stale_doc_ids", []))
            time_sensitive = bool(gq.get("time_sensitive", False))

            pol_res = self.retriever.retrieve(
                query=query,
                task_mode=mode,
                top_k=top_k,
                policy=pol,
                now_epoch=ts,
                force_exploration=False,
                tier_override=tier_override,
            )
            naive_res = self.retriever.retrieve_naive(query=query, top_k=top_k, task_mode=mode)

            # Evaluate Value Density (supported novel claims per 1k retrieved context tokens)
            pol_claims = _score_grounded_novel_claims(
                expected_facts, pol_res.items, all_chunks, stale_docs, use_gist_when_compact=True
            )
            naive_claims = _score_grounded_novel_claims(
                expected_facts, naive_res.items, all_chunks, stale_docs, use_gist_when_compact=False
            )
            policy_supported_claims += pol_claims
            policy_total_tokens += max(1, pol_res.total_tokens)
            naive_supported_claims += naive_claims
            naive_total_tokens += max(1, naive_res.total_tokens)

            # Regret Rate: missing >=1 critical doc specifically due to Tier 2/3 demotion
            retrieved_docs = {i.doc_id for i in pol_res.items}
            missing_critical = critical_docs - retrieved_docs
            demoted_missing = [
                doc_id
                for doc_id in missing_critical
                if any(
                    c.doc_id == doc_id
                    and (tier_override.get(c.metadata.chunk_id, c.metadata.memory_tier) if tier_override else c.metadata.memory_tier)
                    in ("cold", "tombstone")
                    for c in all_chunks.values()
                )
            ]
            if demoted_missing:
                regret_cases.append(
                    {
                        "query_id": gq["query_id"],
                        "query": query,
                        "task_mode": mode,
                        "missing_demoted_doc_ids": sorted(demoted_missing),
                    }
                )

            # Noise Magnet Ratio: fraction of top-K chunks NOT supporting/cited in the answer
            k_actual = len(pol_res.items)
            total_retrieved_k += k_actual
            cited_in_q = 0
            relevant_clusters: set[str] = set()
            all_clusters: set[str] = set()
            for item in pol_res.items:
                cid = item.chunk_id
                cobj = all_chunks.get(cid)
                cluster_key = item.echo_cluster_id or cid
                all_clusters.add(cluster_key)
                c_text = cobj.content if cobj else item.snippet
                is_supporting = (
                    item.doc_id in critical_docs
                    or (item.is_canonical and not item.superseded_by and _extract_supported_claims(expected_facts, c_text) > 0)
                    or (item.is_canonical and not item.superseded_by and item.relevance_score >= 0.45)
                )
                if is_supporting:
                    cited_in_q += 1
                    relevant_clusters.add(cluster_key)
            uncited_retrieved_k += max(0, k_actual - cited_in_q)

            # Precision@K & Echo Diversity
            prec = len(relevant_clusters) / max(1, k_actual)
            div = len(all_clusters) / max(1, k_actual)
            precision_scores.append(prec)
            diversity_scores.append(div)
            if mode == "research_summary":
                summary_diversity_scores.append(div)

            # Temporal Accuracy & Stale-Fact Leakage
            if time_sensitive:
                time_sensitive_claims += 1
                # Stale leakage happens if a known stale/superseded doc outranks or appears in Top-3
                top3_docs = {i.doc_id for i in pol_res.items[:3]}
                leaked_stale = bool(top3_docs & stale_docs)
                if not leaked_stale:
                    temporal_accurate_claims += 1

            per_query.append(
                {
                    "query_id": gq["query_id"],
                    "task_mode": mode,
                    "policy_claims": pol_claims,
                    "expected_claims": len(expected_facts),
                    "policy_tokens": pol_res.total_tokens,
                    "naive_tokens": naive_res.total_tokens,
                    "echo_diversity": round(div, 3),
                    "regret": bool(demoted_missing),
                    "top_chunk_ids": [i.chunk_id for i in pol_res.items],
                }
            )

        n_q = max(1, len(golden_queries))
        pol_vd = round(policy_supported_claims / (policy_total_tokens / 1000.0), 4)
        naive_vd = round(naive_supported_claims / (naive_total_tokens / 1000.0), 4)
        vd_uplift_pct = round(((pol_vd - naive_vd) / naive_vd) * 100.0, 2) if naive_vd > 0 else 0.0

        regret_rate = round(len(regret_cases) / n_q, 4)
        nmr = round(uncited_retrieved_k / max(1, total_retrieved_k), 4)
        ta = (
            round(temporal_accurate_claims / time_sensitive_claims, 4)
            if time_sensitive_claims > 0
            else 1.0
        )
        sfl = round(1.0 - ta, 4)
        avg_prec = round(sum(precision_scores) / n_q, 4)
        avg_div = round(sum(diversity_scores) / n_q, 4)
        summary_div = (
            round(sum(summary_diversity_scores) / len(summary_diversity_scores), 4)
            if summary_diversity_scores
            else avg_div
        )
        gist_faith_vals = [
            c.gist_faithfulness for c in all_chunks.values() if c.gist_faithfulness is not None
        ]
        avg_gist_faith = (
            round(sum(gist_faith_vals) / len(gist_faith_vals), 4) if gist_faith_vals else 1.0
        )

        return {
            "metrics": {
                "value_density": pol_vd,
                "naive_value_density": naive_vd,
                "value_density_uplift_pct": vd_uplift_pct,
                "regret_rate": regret_rate,
                "noise_magnet_ratio": nmr,
                "temporal_accuracy": ta,
                "stale_fact_leakage": sfl,
                "precision_at_k": avg_prec,
                "echo_diversity": avg_div,
                "summary_echo_diversity": summary_div,
                "rollback_rate": self.store.get_rollback_rate(),
                "gist_faithfulness": avg_gist_faith,
            },
            "regret_cases": regret_cases,
            "per_query": per_query,
            "query_count": len(golden_queries),
        }

    def run_pareto_sweep(
        self,
        golden_queries: list[dict[str, Any]],
        policy: Optional[ValuePolicy] = None,
        retention_levels: list[int] | None = None,
    ) -> dict[str, Any]:
        """Sweep active corpus retention from 100% down to 15% without mutating sidecar state."""
        pol = policy or self.retriever.policy
        levels = retention_levels or [100, 85, 70, 55, 40, 25, 15]
        chunks = self.store.list_chunks()
        # Rank chunks by retention_score (keeping Sleeping Beauty protected docs high!)
        ranked = sorted(
            chunks,
            key=lambda c: (
                -(1.0 if c.sleeping_beauty_protected else 0.0) * 0.25 - c.retention_score,
                c.metadata.chunk_id,
            ),
        )
        n = len(ranked)
        points: list[dict[str, Any]] = []

        for pct in levels:
            keep_count = max(1, int(round(n * (pct / 100.0))))
            tier_map: dict[str, MemoryTier] = {}
            hot_cut = max(1, int(round(keep_count * 0.6)))
            for idx, c in enumerate(ranked):
                if idx < hot_cut:
                    tier_map[c.metadata.chunk_id] = "hot"
                elif idx < keep_count:
                    tier_map[c.metadata.chunk_id] = "warm_gist"
                else:
                    tier_map[c.metadata.chunk_id] = "cold"

            res = self.evaluate_golden_set(
                golden_queries=golden_queries,
                policy=pol,
                top_k=5,
                tier_override=tier_map,
            )
            m = res["metrics"]
            points.append(
                {
                    "active_retention_pct": pct,
                    "active_chunks": keep_count,
                    "value_density": m["value_density"],
                    "value_density_uplift_pct": m["value_density_uplift_pct"],
                    "regret_rate": m["regret_rate"],
                    "noise_magnet_ratio": m["noise_magnet_ratio"],
                    "temporal_accuracy": m["temporal_accuracy"],
                    "echo_diversity": m["echo_diversity"],
                    "regret_count": len(res["regret_cases"]),
                }
            )

        return {"pareto_points": points, "total_chunks": n}
