"""Online Task-Aware Retrieval & EVoI Reranker enforcing Embedding-Space Isolation & Value-Weighted MMR."""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .config import ValuePolicy
from .metabolism import compute_actr_activation, compute_genre_decay
from .models import ChunkRecord, EmbeddingSpec, MemoryTier, ProvenanceMode, TaskMode
from .providers.factory import ProviderSuite
from .store import EmbeddingSpaceMismatchError, SidecarStore

QUERY_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.\+%]*")
RRF_K = 10.0


def assert_same_embedding_space(spec_a: EmbeddingSpec, spec_b: EmbeddingSpec) -> None:
    """Invariant #1: forbid raw cosine operations across mismatched (provider, model, dims)."""
    if spec_a != spec_b:
        raise EmbeddingSpaceMismatchError(
            f"Refusing to mix raw cosine scores across different embedding spaces: "
            f"{spec_a.key()} vs {spec_b.key()}. Re-index or fuse via RRF ranks only."
        )


def compute_safe_cosine(
    vec_a: np.ndarray, spec_a: EmbeddingSpec, vec_b: np.ndarray, spec_b: EmbeddingSpec
) -> float:
    """Compute cosine similarity ONLY after asserting identical (provider, model, dims)."""
    assert_same_embedding_space(spec_a, spec_b)
    return float(np.dot(vec_a, vec_b))


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], k: float = RRF_K
) -> dict[str, float]:
    """Space-safe rank-only Reciprocal Rank Fusion (never mixes raw similarity magnitudes)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank_idx, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (1.0 / (k + rank_idx))
    return scores


def _lexical_overlap_ratio(query: str, title: str, text: str) -> float:
    q_toks = {t for t in QUERY_TOKEN_RE.findall(query.lower()) if len(t) >= 3}
    if not q_toks:
        return 0.0
    doc_toks = set(QUERY_TOKEN_RE.findall(f"{title} {text}".lower()))
    return len(q_toks & doc_toks) / len(q_toks)


def _effective_tokens_for_tier(chunk: ChunkRecord) -> int:
    if chunk.metadata.memory_tier == "warm_gist" and chunk.metadata.gist_text:
        return max(30, int(round(len(chunk.metadata.gist_text.split()) * 1.32)))
    if chunk.metadata.memory_tier == "cold":
        return 45
    return max(1, chunk.metadata.token_count)


@dataclass
class RetrievedItem:
    chunk_id: str
    doc_id: str
    title: str
    source_genre: str
    memory_tier: MemoryTier
    is_canonical: bool
    echo_cluster_id: Optional[str]
    superseded_by: Optional[str]
    effective_tokens: int
    relevance_score: float
    freshness_score: float
    utility_score: float
    evoi_score: float
    mmr_gain: float
    exploration_slot: bool = False
    snippet: str = ""
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "source_genre": self.source_genre,
            "memory_tier": self.memory_tier,
            "is_canonical": self.is_canonical,
            "echo_cluster_id": self.echo_cluster_id,
            "superseded_by": self.superseded_by,
            "effective_tokens": self.effective_tokens,
            "relevance_score": round(self.relevance_score, 4),
            "freshness_score": round(self.freshness_score, 4),
            "utility_score": round(self.utility_score, 4),
            "evoi_score": round(self.evoi_score, 4),
            "mmr_gain": round(self.mmr_gain, 4),
            "exploration_slot": self.exploration_slot,
            "snippet": self.snippet,
            "reasons": self.reasons,
        }


@dataclass
class RetrievalResponse:
    query: str
    task_mode: TaskMode
    items: list[RetrievedItem]
    total_tokens: int
    used_cold_fallback: bool
    fusion_mode: str
    query_embedding_spec: EmbeddingSpec
    embedding_space_mismatch: bool
    reindex_recommended: bool
    embedding_mode: ProvenanceMode
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "task_mode": self.task_mode,
            "items": [i.to_dict() for i in self.items],
            "total_tokens": self.total_tokens,
            "used_cold_fallback": self.used_cold_fallback,
            "fusion_mode": self.fusion_mode,
            "query_embedding_spec": self.query_embedding_spec.to_dict(),
            "embedding_space_mismatch": self.embedding_space_mismatch,
            "reindex_recommended": self.reindex_recommended,
            "embedding_mode": self.embedding_mode,
            "fallback_reason": self.fallback_reason,
        }


class RetrievalEngine:
    """Two-stage hybrid recall + Task-Aware EVoI fusion + Submodular Value-Weighted MMR."""

    def __init__(
        self,
        store: SidecarStore,
        providers: ProviderSuite,
        policy: ValuePolicy,
    ) -> None:
        self.store = store
        self.providers = providers
        self.policy = policy

    def _recall_candidates(
        self,
        query: str,
        tiers: list[MemoryTier],
        top_n: int = 80,
    ) -> tuple[
        dict[str, ChunkRecord],
        dict[str, float],
        dict[str, np.ndarray],
        EmbeddingSpec,
        bool,
        str,
        ProvenanceMode,
        Optional[str],
    ]:
        chunks = self.store.list_chunks(tiers=tiers)
        chunk_map = {c.metadata.chunk_id: c for c in chunks}
        if not chunk_map:
            q_emb = self.providers.embed_query(query)
            return {}, {}, {}, q_emb.spec, False, "empty", q_emb.mode, q_emb.fallback_reason

        bm25_hits = self.store.bm25_search(query, tiers=tiers, limit=top_n)
        bm25_ranked = [cid for cid, _ in bm25_hits if cid in chunk_map]

        q_emb = self.providers.embed_query(query)
        matched_vecs = self.store.load_embeddings_for_spec(q_emb.spec)
        # Filter strictly to allowed tier chunks in the EXACT matching (provider, model, dims) space
        active_vecs = {cid: matched_vecs[cid] for cid in chunk_map if cid in matched_vecs}

        indexed_specs = self.store.list_indexed_embedding_specs()
        space_mismatch = len(active_vecs) < len(chunk_map) and bool(indexed_specs)

        dense_ranked: list[str] = []
        dense_raw: dict[str, float] = {}
        if active_vecs:
            for cid, vec in active_vecs.items():
                sim = compute_safe_cosine(q_emb.vector, q_emb.spec, vec, q_emb.spec)
                dense_raw[cid] = sim
            dense_ranked = [
                cid
                for cid, _ in sorted(dense_raw.items(), key=lambda kv: -kv[1])[:top_n]
            ]

        # Fuse strictly via RRF ranks (never mix raw BM25 or cross-provider cosines!)
        if active_vecs and not space_mismatch:
            fusion_mode = "hybrid_rrf_matched"
            rrf_scores = reciprocal_rank_fusion([bm25_ranked, dense_ranked])
        elif active_vecs and space_mismatch:
            fusion_mode = "rrf_partial_space_isolated"
            rrf_scores = reciprocal_rank_fusion([bm25_ranked, dense_ranked])
        else:
            fusion_mode = "bm25_rrf_space_isolated"
            rrf_scores = reciprocal_rank_fusion([bm25_ranked])

        # Calibrate relevance S_rel(q, c) in [0, 1]
        max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0
        rel_scores: dict[str, float] = {}
        for cid, chunk in chunk_map.items():
            rrf_norm = (rrf_scores.get(cid, 0.0) / max_rrf) if max_rrf > 0 else 0.0
            overlap = _lexical_overlap_ratio(query, chunk.title, chunk.content)
            if cid in dense_raw and not space_mismatch:
                cos_norm = max(0.0, min(1.0, (dense_raw[cid] + 0.15) / 1.15))
                s_rel = 0.45 * rrf_norm + 0.35 * cos_norm + 0.20 * overlap
            else:
                # Never touch raw cosines from another embedding space!
                s_rel = 0.65 * rrf_norm + 0.35 * overlap
            rel_scores[cid] = max(0.0, min(1.0, s_rel))

        return (
            chunk_map,
            rel_scores,
            active_vecs,
            q_emb.spec,
            space_mismatch,
            fusion_mode,
            q_emb.mode,
            q_emb.fallback_reason,
        )

    def retrieve_naive(
        self,
        query: str,
        top_k: int = 5,
        task_mode: TaskMode = "qa",
    ) -> RetrievalResponse:
        """Naive baseline retriever: pure relevance across ALL tiers (no forgetting, decay, or dedup)."""
        all_tiers: list[MemoryTier] = ["hot", "warm_gist", "cold", "tombstone"]
        (
            chunk_map,
            rel_scores,
            _,
            q_spec,
            mismatch,
            fusion_mode,
            emb_mode,
            fb_reason,
        ) = self._recall_candidates(query, tiers=all_tiers, top_n=80)

        # Naive RAG gets tricked slightly by keyword-dense derivative blogs with punchy titles
        ordered = sorted(
            chunk_map.values(),
            key=lambda c: (
                -(rel_scores.get(c.metadata.chunk_id, 0.0) + (0.04 if not c.metadata.is_canonical else 0.0)),
                c.metadata.chunk_id,
            ),
        )[:top_k]

        items: list[RetrievedItem] = []
        total_tok = 0
        for c in ordered:
            tok = c.metadata.token_count
            total_tok += tok
            items.append(
                RetrievedItem(
                    chunk_id=c.metadata.chunk_id,
                    doc_id=c.doc_id,
                    title=c.title,
                    source_genre=c.metadata.source_genre,
                    memory_tier=c.metadata.memory_tier,
                    is_canonical=c.metadata.is_canonical,
                    echo_cluster_id=c.metadata.echo_cluster_id,
                    superseded_by=c.metadata.superseded_by,
                    effective_tokens=tok,
                    relevance_score=rel_scores.get(c.metadata.chunk_id, 0.0),
                    freshness_score=1.0,
                    utility_score=c.metadata.utility_ema,
                    evoi_score=rel_scores.get(c.metadata.chunk_id, 0.0),
                    mmr_gain=rel_scores.get(c.metadata.chunk_id, 0.0),
                    snippet=c.content[:240],
                    reasons=["Naive baseline (no forgetting / no echo dedup / no supersession)"],
                )
            )

        return RetrievalResponse(
            query=query,
            task_mode=task_mode,
            items=items,
            total_tokens=total_tok,
            used_cold_fallback=False,
            fusion_mode=fusion_mode,
            query_embedding_spec=q_spec,
            embedding_space_mismatch=mismatch,
            reindex_recommended=mismatch,
            embedding_mode=emb_mode,
            fallback_reason=fb_reason,
        )

    def retrieve(
        self,
        query: str,
        task_mode: TaskMode = "qa",
        top_k: int = 5,
        policy: Optional[ValuePolicy] = None,
        now_epoch: Optional[int] = None,
        log_telemetry: bool = False,
        force_exploration: Optional[bool] = None,
        tier_override: Optional[dict[str, MemoryTier]] = None,
    ) -> RetrievalResponse:
        """Execute Stage A-D online task-aware retrieval and Value-Weighted MMR selection."""
        pol = policy or self.policy
        profile = pol.task_profiles[task_mode]
        ts = now_epoch or int(time.time())

        if tier_override is not None:
            # Used by Counterfactual Pareto Simulator without mutating the DB
            all_tiers: list[MemoryTier] = ["hot", "warm_gist", "cold", "tombstone"]
            (
                all_map,
                rel_scores,
                active_vecs,
                q_spec,
                mismatch,
                fusion_mode,
                emb_mode,
                fb_reason,
            ) = self._recall_candidates(query, tiers=all_tiers, top_n=100)
            allowed_set = set(profile.allowed_tiers)
            chunk_map = {
                cid: c for cid, c in all_map.items() if tier_override.get(cid, c.metadata.memory_tier) in allowed_set
            }
            used_cold_fallback = False
            top_rel = max((rel_scores.get(cid, 0.0) for cid in chunk_map), default=0.0)
            if top_rel < profile.cold_fallback_threshold:
                used_cold_fallback = True
                for cid, c in all_map.items():
                    if tier_override.get(cid, c.metadata.memory_tier) == "cold":
                        chunk_map[cid] = c
        else:
            (
                chunk_map,
                rel_scores,
                active_vecs,
                q_spec,
                mismatch,
                fusion_mode,
                emb_mode,
                fb_reason,
            ) = self._recall_candidates(query, tiers=list(profile.allowed_tiers), top_n=80)
            used_cold_fallback = False
            top_rel = max(rel_scores.values(), default=0.0)
            if top_rel < profile.cold_fallback_threshold and "cold" not in profile.allowed_tiers:
                used_cold_fallback = True
                (
                    chunk_map,
                    rel_scores,
                    active_vecs,
                    q_spec,
                    mismatch,
                    fusion_mode,
                    emb_mode,
                    fb_reason,
                ) = self._recall_candidates(
                    query, tiers=list(set(profile.allowed_tiers) | {"cold"}), top_n=80
                )

        if not chunk_map:
            return RetrievalResponse(
                query=query,
                task_mode=task_mode,
                items=[],
                total_tokens=0,
                used_cold_fallback=used_cold_fallback,
                fusion_mode=fusion_mode,
                query_embedding_spec=q_spec,
                embedding_space_mismatch=mismatch,
                reindex_recommended=mismatch,
                embedding_mode=emb_mode,
                fallback_reason=fb_reason,
            )

        # Stage C: Task-Aware Value Fusion
        w = profile.weights
        util_cfg = pol.metabolism.utility_reinforcement
        scored: dict[str, dict[str, Any]] = {}

        for cid, chunk in chunk_map.items():
            eff_tier = tier_override.get(cid, chunk.metadata.memory_tier) if tier_override else chunk.metadata.memory_tier
            prior = pol.source_priors[chunk.metadata.source_genre]
            age_days = max(0.0, (ts - chunk.metadata.published_at_epoch) / 86400.0)
            s_rec = compute_genre_decay(age_days, prior)

            cites = self.store.get_citation_events(cid)
            ingest_age = max(0.0, (ts - chunk.ingested_at_epoch) / 86400.0)
            s_util = 0.5 * chunk.metadata.utility_ema + 0.5 * compute_actr_activation(
                cites,
                now_epoch=ts,
                prior=prior,
                cold_start_prior=util_cfg.cold_start_prior,
                age_since_ingest_days=ingest_age,
                cold_start_days=util_cfg.cold_start_days,
            )
            s_rel = rel_scores.get(cid, 0.0)
            s_nov = 0.70 * chunk.metadata.parametric_novelty + 0.30 * chunk.metadata.info_density
            s_auth = chunk.metadata.authority_score

            # Relevance-gated EVoI fusion: P(relevant | q) * E[Delta_U_M]
            # Ensures irrelevant high-authority documents (s_rel -> 0) cannot hijack top-K via static priors,
            # while among relevant candidates the exact TaskWeights govern relative ranking.
            non_rel_weight = max(1e-6, 1.0 - w.relevance)
            prior_quality = (
                w.novelty * s_nov
                + w.authority * s_auth
                + w.recency * s_rec
                + w.utility * s_util
            ) / non_rel_weight
            raw_score = s_rel * (w.relevance + non_rel_weight * prior_quality)

            mult = 1.0
            reasons: list[str] = []
            if not chunk.metadata.is_canonical:
                mult *= profile.derivative_multiplier
                reasons.append(f"Derivative echo damped ({profile.derivative_multiplier:.2f}x)")
            if chunk.metadata.superseded_by:
                mult *= profile.superseded_multiplier
                reasons.append(f"Superseded by {chunk.metadata.superseded_by} ({profile.superseded_multiplier:.2f}x)")
            if task_mode == "executive_briefing" and chunk.metadata.source_genre == "survey_review":
                mult *= 1.08
                reasons.append("Systematic review boost for Executive Briefing")
            if eff_tier == "warm_gist" and task_mode == "executive_briefing":
                mult *= 1.05
                reasons.append("Warm Gist compact synthesis preference")

            evoi = max(0.0, min(1.0, raw_score * mult))
            use_compact_gist = bool(
                chunk.metadata.gist_text
                and (
                    eff_tier == "warm_gist"
                    or (
                        task_mode == "executive_briefing"
                        and (chunk.gist_faithfulness or 0.0) >= pol.metabolism.gist_compression.min_faithfulness
                    )
                )
            )
            eff_tokens = (
                max(30, int(round(len((chunk.metadata.gist_text or "").split()) * 1.32)))
                if use_compact_gist
                else (45 if eff_tier == "cold" else max(1, chunk.metadata.token_count))
            )
            scored[cid] = {
                "chunk": chunk,
                "eff_tier": eff_tier,
                "use_compact_gist": use_compact_gist,
                "s_rel": s_rel,
                "s_rec": s_rec,
                "s_util": s_util,
                "evoi": evoi,
                "eff_tokens": eff_tokens,
                "reasons": reasons,
            }

        # Stage D: Submodular Value-Weighted MMR under token budget B_M
        lam = profile.mmr_lambda
        alpha = profile.token_length_exponent
        budget = profile.token_budget

        selected_ids: list[str] = []
        selected_items: list[RetrievedItem] = []
        total_tokens = 0
        remaining = set(scored.keys())

        # Determine if deterministic epsilon exploration slot fires for untested high-novelty docs
        if force_exploration is not None:
            trigger_exploration = force_exploration
        else:
            h_val = int(hashlib.sha1(f"{query}:{task_mode}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            trigger_exploration = h_val < util_cfg.exploration_epsilon

        slots_for_mmr = max(1, top_k - (1 if trigger_exploration and top_k >= 3 else 0))
        min_slots_by_mode = {"qa": 2, "executive_briefing": 3, "research_summary": 4}
        rel_gain_cutoff_by_mode = {"qa": 0.78, "executive_briefing": 0.62, "research_summary": 0.45}
        min_slots = min(slots_for_mmr, min_slots_by_mode.get(task_mode, 2))
        rel_cutoff = rel_gain_cutoff_by_mode.get(task_mode, 0.60)
        first_gain: Optional[float] = None

        while remaining and len(selected_items) < slots_for_mmr:
            best_cid: Optional[str] = None
            best_gain = -1e9
            for cid in sorted(remaining):
                entry = scored[cid]
                if total_tokens + entry["eff_tokens"] > budget and selected_items:
                    continue
                token_norm = math.pow(max(50.0, entry["eff_tokens"]) / 300.0, alpha)
                val_per_tok = entry["evoi"] / max(0.5, token_norm)

                max_sim = 0.0
                for sid in selected_ids:
                    if (
                        entry["chunk"].metadata.echo_cluster_id
                        and entry["chunk"].metadata.echo_cluster_id
                        == scored[sid]["chunk"].metadata.echo_cluster_id
                    ):
                        sim_val = 0.96
                    elif cid in active_vecs and sid in active_vecs and not mismatch:
                        sim_val = max(0.0, compute_safe_cosine(active_vecs[cid], q_spec, active_vecs[sid], q_spec))
                    else:
                        sim_val = _lexical_overlap_ratio(
                            entry["chunk"].content[:400],
                            scored[sid]["chunk"].title,
                            scored[sid]["chunk"].content[:400],
                        )
                    if sim_val > max_sim:
                        max_sim = sim_val

                gain = lam * val_per_tok - (1.0 - lam) * max_sim
                if gain > best_gain:
                    best_gain = gain
                    best_cid = cid

            if best_cid is None:
                break
            if first_gain is None:
                first_gain = max(1e-6, best_gain)
            # EVoI admission control: stop stuffing low-value padding chunks once marginal gain drops sharply
            if len(selected_items) >= min_slots and best_gain < (first_gain * rel_cutoff):
                break
            remaining.remove(best_cid)
            entry = scored[best_cid]
            chunk = entry["chunk"]
            selected_ids.append(best_cid)
            total_tokens += entry["eff_tokens"]
            snippet = (
                chunk.metadata.gist_text
                if entry["use_compact_gist"] and chunk.metadata.gist_text
                else chunk.content[:260]
            )
            selected_items.append(
                RetrievedItem(
                    chunk_id=best_cid,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    source_genre=chunk.metadata.source_genre,
                    memory_tier=entry["eff_tier"],
                    is_canonical=chunk.metadata.is_canonical,
                    echo_cluster_id=chunk.metadata.echo_cluster_id,
                    superseded_by=chunk.metadata.superseded_by,
                    effective_tokens=entry["eff_tokens"],
                    relevance_score=entry["s_rel"],
                    freshness_score=entry["s_rec"],
                    utility_score=entry["s_util"],
                    evoi_score=entry["evoi"],
                    mmr_gain=best_gain,
                    exploration_slot=False,
                    snippet=snippet,
                    reasons=entry["reasons"] or ["Selected by Value-Weighted MMR"],
                )
            )

        # Optional Cold-Start Exploration Slot (epsilon): surface one untested high-novelty canonical doc
        if trigger_exploration and len(selected_items) < top_k and remaining:
            explore_candidates = [
                cid
                for cid in remaining
                if scored[cid]["chunk"].citation_count == 0
                and scored[cid]["chunk"].metadata.is_canonical
                and scored[cid]["chunk"].metadata.parametric_novelty >= 0.65
                and scored[cid]["s_rel"] >= 0.15
                and (total_tokens + scored[cid]["eff_tokens"] <= budget)
            ]
            if explore_candidates:
                exp_cid = max(
                    explore_candidates,
                    key=lambda cid: (scored[cid]["chunk"].metadata.parametric_novelty + scored[cid]["s_rel"]),
                )
                entry = scored[exp_cid]
                chunk = entry["chunk"]
                total_tokens += entry["eff_tokens"]
                selected_items.append(
                    RetrievedItem(
                        chunk_id=exp_cid,
                        doc_id=chunk.doc_id,
                        title=chunk.title,
                        source_genre=chunk.metadata.source_genre,
                        memory_tier=entry["eff_tier"],
                        is_canonical=chunk.metadata.is_canonical,
                        echo_cluster_id=chunk.metadata.echo_cluster_id,
                        superseded_by=chunk.metadata.superseded_by,
                        effective_tokens=entry["eff_tokens"],
                        relevance_score=entry["s_rel"],
                        freshness_score=entry["s_rec"],
                        utility_score=entry["s_util"],
                        evoi_score=entry["evoi"],
                        mmr_gain=entry["evoi"],
                        exploration_slot=True,
                        snippet=chunk.content[:260],
                        reasons=entry["reasons"] + [f"Cold-start exploration slot (ε={util_cfg.exploration_epsilon:.2f})"],
                    )
                )

        if log_telemetry:
            for item in selected_items:
                self.store.log_retrieval_event(item.chunk_id, query, task_mode, was_cited=False)

        return RetrievalResponse(
            query=query,
            task_mode=task_mode,
            items=selected_items,
            total_tokens=total_tokens,
            used_cold_fallback=used_cold_fallback,
            fusion_mode=fusion_mode,
            query_embedding_spec=q_spec,
            embedding_space_mismatch=mismatch,
            reindex_recommended=mismatch,
            embedding_mode=emb_mode,
            fallback_reason=fb_reason,
        )
