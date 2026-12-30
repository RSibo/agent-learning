"""Offline Metabolism Loop: decay curves, ACT-R reinforcement, echo clusters, gists, dreaming & skills."""

from __future__ import annotations

import math
import re
import time
import uuid
from typing import Any, Optional

import numpy as np

from .config import SourcePrior, ValuePolicy
from .models import (
    GENRE_PRIORITY,
    TIER_ORDER,
    ChunkRecord,
    EmbeddingSpec,
    MemoryTier,
    ValueMetadata,
)
from .providers.factory import ProviderSuite
from .store import SidecarStore
from .vault import ReadOnlyObsidianVault

NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?%?")


def compute_genre_decay(age_days: float, prior: SourcePrior) -> float:
    """Compute base freshness retention in [prior.retention_floor, 1.0]."""
    age = max(0.0, float(age_days))
    if prior.decay_curve == "power_law":
        # Power-law decay calibrated so value ~= 0.5 at age == half_life_days
        raw = math.pow(1.0 + age / prior.half_life_days, -1.0)
    else:
        raw = math.pow(0.5, age / prior.half_life_days)
    return round(max(prior.retention_floor, min(1.0, raw)), 4)


def compute_actr_activation(
    citation_events: list[dict[str, Any]],
    now_epoch: int,
    prior: SourcePrior,
    cold_start_prior: float = 0.50,
    age_since_ingest_days: float = 0.0,
    cold_start_days: int = 30,
) -> float:
    """Compute normalized ACT-R citation-utility activation in [0, 1].

    Strict invariant: ONLY verified `citation_events` reinforce activation — raw retrieval hits never do.
    """
    if not citation_events:
        if age_since_ingest_days <= cold_start_days:
            return cold_start_prior
        # Gentle decay toward 0.15 if un-cited past cold-start window
        excess_days = max(0.0, age_since_ingest_days - cold_start_days)
        return round(max(0.12, cold_start_prior * math.pow(0.5, excess_days / max(60.0, prior.half_life_days * 0.5))), 4)

    d_exp = 0.35 if prior.decay_curve == "power_law" else 0.60
    trace_sum = 0.0
    for ev in citation_events:
        dt_days = max(0.25, (now_epoch - int(ev["created_at_epoch"])) / 86400.0)
        u_i = max(0.05, float(ev.get("utility_weight", 1.0)))
        trace_sum += u_i * math.pow(dt_days, -d_exp)
    # Map ACT-R log activation cleanly into [0, 1] via logistic transform
    raw_act = math.log(max(1e-6, trace_sum)) + 0.5
    prob = 1.0 / (1.0 + math.exp(-raw_act))
    return round(max(0.05, min(1.0, prob)), 4)


def simulate_decay_curve_points(
    prior: SourcePrior,
    horizon_days: int = 1825,
    steps: int = 60,
    citation_days: list[float] | None = None,
) -> list[dict[str, float]]:
    """Generate curve points for Module 2 (Decay Sculptor) with optional '+ Simulate Citation Event' spikes."""
    cites = sorted(d for d in (citation_days or []) if 0 <= d <= horizon_days)
    points: list[dict[str, float]] = []
    for i in range(steps + 1):
        day = (i / steps) * horizon_days
        base = compute_genre_decay(day, prior)
        boost = 0.0
        for c_day in cites:
            if day >= c_day:
                elapsed = max(0.5, day - c_day)
                d_exp = 0.35 if prior.decay_curve == "power_law" else 0.55
                boost += 0.24 * math.pow(1.0 + elapsed / 90.0, -d_exp)
        effective = min(1.0, max(prior.retention_floor, base + boost))
        points.append({"day": round(day, 1), "base": round(base, 4), "reinforced": round(effective, 4)})
    return points


METRIC_FAITH_RE = re.compile(r"(?:[+\-]?\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|x|×)|0\.\d{2,3})", re.IGNORECASE)


URL_RE = re.compile(r"https?://\S+|vault://\S+", re.IGNORECASE)


def compute_gist_faithfulness(source_text: str, gist_text: str) -> float:
    """Numeric/metric preservation gate checking that gist numbers are grounded in source_text."""
    # Strip header/provenance URI lines so arXiv IDs or dates in URLs aren't treated as body stats
    gist_body_lines = [
        line
        for line in gist_text.splitlines()
        if not line.startswith(("[WARM GIST", "Source:", "- Provenance:", "Provenance:"))
    ]
    cleaned_gist = URL_RE.sub("", "\n".join(gist_body_lines))
    cleaned_source = URL_RE.sub("", source_text)

    source_nums = {n.replace(",", "") for n in NUMERIC_TOKEN_RE.findall(cleaned_source)}
    gist_nums = {n.replace(",", "") for n in NUMERIC_TOKEN_RE.findall(cleaned_gist)}
    source_metrics = {m.replace(",", "").lower().replace(" ", "") for m in METRIC_FAITH_RE.findall(cleaned_source)}
    gist_metrics = {m.replace(",", "").lower().replace(" ", "") for m in METRIC_FAITH_RE.findall(cleaned_gist)}

    # Precision: every number cited in the gist body must exist in the source (no hallucinations)
    if gist_nums:
        precision = sum(1 for n in gist_nums if n in source_nums) / len(gist_nums)
    else:
        precision = 1.0

    # Recall on quantitative benchmark metrics (if source contains % / x / decimal metrics)
    if source_metrics:
        covered = sum(1 for m in source_metrics if m in gist_metrics)
        metric_recall = min(1.0, covered / min(2, len(source_metrics)))
    else:
        metric_recall = 1.0

    return round(0.75 * precision + 0.25 * metric_recall, 4)


def compute_unique_delta_pct(anchor_text: str, derivative_text: str) -> float:
    """Estimate % of content vocabulary in a derivative chunk not present in its canonical anchor."""
    a_words = {w for w in re.findall(r"[a-z0-9]{4,}", anchor_text.lower())}
    d_words = {w for w in re.findall(r"[a-z0-9]{4,}", derivative_text.lower())}
    if not d_words:
        return 0.0
    novel = d_words - a_words
    return round((len(novel) / len(d_words)) * 100.0, 1)


def _elect_canonical_anchor(members: list[ChunkRecord]) -> ChunkRecord:
    """Elect one Canonical Anchor: highest genre priority -> authority -> earliest publication."""
    return sorted(
        members,
        key=lambda c: (
            -GENRE_PRIORITY.get(c.metadata.source_genre, 0),
            -c.metadata.authority_score,
            c.metadata.published_at_epoch,
            c.metadata.chunk_id,
        ),
    )[0]


def _content_terms(chunk: ChunkRecord) -> set[str]:
    from .providers.local_zero_key import STOPWORDS

    return {
        w
        for w in re.findall(r"[a-z0-9]{3,}", f"{chunk.title} {chunk.content}".lower())
        if w not in STOPWORDS
    }


def detect_echo_clusters(
    chunks: list[ChunkRecord],
    vectors: dict[str, np.ndarray],
    cosine_threshold: float,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Cluster near-duplicate chunks strictly within ONE embedding space & elect Canonical Anchors.

    Combines in-space cosine similarity with asymmetric Szymkiewicz-Simpson containment when
    cosine clears the base semantic floor (>= 0.42), capturing short derivative blog recaps of
    longer primary academic papers without false positives on unrelated notes.
    """
    by_id = {c.metadata.chunk_id: c for c in chunks}
    ids = [c.metadata.chunk_id for c in chunks if c.metadata.chunk_id in vectors]
    terms_map = {cid: _content_terms(by_id[cid]) for cid in ids}
    adj: dict[str, set[str]] = {cid: set() for cid in ids}
    pair_scores: dict[tuple[str, str], float] = {}

    if len(ids) >= 2:
        mat = np.stack([vectors[cid] for cid in ids], axis=0)
        sim = mat @ mat.T
        n = len(ids)
        for i in range(n):
            for j in range(i + 1, n):
                cos_val = float(sim[i, j])
                echo_val = cos_val
                if cos_val >= 0.42:
                    ta, tb = terms_map[ids[i]], terms_map[ids[j]]
                    contain = len(ta & tb) / max(1, min(len(ta), len(tb)))
                    echo_val = max(cos_val, 0.25 * cos_val + 0.75 * contain)
                pair_scores[(ids[i], ids[j])] = echo_val
                pair_scores[(ids[j], ids[i])] = echo_val
                if echo_val >= cosine_threshold:
                    adj[ids[i]].add(ids[j])
                    adj[ids[j]].add(ids[i])

    visited: set[str] = set()
    assignments: dict[str, dict[str, Any]] = {}
    clusters_summary: list[dict[str, Any]] = []
    cluster_idx = 0

    for cid in sorted(by_id.keys()):
        if cid in visited:
            continue
        if cid not in adj:
            visited.add(cid)
            cluster_idx += 1
            cluster_id = f"cluster-{cluster_idx:03d}"
            assignments[cid] = {
                "echo_cluster_id": cluster_id,
                "is_canonical": True,
                "unique_delta_pct": 100.0,
            }
            continue

        # BFS component
        comp: list[str] = []
        queue = [cid]
        visited.add(cid)
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        cluster_idx += 1
        cluster_id = f"cluster-{cluster_idx:03d}"
        members = [by_id[m] for m in comp]
        anchor = _elect_canonical_anchor(members)
        derivatives_info: list[dict[str, Any]] = []

        for m in members:
            is_canon = m.metadata.chunk_id == anchor.metadata.chunk_id
            delta_pct = (
                100.0
                if is_canon
                else compute_unique_delta_pct(anchor.content, m.content)
            )
            assignments[m.metadata.chunk_id] = {
                "echo_cluster_id": cluster_id,
                "is_canonical": is_canon,
                "unique_delta_pct": delta_pct,
            }
            if not is_canon:
                sim_val = pair_scores.get(
                    (anchor.metadata.chunk_id, m.metadata.chunk_id),
                    (
                        float(np.dot(vectors[anchor.metadata.chunk_id], vectors[m.metadata.chunk_id]))
                        if anchor.metadata.chunk_id in vectors and m.metadata.chunk_id in vectors
                        else 0.0
                    ),
                )
                derivatives_info.append(
                    {
                        "chunk_id": m.metadata.chunk_id,
                        "title": m.title,
                        "source_genre": m.metadata.source_genre,
                        "similarity_to_anchor": round(sim_val, 3),
                        "unique_delta_pct": delta_pct,
                        "token_count": m.metadata.token_count,
                    }
                )

        clusters_summary.append(
            {
                "echo_cluster_id": cluster_id,
                "size": len(members),
                "anchor": {
                    "chunk_id": anchor.metadata.chunk_id,
                    "title": anchor.title,
                    "source_genre": anchor.metadata.source_genre,
                    "authority_score": anchor.metadata.authority_score,
                    "token_count": anchor.metadata.token_count,
                },
                "derivatives": derivatives_info,
                "redundant_tokens_savable": sum(d["token_count"] for d in derivatives_info),
            }
        )

    clusters_summary.sort(key=lambda c: (-c["size"], c["echo_cluster_id"]))
    return assignments, clusters_summary


class MetabolismEngine:
    """Orchestrates ingest, offline forgetting metabolism, epistemic supersession, and sleep/dream cycles."""

    def __init__(
        self,
        store: SidecarStore,
        providers: ProviderSuite,
        policy: ValuePolicy,
    ) -> None:
        self.store = store
        self.providers = providers
        self.policy = policy

    def ingest_vault(
        self,
        vault: ReadOnlyObsidianVault,
        now_epoch: Optional[int] = None,
        clear_existing: bool = False,
    ) -> dict[str, Any]:
        """Read-only ingest of local Obsidian notes into sidecar store with novelty & tagged embeddings."""
        ts = now_epoch or int(time.time())
        if clear_existing:
            self.store.clear_chunks()

        raw_chunks = vault.load_chunks(self.policy)
        existing_map = {c.metadata.chunk_id: c for c in self.store.list_chunks()}
        texts_to_embed: dict[str, str] = {}
        ingested_records: list[ChunkRecord] = []

        for raw in raw_chunks:
            prev = existing_map.get(raw.chunk_id)
            assessment = self.providers.score_novelty_and_density(raw.title, raw.content)
            # Preserve existing telemetry if re-ingesting
            utility = (
                prev.metadata.utility_ema
                if prev is not None
                else self.policy.metabolism.utility_reinforcement.cold_start_prior
            )
            meta = ValueMetadata(
                chunk_id=raw.chunk_id,
                source_genre=raw.source_genre,
                published_at_epoch=raw.published_at_epoch,
                token_count=raw.token_count,
                authority_score=raw.authority_score,
                parametric_novelty=assessment.parametric_novelty,
                info_density=assessment.info_density,
                echo_cluster_id=prev.metadata.echo_cluster_id if prev else None,
                is_canonical=prev.metadata.is_canonical if prev else True,
                superseded_by=prev.metadata.superseded_by if prev else None,
                utility_ema=utility,
                memory_tier=prev.metadata.memory_tier if prev else "hot",
                gist_text=prev.metadata.gist_text if prev else None,
            )
            rec = ChunkRecord(
                metadata=meta,
                doc_id=raw.doc_id,
                rel_path=raw.rel_path,
                title=raw.title,
                content=raw.content,
                tags=raw.tags,
                supersedes_targets=raw.supersedes_targets,
                provenance_uri=raw.provenance_uri,
                novelty_mode=assessment.mode,
                gist_mode=prev.gist_mode if prev else None,
                fallback_reason=assessment.fallback_reason,
                ingested_at_epoch=prev.ingested_at_epoch if prev else ts,
                citation_count=prev.citation_count if prev else 0,
                last_cited_at_epoch=prev.last_cited_at_epoch if prev else None,
                unique_delta_pct=prev.unique_delta_pct if prev else 100.0,
                gist_faithfulness=prev.gist_faithfulness if prev else None,
                retention_score=prev.retention_score if prev else 0.75,
                sleeping_beauty_protected=prev.sleeping_beauty_protected if prev else False,
            )
            self.store.upsert_chunk(rec)
            ingested_records.append(rec)
            texts_to_embed[raw.chunk_id] = f"{raw.title}\n{raw.content}"

        emb_result = self.providers.embed_documents(texts_to_embed)
        self.store.upsert_embeddings(emb_result.spec, emb_result.vectors)

        # Wire explicit frontmatter `supersedes` edges into the epistemic provenance graph
        edges_wired = self._sync_epistemic_edges(ingested_records, emb_result.vectors)

        return {
            "ingested_chunks": len(ingested_records),
            "embedding_spec": emb_result.spec.to_dict(),
            "embedding_mode": emb_result.mode,
            "fallback_reason": emb_result.fallback_reason,
            "epistemic_edges_detected": edges_wired,
        }

    def _sync_epistemic_edges(
        self, chunks: list[ChunkRecord], vectors: dict[str, np.ndarray]
    ) -> int:
        by_doc: dict[str, list[ChunkRecord]] = {}
        for c in chunks:
            by_doc.setdefault(c.doc_id, []).append(c)
        count = 0
        # 1. Explicit frontmatter supersedes links -> verified deterministic edges
        for src in chunks:
            for target_doc_id in src.supersedes_targets:
                for tgt in by_doc.get(target_doc_id, []):
                    if tgt.metadata.chunk_id == src.metadata.chunk_id:
                        continue
                    self.store.upsert_epistemic_edge(
                        source_chunk_id=src.metadata.chunk_id,
                        target_chunk_id=tgt.metadata.chunk_id,
                        relation="supersedes",
                        confidence=1.0,
                        verified=True,
                        rationale=f"Explicit frontmatter `supersedes: {target_doc_id}` declaration.",
                    )
                    count += 1

        # 2. Automatic candidate conflict detection: newer high-authority paper overlapping old legacy note (>540d apart)
        for newer in chunks:
            if newer.metadata.chunk_id not in vectors:
                continue
            for older in chunks:
                if older.metadata.chunk_id not in vectors or older.doc_id == newer.doc_id:
                    continue
                age_gap_days = (newer.metadata.published_at_epoch - older.metadata.published_at_epoch) / 86400.0
                if age_gap_days < 540:
                    continue
                sim = float(np.dot(vectors[newer.metadata.chunk_id], vectors[older.metadata.chunk_id]))
                older_legacy_cue = any(
                    k in older.content.lower() or k in older.title.lower()
                    for k in ("superseded", "4k", "4,096", "legacy", "deprecated", "top-3", "outdated")
                )
                if sim >= 0.42 and older_legacy_cue and newer.metadata.authority_score >= 0.75:
                    self.store.upsert_epistemic_edge(
                        source_chunk_id=newer.metadata.chunk_id,
                        target_chunk_id=older.metadata.chunk_id,
                        relation="supersedes",
                        confidence=round(min(0.94, 0.55 + sim * 0.45), 3),
                        verified=False,
                        rationale=f"Temporal drift candidate ({int(age_gap_days)}d newer, sim={sim:.2f}, legacy claim cues).",
                    )
                    count += 1
        return count

    def _select_clustering_vectors(self) -> tuple[Optional[EmbeddingSpec], dict[str, np.ndarray]]:
        active_spec = self.providers.active_embedding_spec
        vecs = self.store.load_embeddings_for_spec(active_spec)
        if vecs:
            return active_spec, vecs
        indexed = self.store.list_indexed_embedding_specs()
        if not indexed:
            return None, {}
        first = indexed[0]
        fallback_spec = EmbeddingSpec(
            provider=first["provider"], model=first["model"], dims=int(first["dims"])
        )
        return fallback_spec, self.store.load_embeddings_for_spec(fallback_spec)

    def run_metabolism(
        self,
        policy: Optional[ValuePolicy] = None,
        now_epoch: Optional[int] = None,
        dry_run: bool = False,
        stage_cold_for_approval: bool = True,
    ) -> dict[str, Any]:
        """Run the full Offline Metabolism pass (echo clustering, retention scoring, tier transitions, gists)."""
        pol = policy or self.policy
        ts = now_epoch or int(time.time())
        run_id = f"metab-{uuid.uuid4().hex[:10]}"
        chunks = self.store.list_chunks()
        if not chunks:
            return {"run_id": run_id, "dry_run": dry_run, "transitions": [], "tier_counts": {}}

        cluster_spec, vectors = self._select_clustering_vectors()
        assignments, clusters_summary = detect_echo_clusters(
            chunks, vectors, pol.metabolism.echo_cluster_cosine_threshold
        )

        # Build verified supersession map
        verified_supersessions: dict[str, str] = {}
        for edge in self.store.list_epistemic_edges():
            if edge["relation"] == "supersedes" and edge["verified"]:
                verified_supersessions[edge["target_chunk_id"]] = edge["source_chunk_id"]

        sb_cfg = pol.metabolism.sleeping_beauty_guardrail
        th = pol.metabolism.tier_thresholds
        util_cfg = pol.metabolism.utility_reinforcement

        transitions: list[dict[str, Any]] = []
        tier_counts: dict[str, int] = {"hot": 0, "warm_gist": 0, "cold": 0, "tombstone": 0}
        gist_faithfulness_scores: list[float] = []

        for chunk in chunks:
            cid = chunk.metadata.chunk_id
            prev_state = self.store._snapshot_chunk_state(chunk)
            prior = pol.source_priors[chunk.metadata.source_genre]
            age_days = max(0.0, (ts - chunk.metadata.published_at_epoch) / 86400.0)
            freshness = compute_genre_decay(age_days, prior)

            cites = self.store.get_citation_events(cid)
            ingest_age = max(0.0, (ts - chunk.ingested_at_epoch) / 86400.0)
            actr_util = compute_actr_activation(
                cites,
                now_epoch=ts,
                prior=prior,
                cold_start_prior=util_cfg.cold_start_prior,
                age_since_ingest_days=ingest_age,
                cold_start_days=util_cfg.cold_start_days,
            )
            effective_utility = 0.5 * chunk.metadata.utility_ema + 0.5 * actr_util

            assign = assignments.get(
                cid, {"echo_cluster_id": None, "is_canonical": True, "unique_delta_pct": 100.0}
            )
            is_canonical = bool(assign["is_canonical"])
            superseded_by = verified_supersessions.get(cid)

            # Intrinsic + dynamic retention score
            base_ret = (
                0.34 * chunk.metadata.parametric_novelty
                + 0.28 * chunk.metadata.authority_score
                + 0.14 * chunk.metadata.info_density
                + 0.12 * freshness
                + 0.12 * effective_utility
            )

            reasons: list[str] = []
            mult = 1.0
            mastery_score = 1.0 - chunk.metadata.parametric_novelty
            if mastery_score >= pol.metabolism.parametric_mastery_prune_above:
                mult *= 0.45
                reasons.append(f"High LLM mastery ({mastery_score:.2f} >= {pol.metabolism.parametric_mastery_prune_above:.2f})")
            if not is_canonical:
                mult *= pol.metabolism.derivative_penalty_multiplier
                reasons.append(f"Derivative echo ({pol.metabolism.derivative_penalty_multiplier:.2f}x)")
            if superseded_by:
                mult *= 0.35
                reasons.append(f"Superseded by {superseded_by}")

            retention = round(max(0.0, min(1.0, base_ret * mult)), 4)

            if retention >= th.hot_min_retention:
                target_tier: MemoryTier = "hot"
            elif retention >= th.warm_gist_min_retention:
                target_tier = "warm_gist"
            elif retention >= th.cold_archive_min_retention:
                target_tier = "cold"
            else:
                target_tier = "tombstone"

            # Guardrail: Sleeping Beauty protection (high authority + high novelty never drops below protected_min_tier)
            sb_protected = False
            if (
                sb_cfg.enabled
                and chunk.metadata.authority_score >= sb_cfg.min_authority
                and chunk.metadata.parametric_novelty >= sb_cfg.min_novelty
                and TIER_ORDER[target_tier] < TIER_ORDER[sb_cfg.protected_min_tier]
            ):
                target_tier = sb_cfg.protected_min_tier
                sb_protected = True
                reasons.append(f"Sleeping Beauty guardrail clamped >= {sb_cfg.protected_min_tier}")

            # Generate Warm Gist card if entering/in warm_gist (or if missing) with Faithfulness Gate
            gist_text = chunk.metadata.gist_text
            gist_mode = chunk.gist_mode
            gist_faith = chunk.gist_faithfulness
            fallback_reason = chunk.fallback_reason

            if target_tier in ("warm_gist", "hot", "cold", "tombstone") and gist_text is None:
                gist_out = self.providers.build_warm_gist(
                    chunk.title, chunk.content, chunk.provenance_uri
                )
                faith = compute_gist_faithfulness(chunk.content, gist_out.gist_text)
                gist_faithfulness_scores.append(faith)
                if faith >= pol.metabolism.gist_compression.min_faithfulness:
                    gist_text = gist_out.gist_text
                    gist_mode = gist_out.mode
                    gist_faith = faith
                    if gist_out.fallback_reason:
                        fallback_reason = gist_out.fallback_reason
                else:
                    # Gist faithfulness gate failed -> refuse lossy compression, keep Hot!
                    if target_tier == "warm_gist":
                        target_tier = "hot"
                        reasons.append(
                            f"Gist faithfulness gate blocked compression ({faith:.2f} < {pol.metabolism.gist_compression.min_faithfulness:.2f})"
                        )

            prev_tier = chunk.metadata.memory_tier
            requires_approval = (
                stage_cold_for_approval
                and not dry_run
                and target_tier in ("cold", "tombstone")
                and prev_tier in ("hot", "warm_gist")
            )

            # While awaiting human approval for Cold/Tombstone archiving, safely consolidate Hot -> Warm Gist
            if requires_approval and prev_tier == "hot" and gist_text is not None:
                planned_tier: MemoryTier = "warm_gist"
            else:
                planned_tier = prev_tier if requires_approval else target_tier
            tier_counts[target_tier] += 1

            new_state = {
                "memory_tier": target_tier,
                "gist_text": gist_text,
                "gist_mode": gist_mode,
                "gist_faithfulness": gist_faith,
                "fallback_reason": fallback_reason,
                "retention_score": retention,
                "sleeping_beauty_protected": sb_protected,
                "echo_cluster_id": assign["echo_cluster_id"],
                "is_canonical": is_canonical,
                "unique_delta_pct": float(assign["unique_delta_pct"]),
                "superseded_by": superseded_by,
            }

            reason_str = "; ".join(reasons) if reasons else f"Retention score {retention:.2f}"
            transition_record = {
                "chunk_id": cid,
                "title": chunk.title,
                "prev_tier": prev_tier,
                "proposed_tier": target_tier,
                "applied_tier": planned_tier,
                "retention_score": retention,
                "sleeping_beauty_protected": sb_protected,
                "requires_approval": requires_approval,
                "reason": reason_str,
            }

            if not dry_run:
                # Always update cluster, retention, supersession, gist metadata
                chunk.metadata.echo_cluster_id = assign["echo_cluster_id"]
                chunk.metadata.is_canonical = is_canonical
                chunk.unique_delta_pct = float(assign["unique_delta_pct"])
                chunk.metadata.superseded_by = superseded_by
                chunk.retention_score = retention
                chunk.sleeping_beauty_protected = sb_protected
                chunk.metadata.gist_text = gist_text
                chunk.gist_mode = gist_mode
                chunk.gist_faithfulness = gist_faith
                chunk.fallback_reason = fallback_reason
                chunk.metadata.memory_tier = planned_tier
                self.store.upsert_chunk(chunk)

                if target_tier != prev_tier:
                    action = (
                        "metabolism_demote"
                        if TIER_ORDER[target_tier] < TIER_ORDER[prev_tier]
                        else "metabolism_promote"
                    )
                    audit_id = self.store.record_audit_transition(
                        run_id=run_id,
                        chunk_id=cid,
                        action=action,
                        prev_state=prev_state,
                        new_state=new_state,
                        reason=reason_str,
                        status="pending_approval" if requires_approval else "applied",
                        approved_by=None if requires_approval else "policy_auto",
                    )
                    transition_record["audit_id"] = audit_id

            if target_tier != prev_tier or requires_approval:
                transitions.append(transition_record)

        avg_faith = (
            round(sum(gist_faithfulness_scores) / len(gist_faithfulness_scores), 4)
            if gist_faithfulness_scores
            else 1.0
        )

        return {
            "run_id": run_id,
            "dry_run": dry_run,
            "clustering_embedding_spec": cluster_spec.to_dict() if cluster_spec else None,
            "tier_counts": tier_counts,
            "transition_count": len(transitions),
            "pending_approval_count": sum(1 for t in transitions if t["requires_approval"]),
            "transitions": transitions,
            "clusters": clusters_summary,
            "avg_gist_faithfulness": avg_faith,
        }

    def run_sleep_dream_cycle(self, max_dreams: int = 3) -> dict[str, Any]:
        """Run Sleep-Time Compute: cross-domain Dreaming + contrastive Procedural Skill distillation."""
        chunks = self.store.list_chunks()
        canonical_high = sorted(
            [
                c
                for c in chunks
                if c.metadata.is_canonical
                and c.metadata.memory_tier in ("hot", "warm_gist")
                and c.metadata.parametric_novelty >= 0.55
            ],
            key=lambda c: (-c.metadata.authority_score, -c.metadata.parametric_novelty),
        )
        sleeping_beauties = [c for c in canonical_high if c.citation_count == 0 or c.sleeping_beauty_protected]
        pillars = [c for c in canonical_high if c not in sleeping_beauties] or canonical_high

        # Pair sparse knowledge islands (Core Pillar x Sleeping Beauty from different clusters)
        dreams: list[dict[str, Any]] = []
        used_pairs: set[tuple[str, str]] = set()
        fallback_reason: Optional[str] = None
        comp_mode = self.providers.intelligence.provenance_mode

        for sb in sleeping_beauties:
            for pil in pillars:
                if len(dreams) >= max_dreams:
                    break
                if sb.metadata.chunk_id == pil.metadata.chunk_id:
                    continue
                if (
                    sb.metadata.echo_cluster_id
                    and sb.metadata.echo_cluster_id == pil.metadata.echo_cluster_id
                ):
                    continue
                pair_key = tuple(sorted((sb.metadata.chunk_id, pil.metadata.chunk_id)))
                if pair_key in used_pairs:
                    continue
                used_pairs.add(pair_key)
                out = self.providers.synthesize_dream(pil.to_dict(), sb.to_dict())
                comp_mode = out.mode
                if out.fallback_reason:
                    fallback_reason = out.fallback_reason
                dreams.append(
                    {
                        "title": out.title,
                        "synthesis_question": out.synthesis_question,
                        "hypothesis": out.hypothesis,
                        "source_chunk_ids": out.source_chunk_ids,
                        "computation_mode": out.mode,
                        "fallback_reason": out.fallback_reason,
                    }
                )
                break

        # Contrastive Procedural Skill Distillation (High-Value Canonical vs Echo/Noise Magnets)
        noise_chunks = [
            c
            for c in chunks
            if (not c.metadata.is_canonical) or c.metadata.parametric_novelty < 0.35
        ]
        skill_draft = self.providers.distill_skill(
            [c.to_dict() for c in canonical_high[:3]],
            [c.to_dict() for c in noise_chunks[:3]],
        )
        comp_mode = skill_draft.mode
        if skill_draft.fallback_reason:
            fallback_reason = skill_draft.fallback_reason

        staged_skill = self.store.upsert_skill_card(
            skill_id=skill_draft.skill_id,
            title=skill_draft.title,
            trigger_pattern=skill_draft.trigger_pattern,
            steps_markdown=skill_draft.steps_markdown,
            evidence_chunk_ids=skill_draft.evidence_chunk_ids,
            status="staged",
            computation_mode=skill_draft.mode,
            fallback_reason=skill_draft.fallback_reason,
        )

        digest = self.store.save_sleep_digest(
            computation_mode=comp_mode,
            provider=self.providers.intelligence.provider_name,
            model=self.providers.intelligence.model_name,
            fallback_reason=fallback_reason,
            summary={
                "dreams": dreams,
                "staged_skill_id": staged_skill["skill_id"],
                "core_pillars_sampled": len(pillars),
                "sleeping_beauties_rehearsed": len(dreams),
                "noise_magnets_contrasted": len(noise_chunks),
            },
        )
        return {"digest": digest, "staged_skill": staged_skill}
