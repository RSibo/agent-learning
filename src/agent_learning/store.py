"""Isolated SQLite + FTS5 BM25 sidecar store with strict embedding-space tagging and rollback logs."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from .models import (
    ChunkRecord,
    EmbeddingSpec,
    EpistemicRelation,
    MemoryTier,
    ProvenanceMode,
    SkillStatus,
    ValueMetadata,
)
from .vault import assert_sidecar_outside_vault


class EmbeddingSpaceMismatchError(ValueError):
    """Raised if raw vector similarity is attempted across incompatible (provider, model, dims)."""


def _fts_query_escape(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", query.lower())
    # Drop single-character noise and deduplicate while preserving order
    seen: set[str] = set()
    clean: list[str] = []
    for tok in tokens:
        if len(tok) < 2 or tok in seen:
            continue
        seen.add(tok)
        clean.append(f'"{tok}"')
    return " OR ".join(clean[:24])


class SidecarStore:
    """SQLite sidecar database storing chunk metadata, FTS5 BM25, tagged vectors, and audit logs."""

    def __init__(self, db_path: str | Path, vault_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        if vault_path is not None:
            assert_sidecar_outside_vault(self.db_path, vault_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source_genre TEXT NOT NULL,
                published_at_epoch INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                authority_score REAL NOT NULL,
                parametric_novelty REAL NOT NULL,
                info_density REAL NOT NULL,
                echo_cluster_id TEXT,
                is_canonical INTEGER NOT NULL DEFAULT 1,
                superseded_by TEXT,
                utility_ema REAL NOT NULL DEFAULT 0.50,
                memory_tier TEXT NOT NULL DEFAULT 'hot',
                gist_text TEXT,
                tags_json TEXT NOT NULL DEFAULT '[]',
                supersedes_json TEXT NOT NULL DEFAULT '[]',
                provenance_uri TEXT NOT NULL DEFAULT '',
                novelty_mode TEXT NOT NULL DEFAULT 'heuristic_offline',
                gist_mode TEXT,
                fallback_reason TEXT,
                ingested_at_epoch INTEGER NOT NULL,
                citation_count INTEGER NOT NULL DEFAULT 0,
                last_cited_at_epoch INTEGER,
                unique_delta_pct REAL NOT NULL DEFAULT 100.0,
                gist_faithfulness REAL,
                retention_score REAL NOT NULL DEFAULT 0.75,
                sleeping_beauty_protected INTEGER NOT NULL DEFAULT 0
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                title,
                content,
                gist_text,
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector_blob BLOB NOT NULL,
                created_at_epoch INTEGER NOT NULL,
                PRIMARY KEY (chunk_id, provider, model, dims),
                FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS citation_events (
                event_id TEXT PRIMARY KEY,
                chunk_id TEXT NOT NULL,
                query TEXT NOT NULL,
                task_mode TEXT NOT NULL,
                utility_weight REAL NOT NULL DEFAULT 1.0,
                created_at_epoch INTEGER NOT NULL,
                FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS retrieval_events (
                event_id TEXT PRIMARY KEY,
                chunk_id TEXT NOT NULL,
                query TEXT NOT NULL,
                task_mode TEXT NOT NULL,
                was_cited INTEGER NOT NULL DEFAULT 0,
                created_at_epoch INTEGER NOT NULL,
                FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS epistemic_edges (
                edge_id TEXT PRIMARY KEY,
                source_chunk_id TEXT NOT NULL,
                target_chunk_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.85,
                verified INTEGER NOT NULL DEFAULT 0,
                rationale TEXT NOT NULL DEFAULT '',
                created_at_epoch INTEGER NOT NULL,
                UNIQUE (source_chunk_id, target_chunk_id, relation)
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                audit_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                action TEXT NOT NULL,
                prev_tier TEXT NOT NULL,
                new_tier TEXT NOT NULL,
                prev_state_json TEXT NOT NULL,
                new_state_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'applied',
                approved_by TEXT,
                created_at_epoch INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sleep_digests (
                digest_id TEXT PRIMARY KEY,
                created_at_epoch INTEGER NOT NULL,
                computation_mode TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                fallback_reason TEXT,
                summary_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS skill_cards (
                skill_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'staged',
                trigger_pattern TEXT NOT NULL,
                steps_markdown TEXT NOT NULL,
                evidence_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
                computation_mode TEXT NOT NULL DEFAULT 'heuristic_offline',
                fallback_reason TEXT,
                created_at_epoch INTEGER NOT NULL,
                updated_at_epoch INTEGER NOT NULL
            );
            """
        )
        self._conn.commit()

    def clear_chunks(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks_fts")
            self._conn.execute("DELETE FROM embeddings")
            self._conn.execute("DELETE FROM chunks")

    def upsert_chunk(self, record: ChunkRecord) -> None:
        m = record.metadata
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, rel_path, title, content, source_genre,
                    published_at_epoch, token_count, authority_score, parametric_novelty,
                    info_density, echo_cluster_id, is_canonical, superseded_by,
                    utility_ema, memory_tier, gist_text, tags_json, supersedes_json,
                    provenance_uri, novelty_mode, gist_mode, fallback_reason,
                    ingested_at_epoch, citation_count, last_cited_at_epoch,
                    unique_delta_pct, gist_faithfulness, retention_score,
                    sleeping_beauty_protected
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    doc_id=excluded.doc_id,
                    rel_path=excluded.rel_path,
                    title=excluded.title,
                    content=excluded.content,
                    source_genre=excluded.source_genre,
                    published_at_epoch=excluded.published_at_epoch,
                    token_count=excluded.token_count,
                    authority_score=excluded.authority_score,
                    parametric_novelty=excluded.parametric_novelty,
                    info_density=excluded.info_density,
                    echo_cluster_id=excluded.echo_cluster_id,
                    is_canonical=excluded.is_canonical,
                    superseded_by=excluded.superseded_by,
                    utility_ema=excluded.utility_ema,
                    memory_tier=excluded.memory_tier,
                    gist_text=excluded.gist_text,
                    tags_json=excluded.tags_json,
                    supersedes_json=excluded.supersedes_json,
                    provenance_uri=excluded.provenance_uri,
                    novelty_mode=excluded.novelty_mode,
                    gist_mode=excluded.gist_mode,
                    fallback_reason=excluded.fallback_reason,
                    citation_count=excluded.citation_count,
                    last_cited_at_epoch=excluded.last_cited_at_epoch,
                    unique_delta_pct=excluded.unique_delta_pct,
                    gist_faithfulness=excluded.gist_faithfulness,
                    retention_score=excluded.retention_score,
                    sleeping_beauty_protected=excluded.sleeping_beauty_protected
                """,
                (
                    m.chunk_id,
                    record.doc_id,
                    record.rel_path,
                    record.title,
                    record.content,
                    m.source_genre,
                    m.published_at_epoch,
                    m.token_count,
                    m.authority_score,
                    m.parametric_novelty,
                    m.info_density,
                    m.echo_cluster_id,
                    1 if m.is_canonical else 0,
                    m.superseded_by,
                    m.utility_ema,
                    m.memory_tier,
                    m.gist_text,
                    json.dumps(record.tags),
                    json.dumps(record.supersedes_targets),
                    record.provenance_uri,
                    record.novelty_mode,
                    record.gist_mode,
                    record.fallback_reason,
                    record.ingested_at_epoch or int(time.time()),
                    record.citation_count,
                    record.last_cited_at_epoch,
                    record.unique_delta_pct,
                    record.gist_faithfulness,
                    record.retention_score,
                    1 if record.sleeping_beauty_protected else 0,
                ),
            )
            self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (m.chunk_id,))
            self._conn.execute(
                "INSERT INTO chunks_fts (chunk_id, title, content, gist_text) VALUES (?, ?, ?, ?)",
                (m.chunk_id, record.title, record.content, m.gist_text or ""),
            )

    def _row_to_chunk(self, row: sqlite3.Row) -> ChunkRecord:
        meta = ValueMetadata(
            chunk_id=row["chunk_id"],
            source_genre=row["source_genre"],
            published_at_epoch=row["published_at_epoch"],
            token_count=row["token_count"],
            authority_score=row["authority_score"],
            parametric_novelty=row["parametric_novelty"],
            info_density=row["info_density"],
            echo_cluster_id=row["echo_cluster_id"],
            is_canonical=bool(row["is_canonical"]),
            superseded_by=row["superseded_by"],
            utility_ema=row["utility_ema"],
            memory_tier=row["memory_tier"],
            gist_text=row["gist_text"],
        )
        return ChunkRecord(
            metadata=meta,
            doc_id=row["doc_id"],
            rel_path=row["rel_path"],
            title=row["title"],
            content=row["content"],
            tags=json.loads(row["tags_json"] or "[]"),
            supersedes_targets=json.loads(row["supersedes_json"] or "[]"),
            provenance_uri=row["provenance_uri"],
            novelty_mode=row["novelty_mode"],
            gist_mode=row["gist_mode"],
            fallback_reason=row["fallback_reason"],
            ingested_at_epoch=row["ingested_at_epoch"],
            citation_count=row["citation_count"],
            last_cited_at_epoch=row["last_cited_at_epoch"],
            unique_delta_pct=row["unique_delta_pct"],
            gist_faithfulness=row["gist_faithfulness"],
            retention_score=row["retention_score"],
            sleeping_beauty_protected=bool(row["sleeping_beauty_protected"]),
        )

    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        row = self._conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return self._row_to_chunk(row) if row else None

    def list_chunks(self, tiers: Iterable[MemoryTier] | None = None) -> list[ChunkRecord]:
        if tiers is not None:
            tier_list = list(tiers)
            if not tier_list:
                return []
            placeholders = ",".join("?" for _ in tier_list)
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE memory_tier IN ({placeholders}) ORDER BY chunk_id",
                tier_list,
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall()
        return [self._row_to_chunk(r) for r in rows]

    # --- Embedding storage tagged strictly with (provider, model, dims) ---

    def upsert_embeddings(self, spec: EmbeddingSpec, vectors: dict[str, np.ndarray]) -> None:
        now = int(time.time())
        with self._conn:
            for chunk_id, vec in vectors.items():
                arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                if arr.shape[0] != spec.dims:
                    raise EmbeddingSpaceMismatchError(
                        f"Vector dimension {arr.shape[0]} does not match EmbeddingSpec.dims={spec.dims}"
                    )
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                self._conn.execute(
                    """
                    INSERT INTO embeddings (chunk_id, provider, model, dims, vector_blob, created_at_epoch)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id, provider, model, dims) DO UPDATE SET
                        vector_blob=excluded.vector_blob,
                        created_at_epoch=excluded.created_at_epoch
                    """,
                    (chunk_id, spec.provider, spec.model, spec.dims, arr.tobytes(), now),
                )

    def load_embeddings_for_spec(self, spec: EmbeddingSpec) -> dict[str, np.ndarray]:
        """Load vectors strictly matching (provider, model, dims) — never mixes embedding spaces."""
        rows = self._conn.execute(
            """
            SELECT chunk_id, vector_blob
            FROM embeddings
            WHERE provider = ? AND model = ? AND dims = ?
            """,
            (spec.provider, spec.model, spec.dims),
        ).fetchall()
        result: dict[str, np.ndarray] = {}
        for row in rows:
            arr = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
            if arr.shape[0] == spec.dims:
                result[row["chunk_id"]] = arr
        return result

    def list_indexed_embedding_specs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT provider, model, dims, COUNT(*) as vector_count
            FROM embeddings
            GROUP BY provider, model, dims
            ORDER BY vector_count DESC, provider, model, dims
            """
        ).fetchall()
        return [
            {
                "provider": r["provider"],
                "model": r["model"],
                "dims": r["dims"],
                "vector_count": r["vector_count"],
            }
            for r in rows
        ]

    # --- SQLite FTS5 BM25 Lexical Search ---

    def bm25_search(
        self, query: str, tiers: Iterable[MemoryTier] | None = None, limit: int = 80
    ) -> list[tuple[str, float]]:
        """Return (chunk_id, positive_bm25_score) sorted highest-first."""
        fts_expr = _fts_query_escape(query)
        if not fts_expr:
            return []
        params: list[Any] = [fts_expr]
        tier_clause = ""
        if tiers is not None:
            tier_list = list(tiers)
            if not tier_list:
                return []
            placeholders = ",".join("?" for _ in tier_list)
            tier_clause = f"AND c.memory_tier IN ({placeholders})"
            params.extend(tier_list)
        params.append(limit)
        rows = self._conn.execute(
            f"""
            SELECT f.chunk_id, bm25(chunks_fts, 2.0, 1.0, 1.2) AS rank_score
            FROM chunks_fts f
            JOIN chunks c ON c.chunk_id = f.chunk_id
            WHERE chunks_fts MATCH ? {tier_clause}
            ORDER BY rank_score ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
        # SQLite bm25() returns negative scores (more negative = better match)
        return [(r["chunk_id"], max(0.0, -float(r["rank_score"]))) for r in rows]

    # --- Citation vs Retrieval Telemetry (ACT-R Citation-Only Reinforcement!) ---

    def log_retrieval_event(
        self, chunk_id: str, query: str, task_mode: str, was_cited: bool = False
    ) -> None:
        """Record retrieval exposure for Noise Magnet Ratio WITHOUT reinforcing utility_ema."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO retrieval_events (event_id, chunk_id, query, task_mode, was_cited, created_at_epoch)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), chunk_id, query, task_mode, 1 if was_cited else 0, int(time.time())),
            )

    def log_citation_event(
        self,
        chunk_id: str,
        query: str,
        task_mode: str,
        utility_weight: float = 1.0,
        ema_alpha: float = 0.20,
        timestamp_epoch: Optional[int] = None,
    ) -> float:
        """Record a verified cited-in-answer event and update utility_ema."""
        ts = timestamp_epoch or int(time.time())
        chunk = self.get_chunk(chunk_id)
        if chunk is None:
            raise KeyError(f"Unknown chunk_id: {chunk_id}")

        target = max(0.0, min(1.0, utility_weight))
        new_ema = round((1.0 - ema_alpha) * chunk.metadata.utility_ema + ema_alpha * target, 4)
        new_count = chunk.citation_count + 1

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO citation_events (event_id, chunk_id, query, task_mode, utility_weight, created_at_epoch)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), chunk_id, query, task_mode, target, ts),
            )
            self._conn.execute(
                """
                UPDATE chunks
                SET utility_ema = ?, citation_count = ?, last_cited_at_epoch = ?
                WHERE chunk_id = ?
                """,
                (new_ema, new_count, ts, chunk_id),
            )
        return new_ema

    def get_citation_events(self, chunk_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT event_id, chunk_id, query, task_mode, utility_weight, created_at_epoch
            FROM citation_events
            WHERE chunk_id = ?
            ORDER BY created_at_epoch ASC
            """,
            (chunk_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_retrieval_stats(self) -> dict[str, Any]:
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS total_retrieved,
                   SUM(CASE WHEN was_cited = 0 THEN 1 ELSE 0 END) AS uncited_count
            FROM retrieval_events
            """
        ).fetchone()
        total = int(row["total_retrieved"] or 0)
        uncited = int(row["uncited_count"] or 0)
        return {
            "total_retrieved": total,
            "uncited_count": uncited,
            "noise_magnet_ratio": round(uncited / total, 4) if total > 0 else 0.0,
        }

    # --- Epistemic Provenance Graph (Supersession / Refutation) ---

    def upsert_epistemic_edge(
        self,
        source_chunk_id: str,
        target_chunk_id: str,
        relation: EpistemicRelation,
        confidence: float = 0.85,
        verified: bool = False,
        rationale: str = "",
    ) -> str:
        edge_id = f"{source_chunk_id}::{relation}::{target_chunk_id}"
        now = int(time.time())
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO epistemic_edges (
                    edge_id, source_chunk_id, target_chunk_id, relation,
                    confidence, verified, rationale, created_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_chunk_id, target_chunk_id, relation) DO UPDATE SET
                    confidence=excluded.confidence,
                    verified=MAX(epistemic_edges.verified, excluded.verified),
                    rationale=excluded.rationale
                """,
                (
                    edge_id,
                    source_chunk_id,
                    target_chunk_id,
                    relation,
                    confidence,
                    1 if verified else 0,
                    rationale,
                    now,
                ),
            )
            if relation == "supersedes" and verified:
                self._conn.execute(
                    "UPDATE chunks SET superseded_by = ? WHERE chunk_id = ?",
                    (source_chunk_id, target_chunk_id),
                )
        return edge_id

    def set_edge_verified(self, edge_id: str, verified: bool) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM epistemic_edges WHERE edge_id = ?", (edge_id,)
        ).fetchone()
        if not row:
            raise KeyError(f"Unknown edge_id: {edge_id}")
        with self._conn:
            self._conn.execute(
                "UPDATE epistemic_edges SET verified = ? WHERE edge_id = ?",
                (1 if verified else 0, edge_id),
            )
            if row["relation"] == "supersedes":
                if verified:
                    self._conn.execute(
                        "UPDATE chunks SET superseded_by = ? WHERE chunk_id = ?",
                        (row["source_chunk_id"], row["target_chunk_id"]),
                    )
                else:
                    self._conn.execute(
                        "UPDATE chunks SET superseded_by = NULL WHERE chunk_id = ? AND superseded_by = ?",
                        (row["target_chunk_id"], row["source_chunk_id"]),
                    )
        updated = self._conn.execute(
            "SELECT * FROM epistemic_edges WHERE edge_id = ?", (edge_id,)
        ).fetchone()
        return dict(updated)

    def list_epistemic_edges(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM epistemic_edges ORDER BY verified DESC, confidence DESC, edge_id"
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Audit Log, Staged Cold Archive Approvals & Bit-Identical Rollback ---

    def _snapshot_chunk_state(self, chunk: ChunkRecord) -> dict[str, Any]:
        return {
            "memory_tier": chunk.metadata.memory_tier,
            "gist_text": chunk.metadata.gist_text,
            "gist_mode": chunk.gist_mode,
            "gist_faithfulness": chunk.gist_faithfulness,
            "fallback_reason": chunk.fallback_reason,
            "retention_score": chunk.retention_score,
            "sleeping_beauty_protected": chunk.sleeping_beauty_protected,
            "echo_cluster_id": chunk.metadata.echo_cluster_id,
            "is_canonical": chunk.metadata.is_canonical,
            "unique_delta_pct": chunk.unique_delta_pct,
            "superseded_by": chunk.metadata.superseded_by,
        }

    def record_audit_transition(
        self,
        run_id: str,
        chunk_id: str,
        action: str,
        prev_state: dict[str, Any],
        new_state: dict[str, Any],
        reason: str,
        status: str = "applied",
        approved_by: Optional[str] = None,
    ) -> str:
        audit_id = str(uuid.uuid4())
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_log (
                    audit_id, run_id, chunk_id, action, prev_tier, new_tier,
                    prev_state_json, new_state_json, reason, status, approved_by, created_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    run_id,
                    chunk_id,
                    action,
                    str(prev_state["memory_tier"]),
                    str(new_state["memory_tier"]),
                    json.dumps(prev_state, sort_keys=True),
                    json.dumps(new_state, sort_keys=True),
                    reason,
                    status,
                    approved_by,
                    int(time.time()),
                ),
            )
        return audit_id

    def list_audit_log(self, status: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM audit_log WHERE status = ? ORDER BY created_at_epoch DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM audit_log ORDER BY created_at_epoch DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def _apply_state_dict(self, chunk_id: str, state: dict[str, Any]) -> None:
        chunk = self.get_chunk(chunk_id)
        if chunk is None:
            raise KeyError(f"Unknown chunk_id: {chunk_id}")
        chunk.metadata.memory_tier = state["memory_tier"]
        chunk.metadata.gist_text = state["gist_text"]
        chunk.gist_mode = state.get("gist_mode")
        chunk.gist_faithfulness = state.get("gist_faithfulness")
        chunk.fallback_reason = state.get("fallback_reason")
        chunk.retention_score = float(state.get("retention_score", chunk.retention_score))
        chunk.sleeping_beauty_protected = bool(state.get("sleeping_beauty_protected", False))
        chunk.metadata.echo_cluster_id = state.get("echo_cluster_id")
        chunk.metadata.is_canonical = bool(state.get("is_canonical", True))
        chunk.unique_delta_pct = float(state.get("unique_delta_pct", 100.0))
        chunk.metadata.superseded_by = state.get("superseded_by")
        self.upsert_chunk(chunk)

    def approve_staged_transition(self, audit_id: str, approver: str = "human") -> dict[str, Any]:
        row = self._conn.execute("SELECT * FROM audit_log WHERE audit_id = ?", (audit_id,)).fetchone()
        if not row:
            raise KeyError(f"Unknown audit_id: {audit_id}")
        if row["status"] != "pending_approval":
            return dict(row)
        new_state = json.loads(row["new_state_json"])
        self._apply_state_dict(row["chunk_id"], new_state)
        with self._conn:
            self._conn.execute(
                "UPDATE audit_log SET status = 'applied', approved_by = ? WHERE audit_id = ?",
                (approver, audit_id),
            )
        return dict(
            self._conn.execute("SELECT * FROM audit_log WHERE audit_id = ?", (audit_id,)).fetchone()
        )

    def rollback_run(self, run_id: str) -> dict[str, Any]:
        """Bit-identically restore every chunk modified in a metabolism run."""
        rows = self._conn.execute(
            """
            SELECT * FROM audit_log
            WHERE run_id = ? AND status = 'applied'
            ORDER BY created_at_epoch DESC
            """,
            (run_id,),
        ).fetchall()
        restored_ids: list[str] = []
        for row in rows:
            prev_state = json.loads(row["prev_state_json"])
            self._apply_state_dict(row["chunk_id"], prev_state)
            restored_ids.append(row["chunk_id"])
            with self._conn:
                self._conn.execute(
                    "UPDATE audit_log SET status = 'rolled_back' WHERE audit_id = ?",
                    (row["audit_id"],),
                )
        return {"run_id": run_id, "restored_count": len(restored_ids), "chunk_ids": restored_ids}

    def restore_chunk(self, chunk_id: str, target_tier: MemoryTier = "hot") -> ChunkRecord:
        """Manually restore a demoted Cold/Tombstone chunk and log for RollbackRate telemetry."""
        chunk = self.get_chunk(chunk_id)
        if chunk is None:
            raise KeyError(f"Unknown chunk_id: {chunk_id}")
        prev_state = self._snapshot_chunk_state(chunk)
        chunk.metadata.memory_tier = target_tier
        self.upsert_chunk(chunk)
        new_state = self._snapshot_chunk_state(chunk)
        self.record_audit_transition(
            run_id=f"manual-restore-{uuid.uuid4().hex[:8]}",
            chunk_id=chunk_id,
            action="manual_restore",
            prev_state=prev_state,
            new_state=new_state,
            reason=f"Manual restoration to {target_tier}",
            status="applied",
            approved_by="human",
        )
        return chunk

    def get_rollback_rate(self) -> float:
        demoted = self._conn.execute(
            """
            SELECT COUNT(*) AS c FROM audit_log
            WHERE action = 'metabolism_demote' AND status IN ('applied', 'rolled_back')
              AND new_tier IN ('cold', 'tombstone')
            """
        ).fetchone()["c"]
        restored = self._conn.execute(
            """
            SELECT COUNT(*) AS c FROM audit_log
            WHERE (action = 'manual_restore' AND prev_tier IN ('cold', 'tombstone'))
               OR (action = 'metabolism_demote' AND status = 'rolled_back' AND new_tier IN ('cold', 'tombstone'))
            """
        ).fetchone()["c"]
        return round(float(restored) / float(demoted), 4) if demoted > 0 else 0.0

    # --- Sleep / Dream Digests & Procedural Skill Library ---

    def save_sleep_digest(
        self,
        computation_mode: ProvenanceMode,
        provider: str,
        model: str,
        summary: dict[str, Any],
        fallback_reason: Optional[str] = None,
    ) -> dict[str, Any]:
        digest_id = f"digest-{uuid.uuid4().hex[:10]}"
        now = int(time.time())
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO sleep_digests (
                    digest_id, created_at_epoch, computation_mode, provider, model, fallback_reason, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (digest_id, now, computation_mode, provider, model, fallback_reason, json.dumps(summary)),
            )
        return {
            "digest_id": digest_id,
            "created_at_epoch": now,
            "computation_mode": computation_mode,
            "provider": provider,
            "model": model,
            "fallback_reason": fallback_reason,
            "summary": summary,
        }

    def list_sleep_digests(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM sleep_digests ORDER BY created_at_epoch DESC LIMIT ?", (limit,)
        ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "digest_id": r["digest_id"],
                    "created_at_epoch": r["created_at_epoch"],
                    "computation_mode": r["computation_mode"],
                    "provider": r["provider"],
                    "model": r["model"],
                    "fallback_reason": r["fallback_reason"],
                    "summary": json.loads(r["summary_json"]),
                }
            )
        return out

    def upsert_skill_card(
        self,
        skill_id: str,
        title: str,
        trigger_pattern: str,
        steps_markdown: str,
        evidence_chunk_ids: list[str],
        status: SkillStatus = "staged",
        computation_mode: ProvenanceMode = "heuristic_offline",
        fallback_reason: Optional[str] = None,
    ) -> dict[str, Any]:
        now = int(time.time())
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO skill_cards (
                    skill_id, title, status, trigger_pattern, steps_markdown,
                    evidence_chunk_ids_json, computation_mode, fallback_reason,
                    created_at_epoch, updated_at_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill_id) DO UPDATE SET
                    title=excluded.title,
                    trigger_pattern=excluded.trigger_pattern,
                    steps_markdown=excluded.steps_markdown,
                    evidence_chunk_ids_json=excluded.evidence_chunk_ids_json,
                    computation_mode=excluded.computation_mode,
                    fallback_reason=excluded.fallback_reason,
                    updated_at_epoch=excluded.updated_at_epoch
                """,
                (
                    skill_id,
                    title,
                    status,
                    trigger_pattern,
                    steps_markdown,
                    json.dumps(evidence_chunk_ids),
                    computation_mode,
                    fallback_reason,
                    now,
                    now,
                ),
            )
        return self.get_skill_card(skill_id)  # type: ignore[return-value]

    def get_skill_card(self, skill_id: str) -> Optional[dict[str, Any]]:
        row = self._conn.execute("SELECT * FROM skill_cards WHERE skill_id = ?", (skill_id,)).fetchone()
        if not row:
            return None
        return {
            "skill_id": row["skill_id"],
            "title": row["title"],
            "status": row["status"],
            "trigger_pattern": row["trigger_pattern"],
            "steps_markdown": row["steps_markdown"],
            "evidence_chunk_ids": json.loads(row["evidence_chunk_ids_json"]),
            "computation_mode": row["computation_mode"],
            "fallback_reason": row["fallback_reason"],
            "created_at_epoch": row["created_at_epoch"],
            "updated_at_epoch": row["updated_at_epoch"],
        }

    def set_skill_status(self, skill_id: str, status: SkillStatus) -> dict[str, Any]:
        if self.get_skill_card(skill_id) is None:
            raise KeyError(f"Unknown skill_id: {skill_id}")
        with self._conn:
            self._conn.execute(
                "UPDATE skill_cards SET status = ?, updated_at_epoch = ? WHERE skill_id = ?",
                (status, int(time.time()), skill_id),
            )
        return self.get_skill_card(skill_id)  # type: ignore[return-value]

    def list_skill_cards(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT skill_id FROM skill_cards ORDER BY updated_at_epoch DESC"
        ).fetchall()
        return [self.get_skill_card(r["skill_id"]) for r in rows if self.get_skill_card(r["skill_id"])]
