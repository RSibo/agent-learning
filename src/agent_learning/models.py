"""Core data contracts for chunk metadata, embedding spaces, and provenance badges."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

MemoryTier = Literal["hot", "warm_gist", "cold", "tombstone"]
SourceGenre = Literal[
    "foundational_paper",
    "empirical_paper",
    "survey_review",
    "engineering_blog",
    "news_commentary_blog",
]
TaskMode = Literal["qa", "research_summary", "executive_briefing"]
ProvenanceMode = Literal["llm", "heuristic_offline", "fallback_offline"]
EpistemicRelation = Literal["supersedes", "replicates", "refutes", "summarizes"]
SkillStatus = Literal["staged", "promoted", "deprecated"]

GENRE_PRIORITY: dict[SourceGenre, int] = {
    "foundational_paper": 5,
    "empirical_paper": 4,
    "survey_review": 3,
    "engineering_blog": 2,
    "news_commentary_blog": 1,
}

TIER_ORDER: dict[MemoryTier, int] = {
    "hot": 3,
    "warm_gist": 2,
    "cold": 1,
    "tombstone": 0,
}


@dataclass(frozen=True)
class EmbeddingSpec:
    """Explicit embedding space identifier enforcing Invariant #1 (no cross-space cosine mixing)."""

    provider: str
    model: str
    dims: int

    def key(self) -> str:
        return f"{self.provider}:{self.model}:{self.dims}"

    def to_dict(self) -> dict[str, Any]:
        return {"provider": self.provider, "model": self.model, "dims": self.dims}


@dataclass
class ValueMetadata:
    """Minimal 12-field vector-DB-agnostic chunk metadata contract (+ optional gist_text)."""

    chunk_id: str
    source_genre: SourceGenre
    published_at_epoch: int
    token_count: int
    authority_score: float  # 0..1 (venue/citations/domain prior)
    parametric_novelty: float  # 0..1 (1 - LLM mastery score)
    info_density: float  # 0..1 (distinct claims per 1k tokens)
    echo_cluster_id: Optional[str] = None
    is_canonical: bool = True
    superseded_by: Optional[str] = None
    utility_ema: float = 0.50  # Cold-start optimistic prior for first 30 days
    memory_tier: MemoryTier = "hot"
    gist_text: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkRecord:
    """Full sidecar record pairing ValueMetadata with document provenance and badge metadata."""

    metadata: ValueMetadata
    doc_id: str
    rel_path: str
    title: str
    content: str
    tags: list[str] = field(default_factory=list)
    supersedes_targets: list[str] = field(default_factory=list)
    provenance_uri: str = ""
    novelty_mode: ProvenanceMode = "heuristic_offline"
    gist_mode: Optional[ProvenanceMode] = None
    fallback_reason: Optional[str] = None
    ingested_at_epoch: int = 0
    citation_count: int = 0
    last_cited_at_epoch: Optional[int] = None
    unique_delta_pct: float = 100.0
    gist_faithfulness: Optional[float] = None
    retention_score: float = 0.75
    sleeping_beauty_protected: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = self.metadata.to_dict()
        data.update(
            {
                "doc_id": self.doc_id,
                "rel_path": self.rel_path,
                "title": self.title,
                "content": self.content,
                "tags": self.tags,
                "supersedes_targets": self.supersedes_targets,
                "provenance_uri": self.provenance_uri,
                "novelty_mode": self.novelty_mode,
                "gist_mode": self.gist_mode,
                "fallback_reason": self.fallback_reason,
                "ingested_at_epoch": self.ingested_at_epoch,
                "citation_count": self.citation_count,
                "last_cited_at_epoch": self.last_cited_at_epoch,
                "unique_delta_pct": self.unique_delta_pct,
                "gist_faithfulness": self.gist_faithfulness,
                "retention_score": self.retention_score,
                "sleeping_beauty_protected": self.sleeping_beauty_protected,
            }
        )
        return data
