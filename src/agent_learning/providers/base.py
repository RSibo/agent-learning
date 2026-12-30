"""Provider base interfaces and strict provenance/embedding invariants."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np

from ..models import EmbeddingSpec, ProvenanceMode

EmbeddingTaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class ProviderTransientError(RuntimeError):
    """Raised on network, quota, timeout, or upstream provider failures (never silently hidden)."""


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 1-D vector (critical after MRL dimension truncation)."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        return (arr / norm).astype(np.float32)
    return arr


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: dict[str, np.ndarray]
    spec: EmbeddingSpec
    mode: ProvenanceMode
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class QueryEmbeddingResult:
    vector: np.ndarray
    spec: EmbeddingSpec
    mode: ProvenanceMode
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class NoveltyAssessment:
    parametric_novelty: float  # 0..1 (1 - mastery)
    info_density: float  # 0..1
    spans: list[dict[str, Any]] = field(default_factory=list)
    mode: ProvenanceMode = "heuristic_offline"
    provider: str = "local_zero_key"
    model: str = "heuristic-v1"
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class GistOutput:
    gist_text: str
    thesis: str
    key_metrics: list[str]
    limitations: str
    provenance_uri: str
    mode: ProvenanceMode = "heuristic_offline"
    provider: str = "local_zero_key"
    model: str = "heuristic-v1"
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class DreamOutput:
    title: str
    synthesis_question: str
    hypothesis: str
    source_chunk_ids: list[str]
    mode: ProvenanceMode = "heuristic_offline"
    provider: str = "local_zero_key"
    model: str = "heuristic-v1"
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class SkillDraftOutput:
    skill_id: str
    title: str
    trigger_pattern: str
    steps_markdown: str
    evidence_chunk_ids: list[str]
    mode: ProvenanceMode = "heuristic_offline"
    provider: str = "local_zero_key"
    model: str = "heuristic-v1"
    fallback_reason: Optional[str] = None


class EmbeddingProvider(ABC):
    """Abstract embedding backend returning L2-normalized vectors tagged with (provider, model, dims)."""

    @property
    @abstractmethod
    def spec(self) -> EmbeddingSpec:
        """Exact (provider, model, dims) identifier for this embedding space."""

    @abstractmethod
    def embed_documents(self, texts: dict[str, str]) -> EmbeddingResult:
        """Embed documents using RETRIEVAL_DOCUMENT semantics."""

    @abstractmethod
    def embed_query(self, query: str) -> QueryEmbeddingResult:
        """Embed a search query using RETRIEVAL_QUERY semantics."""


class IntelligenceProvider(ABC):
    """Abstract provider for novelty/surprisal scoring, gist consolidation, dreaming, and skill induction."""

    provider_name: str
    model_name: str
    provenance_mode: ProvenanceMode

    @abstractmethod
    def score_novelty_and_density(self, title: str, text: str) -> NoveltyAssessment:
        """Return parametric novelty (1 - mastery), info density, and span-level surprisal."""

    @abstractmethod
    def build_warm_gist(self, title: str, text: str, provenance_uri: str) -> GistOutput:
        """Compress a chunk into a structured Tier-1 Warm Gist card preserving exact metrics."""

    @abstractmethod
    def synthesize_dream(
        self, chunk_a: dict[str, Any], chunk_b: dict[str, Any]
    ) -> DreamOutput:
        """Generate a cross-domain synthesis question and hypothesis across two sparse knowledge islands."""

    @abstractmethod
    def distill_skill(
        self,
        positive_chunks: list[dict[str, Any]],
        noise_chunks: list[dict[str, Any]],
    ) -> SkillDraftOutput:
        """Contrastively distill a reusable procedural markdown skill card."""
