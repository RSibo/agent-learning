"""Provider adapters for embeddings, parametric novelty, gist consolidation, and dreaming."""

from .base import (
    DreamOutput,
    EmbeddingProvider,
    EmbeddingResult,
    EmbeddingTaskType,
    GistOutput,
    IntelligenceProvider,
    NoveltyAssessment,
    ProviderTransientError,
    QueryEmbeddingResult,
    SkillDraftOutput,
    l2_normalize,
)
from .factory import ProviderSuite, create_provider_suite

__all__ = [
    "DreamOutput",
    "EmbeddingProvider",
    "EmbeddingResult",
    "EmbeddingTaskType",
    "GistOutput",
    "IntelligenceProvider",
    "NoveltyAssessment",
    "ProviderSuite",
    "ProviderTransientError",
    "QueryEmbeddingResult",
    "SkillDraftOutput",
    "create_provider_suite",
    "l2_normalize",
]
