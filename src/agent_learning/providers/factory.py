"""Provider factory and transparent degradation wrapper enforcing Invariants #1 and #2."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Optional

from ..models import EmbeddingSpec, ProvenanceMode
from .base import (
    DreamOutput,
    EmbeddingProvider,
    EmbeddingResult,
    GistOutput,
    IntelligenceProvider,
    NoveltyAssessment,
    ProviderTransientError,
    QueryEmbeddingResult,
    SkillDraftOutput,
)
from .gemini import GeminiEmbeddingProvider, GeminiIntelligenceProvider
from .local_zero_key import HashedNgramTfIdfEmbedder, HeuristicIntelligenceProvider
from .openai_ollama import (
    OllamaEmbeddingProvider,
    OllamaIntelligenceProvider,
    OpenAIEmbeddingProvider,
    OpenAIIntelligenceProvider,
)


@dataclass
class ProviderSuite:
    """Active embedding + intelligence providers with explicit fallback provenance tracking."""

    embedder: EmbeddingProvider
    intelligence: IntelligenceProvider
    allow_offline_fallback: bool = True
    fallback_embedder: EmbeddingProvider = None  # type: ignore[assignment]
    fallback_intelligence: IntelligenceProvider = None  # type: ignore[assignment]
    last_fallback_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.fallback_embedder is None:
            self.fallback_embedder = HashedNgramTfIdfEmbedder()
        if self.fallback_intelligence is None:
            self.fallback_intelligence = HeuristicIntelligenceProvider()

    @property
    def active_embedding_spec(self) -> EmbeddingSpec:
        return self.embedder.spec

    def status_dict(self) -> dict[str, Any]:
        mode: ProvenanceMode = (
            "fallback_offline" if self.last_fallback_reason else self.intelligence.provenance_mode
        )
        return {
            "provider": self.intelligence.provider_name,
            "llm_model": self.intelligence.model_name,
            "embedding_spec": self.embedder.spec.to_dict(),
            "intelligence_mode": mode,
            "is_heuristic_offline": mode != "llm",
            "allow_offline_fallback": self.allow_offline_fallback,
            "fallback_warning": self.last_fallback_reason,
        }

    def embed_documents(self, texts: dict[str, str]) -> EmbeddingResult:
        try:
            res = self.embedder.embed_documents(texts)
            self.last_fallback_reason = None
            return res
        except ProviderTransientError as exc:
            if not self.allow_offline_fallback:
                raise
            reason = f"{self.embedder.spec.provider} embedding transient failure: {exc}"
            self.last_fallback_reason = reason
            fb = self.fallback_embedder.embed_documents(texts)
            # Invariant #1: keep the fallback embedder's own (provider, model, dims) spec!
            return EmbeddingResult(
                vectors=fb.vectors,
                spec=fb.spec,
                mode="fallback_offline",
                fallback_reason=reason,
            )

    def embed_query(self, query: str) -> QueryEmbeddingResult:
        try:
            res = self.embedder.embed_query(query)
            self.last_fallback_reason = None
            return res
        except ProviderTransientError as exc:
            if not self.allow_offline_fallback:
                raise
            reason = f"{self.embedder.spec.provider} query embedding transient failure: {exc}"
            self.last_fallback_reason = reason
            fb = self.fallback_embedder.embed_query(query)
            return QueryEmbeddingResult(
                vector=fb.vector,
                spec=fb.spec,
                mode="fallback_offline",
                fallback_reason=reason,
            )

    def score_novelty_and_density(self, title: str, text: str) -> NoveltyAssessment:
        try:
            res = self.intelligence.score_novelty_and_density(title, text)
            return res
        except ProviderTransientError as exc:
            if not self.allow_offline_fallback:
                raise
            reason = f"{self.intelligence.provider_name} novelty API failure: {exc}"
            self.last_fallback_reason = reason
            fb = self.fallback_intelligence.score_novelty_and_density(title, text)
            return replace(fb, mode="fallback_offline", fallback_reason=reason)

    def build_warm_gist(self, title: str, text: str, provenance_uri: str) -> GistOutput:
        try:
            return self.intelligence.build_warm_gist(title, text, provenance_uri)
        except ProviderTransientError as exc:
            if not self.allow_offline_fallback:
                raise
            reason = f"{self.intelligence.provider_name} gist API failure: {exc}"
            self.last_fallback_reason = reason
            fb = self.fallback_intelligence.build_warm_gist(title, text, provenance_uri)
            return replace(fb, mode="fallback_offline", fallback_reason=reason)

    def synthesize_dream(self, chunk_a: dict[str, Any], chunk_b: dict[str, Any]) -> DreamOutput:
        try:
            return self.intelligence.synthesize_dream(chunk_a, chunk_b)
        except ProviderTransientError as exc:
            if not self.allow_offline_fallback:
                raise
            reason = f"{self.intelligence.provider_name} dream synthesis API failure: {exc}"
            self.last_fallback_reason = reason
            fb = self.fallback_intelligence.synthesize_dream(chunk_a, chunk_b)
            return replace(fb, mode="fallback_offline", fallback_reason=reason)

    def distill_skill(
        self, positive_chunks: list[dict[str, Any]], noise_chunks: list[dict[str, Any]]
    ) -> SkillDraftOutput:
        try:
            return self.intelligence.distill_skill(positive_chunks, noise_chunks)
        except ProviderTransientError as exc:
            if not self.allow_offline_fallback:
                raise
            reason = f"{self.intelligence.provider_name} skill distillation API failure: {exc}"
            self.last_fallback_reason = reason
            fb = self.fallback_intelligence.distill_skill(positive_chunks, noise_chunks)
            return replace(fb, mode="fallback_offline", fallback_reason=reason)


def create_provider_suite(provider_override: Optional[str] = None) -> ProviderSuite:
    """Instantiate the configured ProviderSuite from environment variables (zero-key default)."""
    choice = (provider_override or os.getenv("AGENT_LEARNING_PROVIDER", "auto")).strip().lower()
    allow_fallback = os.getenv("AGENT_LEARNING_ALLOW_OFFLINE_FALLBACK", "true").strip().lower() not in {
        "0",
        "false",
        "no",
    }

    has_gemini = bool(os.getenv("GEMINI_API_KEY")) or (
        os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in {"1", "true", "yes"}
    )
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    has_ollama = bool(os.getenv("OLLAMA_BASE_URL"))

    if choice == "auto":
        if has_gemini:
            choice = "gemini"
        elif has_openai:
            choice = "openai"
        elif has_ollama:
            choice = "ollama"
        else:
            choice = "local"

    if choice == "gemini":
        emb = GeminiEmbeddingProvider(
            model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"),
            dims=int(os.getenv("GEMINI_EMBEDDING_DIMS", "768")),
            max_concurrency=int(os.getenv("GEMINI_EMBEDDING_CONCURRENCY", "8")),
        )
        intel = GeminiIntelligenceProvider(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
        return ProviderSuite(embedder=emb, intelligence=intel, allow_offline_fallback=allow_fallback)

    if choice == "openai":
        emb = OpenAIEmbeddingProvider(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            dims=int(os.getenv("OPENAI_EMBEDDING_DIMS", "1536")),
        )
        intel = OpenAIIntelligenceProvider(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        return ProviderSuite(embedder=emb, intelligence=intel, allow_offline_fallback=allow_fallback)

    if choice == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        emb = OllamaEmbeddingProvider(
            base_url=base_url,
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        )
        intel = OllamaIntelligenceProvider(
            base_url=base_url,
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        )
        return ProviderSuite(embedder=emb, intelligence=intel, allow_offline_fallback=allow_fallback)

    return ProviderSuite(
        embedder=HashedNgramTfIdfEmbedder(),
        intelligence=HeuristicIntelligenceProvider(),
        allow_offline_fallback=allow_fallback,
    )
