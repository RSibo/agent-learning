"""Optional lightweight env-var adapters for OpenAI and local Ollama via httpx."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

import httpx
import numpy as np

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
    l2_normalize,
)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Optional OpenAI embedding adapter using httpx (zero extra SDK required)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "text-embedding-3-small",
        dims: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
    ) -> None:
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._model = model
        self._dims = int(dims)
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._spec = EmbeddingSpec(provider="openai", model=self._model, dims=self._dims)

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def _call_embeddings(self, inputs: list[str]) -> list[np.ndarray]:
        if not self._api_key:
            raise ProviderTransientError("OPENAI_API_KEY is not set.")
        try:
            resp = httpx.post(
                f"{self._base_url}/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "input": inputs, "dimensions": self._dims},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            ordered = sorted(payload["data"], key=lambda item: item["index"])
            return [l2_normalize(np.asarray(item["embedding"], dtype=np.float32)) for item in ordered]
        except Exception as exc:
            raise ProviderTransientError(f"OpenAI embedding request failed: {exc}") from exc

    def embed_documents(self, texts: dict[str, str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors={}, spec=self._spec, mode="llm")
        keys = list(texts.keys())
        vecs = self._call_embeddings([texts[k] for k in keys])
        return EmbeddingResult(vectors=dict(zip(keys, vecs)), spec=self._spec, mode="llm")

    def embed_query(self, query: str) -> QueryEmbeddingResult:
        vec = self._call_embeddings([query])[0]
        return QueryEmbeddingResult(vector=vec, spec=self._spec, mode="llm")


class OpenAIIntelligenceProvider(IntelligenceProvider):
    """Optional OpenAI chat completions JSON adapter via httpx."""

    provider_name = "openai"
    provenance_mode: ProvenanceMode = "llm"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 45.0,
    ) -> None:
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model_name = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def _chat_json(self, prompt: str) -> dict[str, Any]:
        if not self._api_key:
            raise ProviderTransientError("OPENAI_API_KEY is not set.")
        try:
            resp = httpx.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self.model_name,
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=self._timeout,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as exc:
            raise ProviderTransientError(f"OpenAI chat completion failed: {exc}") from exc

    def score_novelty_and_density(self, title: str, text: str) -> NoveltyAssessment:
        data = self._chat_json(
            'Return JSON {"parametric_novelty": 0..1, "info_density": 0..1, "spans": []} '
            f"for:\nTitle: {title}\n{text[:3000]}"
        )
        return NoveltyAssessment(
            parametric_novelty=max(0.0, min(1.0, float(data.get("parametric_novelty", 0.5)))),
            info_density=max(0.0, min(1.0, float(data.get("info_density", 0.5)))),
            spans=list(data.get("spans", []))[:12],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )

    def build_warm_gist(self, title: str, text: str, provenance_uri: str) -> GistOutput:
        data = self._chat_json(
            'Return JSON {"thesis": str, "key_metrics": [str], "limitations": str} preserving all numbers verbatim '
            f"for:\nTitle: {title}\n{text[:3500]}"
        )
        thesis = str(data.get("thesis", title))
        metrics = [str(x) for x in data.get("key_metrics", [])]
        limitations = str(data.get("limitations", "Not specified."))
        gist_text = (
            f"[WARM GIST | {title}]\n"
            f"- Thesis: {thesis}\n"
            f"- Key Metrics: {'; '.join(metrics) if metrics else 'None'}\n"
            f"- Limitations: {limitations}\n"
            f"- Provenance: {provenance_uri}"
        )
        return GistOutput(
            gist_text=gist_text,
            thesis=thesis,
            key_metrics=metrics,
            limitations=limitations,
            provenance_uri=provenance_uri,
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )

    def synthesize_dream(self, chunk_a: dict[str, Any], chunk_b: dict[str, Any]) -> DreamOutput:
        data = self._chat_json(
            'Return JSON {"title": str, "synthesis_question": str, "hypothesis": str} linking:\n'
            f"A: {chunk_a['title']}\n{chunk_a['content'][:1000]}\nB: {chunk_b['title']}\n{chunk_b['content'][:1000]}"
        )
        return DreamOutput(
            title=str(data.get("title", "Cross-Domain Synthesis")),
            synthesis_question=str(data.get("synthesis_question", "")),
            hypothesis=str(data.get("hypothesis", "")),
            source_chunk_ids=[chunk_a["chunk_id"], chunk_b["chunk_id"]],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )

    def distill_skill(
        self, positive_chunks: list[dict[str, Any]], noise_chunks: list[dict[str, Any]]
    ) -> SkillDraftOutput:
        data = self._chat_json(
            'Return JSON {"skill_id": str, "title": str, "trigger_pattern": str, "steps_markdown": str} '
            f"contrasting {[c['title'] for c in positive_chunks[:3]]} vs {[c['title'] for c in noise_chunks[:3]]}"
        )
        return SkillDraftOutput(
            skill_id=str(data.get("skill_id", "skill-openai-distilled"))[:48],
            title=str(data.get("title", "Contrastive Retrieval Skill")),
            trigger_pattern=str(data.get("trigger_pattern", "Research retrieval")),
            steps_markdown=str(data.get("steps_markdown", "1. Prioritize canonical primary evidence.")),
            evidence_chunk_ids=[c["chunk_id"] for c in positive_chunks[:3]],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Optional local Ollama embedding adapter via httpx."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        dims: int = 768,
        timeout: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._dims = int(dims)
        self._timeout = timeout
        self._spec = EmbeddingSpec(provider="ollama", model=self._model, dims=self._dims)

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def _embed_single(self, text: str) -> np.ndarray:
        try:
            resp = httpx.post(
                f"{self._base_url}/api/embeddings",
                json={"model": self._model, "prompt": text},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            vec = np.asarray(resp.json()["embedding"], dtype=np.float32)
            self._dims = int(vec.shape[0])
            self._spec = EmbeddingSpec(provider="ollama", model=self._model, dims=self._dims)
            return l2_normalize(vec)
        except Exception as exc:
            raise ProviderTransientError(f"Ollama embedding request failed: {exc}") from exc

    def embed_documents(self, texts: dict[str, str]) -> EmbeddingResult:
        vectors = {k: self._embed_single(v) for k, v in texts.items()}
        return EmbeddingResult(vectors=vectors, spec=self._spec, mode="llm")

    def embed_query(self, query: str) -> QueryEmbeddingResult:
        return QueryEmbeddingResult(vector=self._embed_single(query), spec=self._spec, mode="llm")


class OllamaIntelligenceProvider(IntelligenceProvider):
    """Optional local Ollama generation adapter via httpx."""

    provider_name = "ollama"
    provenance_mode: ProvenanceMode = "llm"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        timeout: float = 60.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self.model_name = model
        self._timeout = timeout

    def _generate_json(self, prompt: str) -> dict[str, Any]:
        try:
            resp = httpx.post(
                f"{self._base_url}/api/generate",
                json={"model": self.model_name, "prompt": prompt, "format": "json", "stream": False},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            return json.loads(resp.json()["response"])
        except Exception as exc:
            raise ProviderTransientError(f"Ollama generate request failed: {exc}") from exc

    def score_novelty_and_density(self, title: str, text: str) -> NoveltyAssessment:
        data = self._generate_json(
            'Return JSON {"parametric_novelty": 0..1, "info_density": 0..1, "spans": []} '
            f"for:\nTitle: {title}\n{text[:2500]}"
        )
        return NoveltyAssessment(
            parametric_novelty=max(0.0, min(1.0, float(data.get("parametric_novelty", 0.5)))),
            info_density=max(0.0, min(1.0, float(data.get("info_density", 0.5)))),
            spans=list(data.get("spans", []))[:12],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )

    def build_warm_gist(self, title: str, text: str, provenance_uri: str) -> GistOutput:
        data = self._generate_json(
            'Return JSON {"thesis": str, "key_metrics": [str], "limitations": str} '
            f"for:\nTitle: {title}\n{text[:3000]}"
        )
        thesis = str(data.get("thesis", title))
        metrics = [str(x) for x in data.get("key_metrics", [])]
        limitations = str(data.get("limitations", "Not specified."))
        gist_text = (
            f"[WARM GIST | {title}]\n"
            f"- Thesis: {thesis}\n"
            f"- Key Metrics: {'; '.join(metrics) if metrics else 'None'}\n"
            f"- Limitations: {limitations}\n"
            f"- Provenance: {provenance_uri}"
        )
        return GistOutput(
            gist_text=gist_text,
            thesis=thesis,
            key_metrics=metrics,
            limitations=limitations,
            provenance_uri=provenance_uri,
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )

    def synthesize_dream(self, chunk_a: dict[str, Any], chunk_b: dict[str, Any]) -> DreamOutput:
        data = self._generate_json(
            'Return JSON {"title": str, "synthesis_question": str, "hypothesis": str} linking '
            f"{chunk_a['title']} and {chunk_b['title']}"
        )
        return DreamOutput(
            title=str(data.get("title", "Cross-Domain Synthesis")),
            synthesis_question=str(data.get("synthesis_question", "")),
            hypothesis=str(data.get("hypothesis", "")),
            source_chunk_ids=[chunk_a["chunk_id"], chunk_b["chunk_id"]],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )

    def distill_skill(
        self, positive_chunks: list[dict[str, Any]], noise_chunks: list[dict[str, Any]]
    ) -> SkillDraftOutput:
        data = self._generate_json(
            'Return JSON {"skill_id": str, "title": str, "trigger_pattern": str, "steps_markdown": str} '
            f"contrasting {[c['title'] for c in positive_chunks[:3]]} vs {[c['title'] for c in noise_chunks[:3]]}"
        )
        return SkillDraftOutput(
            skill_id=str(data.get("skill_id", "skill-ollama-distilled"))[:48],
            title=str(data.get("title", "Contrastive Retrieval Skill")),
            trigger_pattern=str(data.get("trigger_pattern", "Research retrieval")),
            steps_markdown=str(data.get("steps_markdown", "1. Prioritize canonical primary evidence.")),
            evidence_chunk_ids=[c["chunk_id"] for c in positive_chunks[:3]],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )
