"""Primary plug-in adapter for Gemini via `google-genai`.

Supports:
- Both `GEMINI_API_KEY` (Developer API) and Vertex AI ADC (`GOOGLE_GENAI_USE_VERTEXAI=true`).
- `gemini-embedding-2` with configurable MRL `output_dimensionality` (e.g., 1536 or 768).
- Explicit L2 normalization on every vector after MRL truncation.
- Explicit `RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY` task types.
- Single-item concurrent RPC fan-out so multiple document strings are NEVER passed as a single
  list to `contents` (which would fuse unrelated chunks into one multimodal embedding).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

import numpy as np

from ..models import EmbeddingSpec, ProvenanceMode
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


def build_genai_client(
    api_key: Optional[str] = None,
    use_vertexai: Optional[bool] = None,
    project: Optional[str] = None,
    location: Optional[str] = None,
) -> Any:
    """Create a `google.genai.Client` configured for either Developer API or Vertex AI ADC."""
    try:
        from google import genai
    except ImportError as exc:
        raise ProviderTransientError(
            "google-genai package is not installed. Run `pip install -e '.[gemini]'`."
        ) from exc

    vertex_flag = (
        use_vertexai
        if use_vertexai is not None
        else os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in {"1", "true", "yes"}
    )
    if vertex_flag:
        proj = project or os.getenv("GOOGLE_CLOUD_PROJECT")
        loc = location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        if not proj:
            raise ProviderTransientError(
                "Vertex AI ADC mode requires GOOGLE_CLOUD_PROJECT to be set."
            )
        return genai.Client(vertexai=True, project=proj, location=loc)

    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ProviderTransientError(
            "Gemini Developer API mode requires GEMINI_API_KEY (or set GOOGLE_GENAI_USE_VERTEXAI=true)."
        )
    return genai.Client(api_key=key)


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini embedding adapter targeting `gemini-embedding-2` with MRL dims, L2 norm, and single-item fan-out."""

    def __init__(
        self,
        model: str = "gemini-embedding-2",
        dims: int = 768,
        max_concurrency: int = 8,
        client: Any | None = None,
        api_key: Optional[str] = None,
        use_vertexai: Optional[bool] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
    ) -> None:
        self._model = model
        self._dims = int(dims)
        self._max_concurrency = max(1, int(max_concurrency))
        self._client = client
        self._client_kwargs = {
            "api_key": api_key,
            "use_vertexai": use_vertexai,
            "project": project,
            "location": location,
        }
        self._spec = EmbeddingSpec(provider="gemini", model=self._model, dims=self._dims)

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = build_genai_client(**self._client_kwargs)
        return self._client

    def _embed_one(self, text: str, task_type: EmbeddingTaskType) -> np.ndarray:
        """Issue a single-item RPC with `contents=text` (strict string) to prevent multimodal fusion."""
        if not isinstance(text, str):
            raise TypeError("Single-item embedding RPC requires a strict `str` payload.")
        try:
            from google.genai import types

            config = types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self._dims,
            )
        except ImportError:
            config = {
                "task_type": task_type,
                "output_dimensionality": self._dims,
            }

        try:
            client = self._get_client()
            response = client.models.embed_content(
                model=self._model,
                contents=text,  # STRICTLY single string, never list[str]
                config=config,
            )
            embeddings = getattr(response, "embeddings", None)
            if embeddings:
                raw_values = embeddings[0].values
            else:
                embedding_obj = getattr(response, "embedding", None)
                if embedding_obj is None:
                    raise ValueError("Empty embedding response from Gemini API")
                raw_values = embedding_obj.values
            vec = np.asarray(raw_values, dtype=np.float32)
            if vec.shape[0] != self._dims:
                vec = vec[: self._dims]
            return l2_normalize(vec)
        except ProviderTransientError:
            raise
        except Exception as exc:
            raise ProviderTransientError(f"Gemini embed_content failed: {exc}") from exc

    def embed_documents(self, texts: dict[str, str]) -> EmbeddingResult:
        """Concurrently fan out single-item RETRIEVAL_DOCUMENT RPCs."""
        if not texts:
            return EmbeddingResult(vectors={}, spec=self._spec, mode="llm")

        vectors: dict[str, np.ndarray] = {}
        workers = min(self._max_concurrency, len(texts))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(self._embed_one, text, "RETRIEVAL_DOCUMENT"): doc_id
                for doc_id, text in texts.items()
            }
            for fut in as_completed(future_map):
                doc_id = future_map[fut]
                vectors[doc_id] = fut.result()

        return EmbeddingResult(vectors=vectors, spec=self._spec, mode="llm", fallback_reason=None)

    def embed_query(self, query: str) -> QueryEmbeddingResult:
        vec = self._embed_one(query, "RETRIEVAL_QUERY")
        return QueryEmbeddingResult(vector=vec, spec=self._spec, mode="llm", fallback_reason=None)


class GeminiIntelligenceProvider(IntelligenceProvider):
    """Gemini LLM adapter for parametric novelty scoring, structured Warm Gists, dreaming, and skills."""

    provider_name = "gemini"
    provenance_mode: ProvenanceMode = "llm"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        client: Any | None = None,
        api_key: Optional[str] = None,
        use_vertexai: Optional[bool] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
    ) -> None:
        self.model_name = model
        self._client = client
        self._client_kwargs = {
            "api_key": api_key,
            "use_vertexai": use_vertexai,
            "project": project,
            "location": location,
        }

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = build_genai_client(**self._client_kwargs)
        return self._client

    def _generate_json(self, prompt: str) -> dict[str, Any]:
        try:
            client = self._get_client()
            try:
                from google.genai import types

                cfg = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                )
            except ImportError:
                cfg = {"response_mime_type": "application/json", "temperature": 0.2}
            resp = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=cfg,
            )
            raw_text = (getattr(resp, "text", None) or "").strip()
            return json.loads(raw_text)
        except ProviderTransientError:
            raise
        except Exception as exc:
            raise ProviderTransientError(f"Gemini generate_content failed: {exc}") from exc

    def score_novelty_and_density(self, title: str, text: str) -> NoveltyAssessment:
        prompt = (
            "Evaluate this technical document passage for parametric novelty (0..1, where 1 means novel "
            "empirical results/specifics not already memorized as textbook knowledge) and information density (0..1). "
            'Return strict JSON: {"parametric_novelty": float, "info_density": float, '
            '"spans": [{"text": str, "surprisal": float, "label": "high_surprisal|medium|low_surprisal_filler"}]}.\n\n'
            f"Title: {title}\nPassage:\n{text[:3000]}"
        )
        data = self._generate_json(prompt)
        return NoveltyAssessment(
            parametric_novelty=max(0.0, min(1.0, float(data.get("parametric_novelty", 0.5)))),
            info_density=max(0.0, min(1.0, float(data.get("info_density", 0.5)))),
            spans=list(data.get("spans", []))[:12],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )

    def build_warm_gist(self, title: str, text: str, provenance_uri: str) -> GistOutput:
        prompt = (
            "Compress this passage into a faithful Tier-1 Warm Gist claim card. Preserve EVERY exact number, "
            "percentage, and metric verbatim from the passage without inventing any numbers. "
            'Return strict JSON: {"thesis": str, "key_metrics": [str], "limitations": str}.\n\n'
            f"Title: {title}\nPassage:\n{text[:3500]}"
        )
        data = self._generate_json(prompt)
        thesis = str(data.get("thesis", title)).strip()
        metrics = [str(m).strip() for m in data.get("key_metrics", []) if str(m).strip()]
        limitations = str(data.get("limitations", "Not specified.")).strip()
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

    def synthesize_dream(
        self, chunk_a: dict[str, Any], chunk_b: dict[str, Any]
    ) -> DreamOutput:
        prompt = (
            "You are performing offline sleep-time dreaming across two research notes. Generate one "
            "cross-domain synthesis question and one testable hypothesis linking both notes. "
            'Return strict JSON: {"title": str, "synthesis_question": str, "hypothesis": str}.\n\n'
            f"Note A ({chunk_a['chunk_id']}): {chunk_a['title']}\n{chunk_a['content'][:1200]}\n\n"
            f"Note B ({chunk_b['chunk_id']}): {chunk_b['title']}\n{chunk_b['content'][:1200]}"
        )
        data = self._generate_json(prompt)
        return DreamOutput(
            title=str(data.get("title", f"Synthesis: {chunk_a['chunk_id']} x {chunk_b['chunk_id']}")),
            synthesis_question=str(data.get("synthesis_question", "")),
            hypothesis=str(data.get("hypothesis", "")),
            source_chunk_ids=[chunk_a["chunk_id"], chunk_b["chunk_id"]],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )

    def distill_skill(
        self,
        positive_chunks: list[dict[str, Any]],
        noise_chunks: list[dict[str, Any]],
    ) -> SkillDraftOutput:
        pos_titles = [f"{c['chunk_id']}: {c['title']}" for c in positive_chunks[:3]]
        noise_titles = [f"{c['chunk_id']}: {c['title']}" for c in noise_chunks[:3]]
        prompt = (
            "Contrastively distill a reusable procedural markdown skill card for an AI research agent "
            "comparing high-value cited sources against uncited noise magnets. "
            'Return strict JSON: {"skill_id": str, "title": str, "trigger_pattern": str, "steps_markdown": str}.\n\n'
            f"High-Value Sources: {pos_titles}\nNoise Magnets: {noise_titles}"
        )
        data = self._generate_json(prompt)
        return SkillDraftOutput(
            skill_id=str(data.get("skill_id", "skill-gemini-distilled"))[:48],
            title=str(data.get("title", "Contrastive Research Retrieval Skill")),
            trigger_pattern=str(data.get("trigger_pattern", "Multi-document research queries")),
            steps_markdown=str(data.get("steps_markdown", "1. Prioritize canonical primary evidence.")),
            evidence_chunk_ids=[c["chunk_id"] for c in positive_chunks[:3]],
            mode="llm",
            provider=self.provider_name,
            model=self.model_name,
        )
