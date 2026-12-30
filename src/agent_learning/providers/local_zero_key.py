"""Zero-API-key local provider: hashed n-gram TF-IDF embeddings + explicitly badged heuristics."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

import numpy as np

from ..models import EmbeddingSpec, ProvenanceMode
from .base import (
    DreamOutput,
    EmbeddingProvider,
    EmbeddingResult,
    GistOutput,
    IntelligenceProvider,
    NoveltyAssessment,
    QueryEmbeddingResult,
    SkillDraftOutput,
    l2_normalize,
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "do",
    "for", "from", "had", "has", "have", "he", "her", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "may", "more", "most", "no", "not", "of", "on", "one",
    "or", "our", "out", "over", "she", "so", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to", "too",
    "under", "up", "use", "using", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "why", "will", "with", "you", "your",
}

BOILERPLATE_PHRASES = [
    "popular technique",
    "beginner's guide",
    "what is rag",
    "introductory overview",
    "already knows well",
    "subscribe to our",
    "mind-blowing",
    "changes everything",
    "exciting recap",
    "quick digest",
    "quick summary",
    "quick explainer",
    "for busy readers",
    "hot take",
    "another take",
    "weekly ai newsletter",
    "split your text into chunks",
    "convert each chunk into a numerical vector",
]

METRIC_RE = re.compile(
    r"(?:[+\-]?\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|x|×|k|m|ms|days?|years?|tokens?)|"
    r"0\.\d{2,3}|>=\s*\d+(?:\.\d+)?%?|<=\s*\d+(?:\.\d+)?%?)",
    re.IGNORECASE,
)
MATH_OR_CODE_RE = re.compile(r"(\$.*?\$|`[^`]+`|\\text|\\frac|>=|<=|->|≈)")
WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.\+%]*")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _hash_feature(feature: str, dims: int) -> tuple[int, float]:
    digest = hashlib.sha1(feature.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % dims
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return bucket, sign


class HashedNgramTfIdfEmbedder(EmbeddingProvider):
    """Lightweight, zero-dependency, deterministic hashed n-gram TF-IDF embedder.

    Combines word unigrams, word bigrams, and character 4-grams with sublinear TF weighting
    and L2 normalization so zero-key installs work immediately without sentence-transformers.
    """

    def __init__(self, dims: int = 384) -> None:
        self._dims = dims
        self._spec = EmbeddingSpec(
            provider="local_zero_key",
            model="hashed-ngram-tfidf-v1",
            dims=dims,
        )

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def _embed_single(self, text: str) -> np.ndarray:
        tokens = [
            tok
            for tok in WORD_RE.findall(text.lower())
            if len(tok) >= 2 and tok not in STOPWORDS
        ]
        counts: Counter[tuple[str, float]] = Counter()
        for tok in tokens:
            counts[(f"w:{tok}", 1.5)] += 1
            if len(tok) >= 5:
                for i in range(len(tok) - 3):
                    counts[(f"c4:{tok[i:i+4]}", 0.35)] += 1
        for i in range(len(tokens) - 1):
            counts[(f"b:{tokens[i]}_{tokens[i+1]}", 1.1)] += 1

        vec = np.zeros(self._dims, dtype=np.float32)
        for (feat, weight), tf in counts.items():
            bucket, sign = _hash_feature(feat, self._dims)
            vec[bucket] += sign * weight * (1.0 + math.log(tf))
        return l2_normalize(vec)

    def embed_documents(self, texts: dict[str, str]) -> EmbeddingResult:
        vectors = {doc_id: self._embed_single(text) for doc_id, text in texts.items()}
        return EmbeddingResult(
            vectors=vectors,
            spec=self._spec,
            mode="heuristic_offline",
            fallback_reason=None,
        )

    def embed_query(self, query: str) -> QueryEmbeddingResult:
        return QueryEmbeddingResult(
            vector=self._embed_single(query),
            spec=self._spec,
            mode="heuristic_offline",
            fallback_reason=None,
        )


class HeuristicIntelligenceProvider(IntelligenceProvider):
    """Explicitly badged offline heuristic provider for zero-key novelty, gists, dreams, and skills."""

    provider_name = "local_zero_key"
    model_name = "heuristic-offline-v1"
    provenance_mode: ProvenanceMode = "heuristic_offline"

    def score_novelty_and_density(self, title: str, text: str) -> NoveltyAssessment:
        combined = f"{title}\n{text}".strip()
        lower = combined.lower()
        words = WORD_RE.findall(lower)
        word_count = max(1, len(words))

        # Quantitative / empirical specificity
        metrics = METRIC_RE.findall(combined)
        math_hits = MATH_OR_CODE_RE.findall(combined)
        unique_content_words = {w for w in words if len(w) >= 4 and w not in STOPWORDS}
        lexical_diversity = len(unique_content_words) / max(1, len([w for w in words if len(w) >= 4]))

        # Boilerplate / derivative recap penalties
        boilerplate_hits = sum(1 for phrase in BOILERPLATE_PHRASES if phrase in lower)
        has_limitations = any(
            k in lower for k in ("limitation", "negative result", "caveat", "failure mode", "ablating", "postmortem")
        )
        has_methodology = any(
            k in lower for k in ("theorem", "equation", "benchmark", "empirical", "formulation", "ablation", "invariant")
        )

        # Compute calibrated heuristic parametric novelty in [0.05, 0.97]
        metric_signal = min(0.32, 0.065 * len(metrics))
        math_signal = min(0.16, 0.04 * len(math_hits))
        structure_signal = (0.12 if has_limitations else 0.0) + (0.12 if has_methodology else 0.0)
        diversity_signal = min(0.24, lexical_diversity * 0.30)
        boilerplate_penalty = min(0.55, boilerplate_hits * 0.20)

        novelty = max(
            0.05,
            min(0.97, 0.24 + metric_signal + math_signal + structure_signal + diversity_signal - boilerplate_penalty),
        )

        # Information density: distinct factual/empirical propositions per 1k words
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if len(s.strip()) > 20]
        informative_sentences = 0
        spans: list[dict[str, Any]] = []
        for sent in sentences[:20]:
            s_lower = sent.lower()
            s_metrics = len(METRIC_RE.findall(sent))
            s_math = len(MATH_OR_CODE_RE.findall(sent))
            s_boiler = sum(1 for p in BOILERPLATE_PHRASES if p in s_lower)
            s_score = max(
                0.05,
                min(
                    0.98,
                    0.30
                    + min(0.40, s_metrics * 0.16)
                    + min(0.20, s_math * 0.10)
                    + (0.14 if any(k in s_lower for k in ("limitation", "supersede", "failure", "outperform", "reduces", "cuts", "lifts")) else 0.0)
                    - min(0.55, s_boiler * 0.28),
                ),
            )
            if s_score >= 0.55:
                informative_sentences += 1
            label = "high_surprisal" if s_score >= 0.65 else ("medium" if s_score >= 0.38 else "low_surprisal_filler")
            spans.append({"text": sent[:220], "surprisal": round(s_score, 3), "label": label})

        claims_per_1k = (informative_sentences + len(metrics) * 0.5) / (word_count / 1000.0)
        info_density = max(0.08, min(0.98, claims_per_1k / 55.0 - boilerplate_penalty * 0.35))

        return NoveltyAssessment(
            parametric_novelty=round(novelty, 4),
            info_density=round(info_density, 4),
            spans=spans,
            mode=self.provenance_mode,
            provider=self.provider_name,
            model=self.model_name,
        )

    def build_warm_gist(self, title: str, text: str, provenance_uri: str) -> GistOutput:
        sentences = [
            re.sub(r"^#+\s*", "", s).strip()
            for s in SENTENCE_SPLIT_RE.split(text)
            if len(s.strip()) > 25 and not s.strip().startswith("#")
        ]
        thesis = (sentences[0] if sentences else title)[:110].rstrip(" ,;:")
        # Extract concise verbatim metric tokens/clauses to preserve exact numbers (>=0.95 faithfulness)
        metric_clauses: list[str] = []
        seen_metrics: set[str] = set()
        for s in sentences:
            found = METRIC_RE.findall(s)
            if found:
                new_m = [m.strip() for m in found if m.strip().lower() not in seen_metrics]
                if new_m:
                    for m in new_m:
                        seen_metrics.add(m.lower())
                    compact = re.sub(r"^[\-\*•\s]+", "", s).strip()[:75]
                    metric_clauses.append(compact)
            if len(seen_metrics) >= 3 or len(metric_clauses) >= 3:
                break

        limitation = "None stated."
        for s in sentences:
            if any(k in s.lower() for k in ("limitation", "caveat", "overhead", "risks", "false-positive")):
                limitation = re.sub(r"^[\-\*•\s]+", "", s).strip()[:70]
                break

        metrics_block = "; ".join(metric_clauses) if metric_clauses else "Qualitative synthesis"
        gist_text = (
            f"[WARM GIST | {title[:60]}]\n"
            f"Thesis: {thesis}\n"
            f"Metrics: {metrics_block}\n"
            f"Limits: {limitation}\n"
            f"Source: {provenance_uri}"
        )
        return GistOutput(
            gist_text=gist_text,
            thesis=thesis,
            key_metrics=metric_clauses,
            limitations=limitation,
            provenance_uri=provenance_uri,
            mode=self.provenance_mode,
            provider=self.provider_name,
            model=self.model_name,
        )

    def synthesize_dream(
        self, chunk_a: dict[str, Any], chunk_b: dict[str, Any]
    ) -> DreamOutput:
        title_a = chunk_a["title"]
        title_b = chunk_b["title"]
        metrics_a = METRIC_RE.findall(chunk_a["content"])[:2]
        metrics_b = METRIC_RE.findall(chunk_b["content"])[:2]
        m_str = ", ".join(metrics_a + metrics_b) or "domain-specific bounds"
        return DreamOutput(
            title=f"Cross-Domain Bridge: {chunk_a['chunk_id']} × {chunk_b['chunk_id']}",
            synthesis_question=(
                f"How do the mechanisms in '{title_a}' interact with '{title_b}' "
                f"when balancing long-tail recall against token budget constraints?"
            ),
            hypothesis=(
                f"Combining '{chunk_a['chunk_id']}' ({chunk_a['source_genre']}) with "
                f"'{chunk_b['chunk_id']}' ({chunk_b['source_genre']}) suggests guarding high-novelty "
                f"evidence while enforcing deterministic pruning targets ({m_str})."
            ),
            source_chunk_ids=[chunk_a["chunk_id"], chunk_b["chunk_id"]],
            mode=self.provenance_mode,
            provider=self.provider_name,
            model=self.model_name,
        )

    def distill_skill(
        self,
        positive_chunks: list[dict[str, Any]],
        noise_chunks: list[dict[str, Any]],
    ) -> SkillDraftOutput:
        pos_ids = [c["chunk_id"] for c in positive_chunks[:3]]
        noise_ids = [c["chunk_id"] for c in noise_chunks[:3]]
        skill_id = f"skill-contrastive-{'-'.join(pos_ids[:2])}"[:48]
        steps = "\n".join(
            [
                "1. Prefer canonical primary papers and verified systematic surveys over derivative news recaps.",
                f"2. Anchor retrieval around high-EVoI pillars ({', '.join(pos_ids) or 'canonical sources'}) before expanding context.",
                f"3. Suppress uncited echo/noise magnets ({', '.join(noise_ids) or 'paraphrase duplicates'}) via echo-cluster collapse and Value-Weighted MMR.",
                "4. Verify temporal supersession edges prior to Executive Briefing synthesis to keep stale-fact leakage < 5%.",
            ]
        )
        return SkillDraftOutput(
            skill_id=skill_id,
            title="High-EVoI Retrieval & Echo-Suppression Protocol",
            trigger_pattern="When building Research Summaries or Executive Briefings over mixed arXiv + blog corpora",
            steps_markdown=steps,
            evidence_chunk_ids=pos_ids,
            mode=self.provenance_mode,
            provider=self.provider_name,
            model=self.model_name,
        )
