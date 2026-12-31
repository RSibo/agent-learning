"""Corpus-relative Information Surprise engine.

Measures how unique and informative a chunk or candidate article is compared to the
existing knowledge base using four complementary, mathematically transparent signals:

1. Vector-Space Semantic Surprise: 1 - max cosine similarity to any other chunk strictly
   within a single (provider, model, dims) embedding space (Invariant #1), plus k-NN contrast.
2. Shannon Self-Information & KL-Divergence (bits): leave-one-out Dirichlet-smoothed corpus
   language model measuring cross-entropy H(c || D_{-c}) and relative entropy D_KL(P_c || P_D).
3. Net-New Claim / Metric Uniqueness: fraction of extracted empirical metrics and key domain
   phrases not already covered by earlier or higher-authority corpus documents.
4. Chronological Arrival Surprise: simulates Bayesian arrival novelty as the KB grows over time.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .models import GENRE_PRIORITY, ChunkRecord, EmbeddingSpec
from .providers.base import EmbeddingProvider
from .providers.local_zero_key import METRIC_RE, STOPWORDS

TOKEN_RE = re.compile(r"[a-z][a-z0-9_\-]{2,}")


@dataclass(frozen=True)
class SurpriseWeights:
    semantic: float = 0.40
    kl_lexical: float = 0.30
    claim_delta: float = 0.30

    def normalized(self) -> "SurpriseWeights":
        total = self.semantic + self.kl_lexical + self.claim_delta
        if total <= 0:
            return SurpriseWeights()
        return SurpriseWeights(
            semantic=self.semantic / total,
            kl_lexical=self.kl_lexical / total,
            claim_delta=self.claim_delta / total,
        )


def _tokenize_terms(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


def _extract_claim_signatures(text: str) -> set[str]:
    """Extract normalized quantitative metrics and distinctive technical bigrams as claim signatures."""
    metrics = {
        re.sub(r"\s+", "", m.lower().replace(",", ""))
        for m in METRIC_RE.findall(text)
        if len(m.strip()) >= 2
    }
    toks = _tokenize_terms(text)
    # Distinctive domain bigrams (skip generic filler words)
    generic = {"rag", "llm", "llms", "model", "models", "data", "text", "paper", "blog", "system", "systems"}
    bigrams = {
        f"{toks[i]} {toks[i + 1]}"
        for i in range(len(toks) - 1)
        if toks[i] not in generic and toks[i + 1] not in generic and toks[i] != toks[i + 1]
    }
    return metrics | bigrams


def _extract_metrics_only(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in METRIC_RE.findall(text):
        norm = re.sub(r"\s+", "", raw.lower().replace(",", ""))
        if len(norm) >= 2 and norm not in seen:
            seen.add(norm)
            out.append(raw.strip())
    return out


def _compute_lexical_kl_and_terms(
    target_tokens: list[str],
    background_counts: Counter[str],
    background_total: int,
    doc_freq: Counter[str],
    num_bg_docs: int,
    vocab_size: int,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Compute Shannon cross-entropy H(c || D), baseline corpus entropy H(D), KL divergence, and per-token bits."""
    if not target_tokens:
        return {
            "cross_entropy_bits": 0.0,
            "corpus_entropy_bits": 0.0,
            "excess_surprisal_bits": 0.0,
            "kl_divergence_bits": 0.0,
            "lexical_surprise": 0.0,
            "top_surprising_terms": [],
            "top_expected_terms": [],
        }

    c_counts = Counter(target_tokens)
    c_total = len(target_tokens)
    denom = float(background_total) + alpha * float(max(1, vocab_size))

    # Baseline Shannon entropy H(D) of the existing background corpus
    corpus_entropy = 0.0
    if background_total > 0:
        for bg_c in background_counts.values():
            p_w = bg_c / background_total
            if p_w > 0:
                corpus_entropy -= p_w * math.log2(p_w)

    cross_entropy = 0.0
    kl_div = 0.0
    unseen_tokens = 0
    term_bits: list[dict[str, Any]] = []

    for term, cnt in c_counts.items():
        p_c = cnt / c_total
        bg_c = background_counts.get(term, 0)
        if bg_c == 0:
            unseen_tokens += cnt
        p_bg = (bg_c + alpha) / denom
        bits = -math.log2(max(1e-12, p_bg))
        cross_entropy += p_c * bits
        kl_div += p_c * math.log2(max(1e-12, p_c / p_bg))
        term_bits.append(
            {
                "term": term,
                "count_in_doc": cnt,
                "corpus_doc_freq": doc_freq.get(term, 0),
                "corpus_doc_pct": round((doc_freq.get(term, 0) / max(1, num_bg_docs)) * 100.0, 1),
                "surprisal_bits": round(bits, 2),
            }
        )

    excess_bits = cross_entropy - corpus_entropy
    unseen_ratio = unseen_tokens / c_total
    # Length-invariant lexical surprise combining excess Shannon surprisal bits & OOV novelty ratio
    excess_norm = max(0.0, min(1.0, (excess_bits + 0.6) / 3.2))
    lexical_surprise = max(0.0, min(1.0, 0.55 * excess_norm + 0.45 * min(1.0, unseen_ratio * 1.45)))

    by_bits_desc = sorted(term_bits, key=lambda x: (-x["surprisal_bits"], -x["count_in_doc"], x["term"]))
    by_bits_asc = sorted(term_bits, key=lambda x: (x["surprisal_bits"], -x["corpus_doc_freq"], x["term"]))

    return {
        "cross_entropy_bits": round(cross_entropy, 3),
        "corpus_entropy_bits": round(corpus_entropy, 3),
        "excess_surprisal_bits": round(excess_bits, 3),
        "kl_divergence_bits": round(max(0.0, kl_div), 3),
        "unseen_term_ratio": round(unseen_ratio, 4),
        "lexical_surprise": round(lexical_surprise, 4),
        "top_surprising_terms": by_bits_desc[:8],
        "top_expected_terms": by_bits_asc[:6],
    }


def _admission_verdict(composite_surprise: float, nearest_sim: float) -> dict[str, str]:
    if nearest_sim >= 0.68 or composite_surprise < 0.38:
        return {
            "code": "redundant_echo",
            "label": "Redundant / Echo (Extract Delta Only or Reject)",
        }
    if composite_surprise >= 0.62:
        return {
            "code": "admit_hot",
            "label": "High Information Gain (Admit to Tier 0: Hot)",
        }
    return {
        "code": "consolidate_warm",
        "label": "Moderate Novelty (Consolidate to Tier 1: Warm Gist)",
    }


def _cosine_in_space(vec_a: Optional[np.ndarray], vec_b: Optional[np.ndarray]) -> Optional[float]:
    if vec_a is None or vec_b is None:
        return None
    if vec_a.shape != vec_b.shape:
        return None
    return float(np.dot(vec_a, vec_b))


def _containment_aware_sim(
    cos_val: float, terms_a: set[str], terms_b: set[str]
) -> float:
    """Pairwise semantic overlap combining in-space cosine with asymmetric containment for recaps."""
    if cos_val >= 0.42 and terms_a and terms_b:
        contain = len(terms_a & terms_b) / max(1, min(len(terms_a), len(terms_b)))
        return max(cos_val, 0.25 * cos_val + 0.75 * contain)
    return cos_val


def compute_corpus_surprise_profile(
    chunks: list[ChunkRecord],
    vectors: dict[str, np.ndarray],
    embedding_spec: Optional[EmbeddingSpec] = None,
    weights: Optional[SurpriseWeights] = None,
) -> dict[str, Any]:
    """Compute leave-one-out Corpus Surprise metrics and chronological arrival timeline."""
    w = (weights or SurpriseWeights()).normalized()
    if not chunks:
        return {
            "embedding_spec": embedding_spec.to_dict() if embedding_spec else None,
            "weights": {"semantic": w.semantic, "kl_lexical": w.kl_lexical, "claim_delta": w.claim_delta},
            "items": [],
            "arrival_timeline": [],
            "summary": {"avg_surprise": 0.0, "high_surprise_count": 0, "moderate_count": 0, "redundant_count": 0},
        }

    # Precompute tokens, term counts, claim signatures, and corpus background statistics
    tok_map: dict[str, list[str]] = {}
    term_set_map: dict[str, set[str]] = {}
    cnt_map: dict[str, Counter[str]] = {}
    sig_map: dict[str, set[str]] = {}
    metric_map: dict[str, list[str]] = {}
    total_counts: Counter[str] = Counter()
    total_df: Counter[str] = Counter()

    for c in chunks:
        cid = c.metadata.chunk_id
        full_text = f"{c.title}\n{c.content}"
        toks = _tokenize_terms(full_text)
        tok_map[cid] = toks
        term_set_map[cid] = set(toks)
        cnt = Counter(toks)
        cnt_map[cid] = cnt
        total_counts.update(cnt)
        for term in cnt:
            total_df[term] += 1
        sig_map[cid] = _extract_claim_signatures(full_text)
        metric_map[cid] = _extract_metrics_only(full_text)

    vocab_size = len(total_counts)
    n_docs = len(chunks)
    by_id = {c.metadata.chunk_id: c for c in chunks}

    # 1. Leave-one-out corpus surprise per document (excluding a canonical paper's own later derivatives from penalizing it)
    items: list[dict[str, Any]] = []
    for c in chunks:
        cid = c.metadata.chunk_id
        # Compare against peer corpus excluding self and (if canonical) excluding its own later derivative echoes
        peer_chunks = [
            o
            for o in chunks
            if o.metadata.chunk_id != cid
            and not (
                c.metadata.is_canonical
                and not o.metadata.is_canonical
                and c.metadata.echo_cluster_id is not None
                and o.metadata.echo_cluster_id == c.metadata.echo_cluster_id
            )
        ]
        bg_counts: Counter[str] = Counter()
        bg_df: Counter[str] = Counter()
        for o in peer_chunks:
            o_cnt = cnt_map[o.metadata.chunk_id]
            bg_counts.update(o_cnt)
            for term in o_cnt:
                bg_df[term] += 1
        bg_total = max(1, sum(bg_counts.values()))

        lex = _compute_lexical_kl_and_terms(
            target_tokens=tok_map[cid],
            background_counts=bg_counts,
            background_total=bg_total,
            doc_freq=bg_df,
            num_bg_docs=max(1, len(peer_chunks)),
            vocab_size=vocab_size,
        )

        # Semantic nearest-neighbor distance strictly inside the single embedding space
        vec_c = vectors.get(cid)
        sims: list[tuple[float, float, str]] = []
        for other in peer_chunks:
            oid = other.metadata.chunk_id
            raw_cos = _cosine_in_space(vec_c, vectors.get(oid))
            if raw_cos is not None:
                c_clamped = max(0.0, min(1.0, raw_cos))
                eff_sim = _containment_aware_sim(c_clamped, term_set_map[cid], term_set_map[oid])
                sims.append((eff_sim, c_clamped, oid))
        sims.sort(key=lambda x: (-x[0], x[2]))

        if sims:
            nn_eff, nn_cos, nn_id = sims[0]
            knn_avg = sum(s for s, _, _ in sims[:3]) / min(3, len(sims))
            semantic_surprise = round(max(0.0, min(1.0, 1.0 - (0.80 * nn_eff + 0.20 * knn_avg))), 4)
            nn_title = by_id[nn_id].title
        else:
            nn_eff, nn_cos, nn_id, nn_title, knn_avg = 0.0, 0.0, None, None, 0.0
            semantic_surprise = 1.0

        # Net-New Claim & Metric Uniqueness compared against earlier or higher-authority peer docs
        my_sigs = sig_map[cid]
        prior_sigs: set[str] = set()
        prior_metrics_norm: set[str] = set()
        my_rank = (
            -GENRE_PRIORITY.get(c.metadata.source_genre, 0),
            -c.metadata.authority_score,
            c.metadata.published_at_epoch,
        )
        for other in peer_chunks:
            oid = other.metadata.chunk_id
            o_rank = (
                -GENRE_PRIORITY.get(other.metadata.source_genre, 0),
                -other.metadata.authority_score,
                other.metadata.published_at_epoch,
            )
            if other.metadata.published_at_epoch < c.metadata.published_at_epoch or o_rank < my_rank:
                prior_sigs.update(sig_map[oid])
                for m_raw in metric_map[oid]:
                    prior_metrics_norm.add(re.sub(r"\s+", "", m_raw.lower().replace(",", "")))

        if my_sigs:
            novel_sigs = my_sigs - prior_sigs
            claim_delta = round(len(novel_sigs) / len(my_sigs), 4)
        else:
            claim_delta = 0.15

        novel_metrics: list[str] = []
        redundant_metrics: list[str] = []
        for m_raw in metric_map[cid]:
            norm = re.sub(r"\s+", "", m_raw.lower().replace(",", ""))
            if norm in prior_metrics_norm:
                redundant_metrics.append(m_raw)
            else:
                novel_metrics.append(m_raw)

        if metric_map[cid] and len(redundant_metrics) == len(metric_map[cid]) and not c.metadata.is_canonical:
            claim_delta = round(claim_delta * 0.20, 4)

        composite = round(
            max(
                0.0,
                min(
                    1.0,
                    w.semantic * semantic_surprise
                    + w.kl_lexical * lex["lexical_surprise"]
                    + w.claim_delta * claim_delta,
                ),
            ),
            4,
        )

        # Information yield normalized per 100 tokens
        total_bits = max(0.0, lex["cross_entropy_bits"]) * max(1, len(tok_map[cid]))
        bits_per_100_tok = round((total_bits / max(1, c.metadata.token_count)) * 100.0, 1)
        verdict = _admission_verdict(composite, nn_eff)

        items.append(
            {
                "chunk_id": cid,
                "title": c.title,
                "source_genre": c.metadata.source_genre,
                "memory_tier": c.metadata.memory_tier,
                "is_canonical": c.metadata.is_canonical,
                "published_at_epoch": c.metadata.published_at_epoch,
                "token_count": c.metadata.token_count,
                "parametric_novelty": c.metadata.parametric_novelty,
                "composite_surprise": composite,
                "semantic_surprise": semantic_surprise,
                "lexical_surprise": lex["lexical_surprise"],
                "claim_uniqueness": claim_delta,
                "kl_divergence_bits": lex["kl_divergence_bits"],
                "cross_entropy_bits": lex["cross_entropy_bits"],
                "excess_surprisal_bits": lex["excess_surprisal_bits"],
                "unseen_term_ratio": lex["unseen_term_ratio"],
                "bits_per_100_tokens": bits_per_100_tok,
                "nearest_neighbor": {
                    "chunk_id": nn_id,
                    "title": nn_title,
                    "cosine_similarity": round(nn_cos, 3),
                    "effective_overlap": round(nn_eff, 3),
                    "knn3_avg_similarity": round(knn_avg, 3),
                },
                "novel_metrics": novel_metrics[:6],
                "redundant_metrics": redundant_metrics[:6],
                "top_surprising_terms": lex["top_surprising_terms"],
                "top_expected_terms": lex["top_expected_terms"],
                "admission_verdict": verdict,
            }
        )

    # 2. Chronological Arrival-Order Bayesian Surprise Timeline (each doc vs ONLY earlier docs!)
    chron = sorted(chunks, key=lambda c: (c.metadata.published_at_epoch, c.metadata.chunk_id))
    seen_counts: Counter[str] = Counter()
    seen_df: Counter[str] = Counter()
    seen_sigs: set[str] = set()
    seen_ids: list[str] = []
    arrival_timeline: list[dict[str, Any]] = []

    for idx, c in enumerate(chron):
        cid = c.metadata.chunk_id
        if idx == 0:
            arr_sem = 1.0
            arr_lex = 1.0
            arr_claim = 1.0
            arr_kl = round(math.log2(max(2.0, float(len(set(tok_map[cid]))))), 2)
            arr_nn_sim = 0.0
            arr_nn_id = None
        else:
            vec_c = vectors.get(cid)
            prev_sims = []
            for pid in seen_ids:
                raw_s = _cosine_in_space(vec_c, vectors.get(pid))
                if raw_s is not None:
                    c_clamped = max(0.0, min(1.0, raw_s))
                    eff_s = _containment_aware_sim(c_clamped, term_set_map[cid], term_set_map[pid])
                    prev_sims.append((eff_s, pid))
            prev_sims.sort(key=lambda x: -x[0])
            arr_nn_sim, arr_nn_id = prev_sims[0] if prev_sims else (0.0, None)
            arr_sem = round(1.0 - arr_nn_sim, 4)

            lex_arr = _compute_lexical_kl_and_terms(
                target_tokens=tok_map[cid],
                background_counts=seen_counts,
                background_total=max(1, sum(seen_counts.values())),
                doc_freq=seen_df,
                num_bg_docs=len(seen_ids),
                vocab_size=max(vocab_size, len(set(seen_counts.keys()) | set(cnt_map[cid].keys()))),
            )
            arr_lex = lex_arr["lexical_surprise"]
            arr_kl = lex_arr["kl_divergence_bits"]
            my_sigs = sig_map[cid]
            arr_claim = round(len(my_sigs - seen_sigs) / len(my_sigs), 4) if my_sigs else 0.15

        arr_comp = round(
            max(0.0, min(1.0, w.semantic * arr_sem + w.kl_lexical * arr_lex + w.claim_delta * arr_claim)),
            4,
        )
        arrival_timeline.append(
            {
                "order": idx + 1,
                "chunk_id": cid,
                "title": c.title,
                "source_genre": c.metadata.source_genre,
                "is_canonical": c.metadata.is_canonical,
                "published_at_epoch": c.metadata.published_at_epoch,
                "arrival_surprise": arr_comp,
                "arrival_kl_bits": arr_kl,
                "max_prior_similarity": round(arr_nn_sim, 3),
                "closest_prior_id": arr_nn_id,
            }
        )

        # Update running prior knowledge state
        seen_counts.update(cnt_map[cid])
        for term in cnt_map[cid]:
            seen_df[term] += 1
        seen_sigs.update(sig_map[cid])
        seen_ids.append(cid)

    items.sort(key=lambda x: (-x["composite_surprise"], x["chunk_id"]))
    avg_s = round(sum(i["composite_surprise"] for i in items) / len(items), 4)
    return {
        "embedding_spec": embedding_spec.to_dict() if embedding_spec else None,
        "weights": {"semantic": w.semantic, "kl_lexical": w.kl_lexical, "claim_delta": w.claim_delta},
        "items": items,
        "arrival_timeline": arrival_timeline,
        "summary": {
            "avg_surprise": avg_s,
            "high_surprise_count": sum(1 for i in items if i["admission_verdict"]["code"] == "admit_hot"),
            "moderate_count": sum(1 for i in items if i["admission_verdict"]["code"] == "consolidate_warm"),
            "redundant_count": sum(1 for i in items if i["admission_verdict"]["code"] == "redundant_echo"),
            "vocab_size": vocab_size,
            "doc_count": n_docs,
        },
    }


def score_candidate_text_surprise(
    title: str,
    text: str,
    chunks: list[ChunkRecord],
    vectors: dict[str, np.ndarray],
    embedder: EmbeddingProvider,
    embedding_spec: Optional[EmbeddingSpec] = None,
    weights: Optional[SurpriseWeights] = None,
) -> dict[str, Any]:
    """Live sandbox: compute Corpus Surprise of a new incoming article against the existing KB (read-only)."""
    w = (weights or SurpriseWeights()).normalized()
    full_text = f"{title}\n{text}".strip()
    cand_toks = _tokenize_terms(full_text)
    cand_term_set = set(cand_toks)
    cand_sigs = _extract_claim_signatures(full_text)
    cand_metrics = _extract_metrics_only(full_text)
    cand_token_count = max(1, int(round(len(full_text.split()) * 1.32)))

    bg_counts: Counter[str] = Counter()
    bg_df: Counter[str] = Counter()
    bg_sigs: set[str] = set()
    bg_metrics_norm: set[str] = set()
    term_sets: dict[str, set[str]] = {}
    by_id = {c.metadata.chunk_id: c for c in chunks}

    for c in chunks:
        c_full = f"{c.title}\n{c.content}"
        c_toks = _tokenize_terms(c_full)
        term_sets[c.metadata.chunk_id] = set(c_toks)
        c_cnt = Counter(c_toks)
        bg_counts.update(c_cnt)
        for term in c_cnt:
            bg_df[term] += 1
        bg_sigs.update(_extract_claim_signatures(c_full))
        for m in _extract_metrics_only(c_full):
            bg_metrics_norm.add(re.sub(r"\s+", "", m.lower().replace(",", "")))

    vocab_size = len(set(bg_counts.keys()) | cand_term_set)
    lex = _compute_lexical_kl_and_terms(
        target_tokens=cand_toks,
        background_counts=bg_counts,
        background_total=max(1, sum(bg_counts.values())),
        doc_freq=bg_df,
        num_bg_docs=max(1, len(chunks)),
        vocab_size=vocab_size,
    )

    # Space-safe embedding comparison: only compute raw cosine if candidate embedder matches stored spec!
    emb_res = embedder.embed_documents({"__candidate__": full_text})
    cand_vec = emb_res.vectors.get("__candidate__")
    space_matched = embedding_spec is None or emb_res.spec == embedding_spec

    sims: list[tuple[float, float, str]] = []
    if space_matched and cand_vec is not None:
        for c in chunks:
            oid = c.metadata.chunk_id
            raw_s = _cosine_in_space(cand_vec, vectors.get(oid))
            if raw_s is not None:
                c_clamped = max(0.0, min(1.0, raw_s))
                eff_s = _containment_aware_sim(c_clamped, cand_term_set, term_sets[oid])
                sims.append((eff_s, c_clamped, oid))
        sims.sort(key=lambda x: (-x[0], x[2]))

    if sims:
        nn_eff, nn_cos, nn_id = sims[0]
        knn_avg = sum(s for s, _, _ in sims[:3]) / min(3, len(sims))
        semantic_surprise = round(max(0.0, min(1.0, 1.0 - (0.80 * nn_eff + 0.20 * knn_avg))), 4)
        top_neighbors = [
            {
                "chunk_id": oid,
                "title": by_id[oid].title,
                "source_genre": by_id[oid].metadata.source_genre,
                "cosine_similarity": round(raw_c, 3),
                "effective_overlap": round(eff_s, 3),
            }
            for eff_s, raw_c, oid in sims[:3]
        ]
    else:
        # Space-isolated fallback using lexical Jaccard overlap so we never mix embedding spaces
        jacc: list[tuple[float, str]] = []
        for c in chunks:
            c_set = term_sets[c.metadata.chunk_id]
            score = len(cand_term_set & c_set) / max(1, len(cand_term_set | c_set))
            jacc.append((score, c.metadata.chunk_id))
        jacc.sort(key=lambda x: (-x[0], x[1]))
        nn_eff, nn_id = jacc[0] if jacc else (0.0, None)
        semantic_surprise = round(max(0.0, min(1.0, 1.0 - nn_eff)), 4)
        top_neighbors = [
            {
                "chunk_id": oid,
                "title": by_id[oid].title,
                "source_genre": by_id[oid].metadata.source_genre,
                "cosine_similarity": round(s, 3),
                "effective_overlap": round(s, 3),
            }
            for s, oid in jacc[:3]
        ]

    claim_delta = round(len(cand_sigs - bg_sigs) / len(cand_sigs), 4) if cand_sigs else 0.15
    novel_metrics = [
        m for m in cand_metrics if re.sub(r"\s+", "", m.lower().replace(",", "")) not in bg_metrics_norm
    ]
    redundant_metrics = [
        m for m in cand_metrics if re.sub(r"\s+", "", m.lower().replace(",", "")) in bg_metrics_norm
    ]
    if cand_metrics and not novel_metrics:
        claim_delta = round(claim_delta * 0.25, 4)

    composite = round(
        max(
            0.0,
            min(
                1.0,
                w.semantic * semantic_surprise
                + w.kl_lexical * lex["lexical_surprise"]
                + w.claim_delta * claim_delta,
            ),
        ),
        4,
    )
    total_bits = max(0.0, lex["cross_entropy_bits"]) * max(1, len(cand_toks))
    bits_per_100 = round((total_bits / cand_token_count) * 100.0, 1)

    return {
        "title": title,
        "token_count": cand_token_count,
        "composite_surprise": composite,
        "semantic_surprise": semantic_surprise,
        "lexical_surprise": lex["lexical_surprise"],
        "claim_uniqueness": claim_delta,
        "kl_divergence_bits": lex["kl_divergence_bits"],
        "cross_entropy_bits": lex["cross_entropy_bits"],
        "excess_surprisal_bits": lex["excess_surprisal_bits"],
        "unseen_term_ratio": lex["unseen_term_ratio"],
        "bits_per_100_tokens": bits_per_100,
        "space_matched": space_matched,
        "embedding_spec": emb_res.spec.to_dict(),
        "computation_mode": emb_res.mode,
        "fallback_reason": emb_res.fallback_reason,
        "top_neighbors": top_neighbors,
        "novel_metrics": novel_metrics[:6],
        "redundant_metrics": redundant_metrics[:6],
        "top_surprising_terms": lex["top_surprising_terms"],
        "top_expected_terms": lex["top_expected_terms"],
        "admission_verdict": _admission_verdict(composite, nn_eff),
    }
