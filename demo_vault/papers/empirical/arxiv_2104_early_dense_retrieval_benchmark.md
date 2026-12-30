---
title: "Early Dense Passage Retrieval under Fixed 4k Context Windows (2021 Baseline)"
source_genre: empirical_paper
published: 2021-04-12
arxiv_id: "2104.01920"
venue: "EMNLP 2021"
citations: 310
tags: [rag, dpr, legacy-benchmark, dense-retrieval]
---

# Early Dense Passage Retrieval under Fixed 4k Context Windows (2021 Baseline)

## Abstract
This early 2021 benchmark evaluates bi-encoder dense passage retrieval under strict 4,096-token generation budgets. We recommend hard-capping retrieval at top-3 flat chunks with pure cosine similarity and no temporal decay or gist consolidation.

## Legacy Recommendations (Superseded)
- Pure cosine top-3 retrieval without lexical BM25 fusion or diversity reranking suffices for static Wikipedia QA.
- Because context windows cannot exceed 4k tokens, multi-document research synthesis and tiered warm-gist consolidation are impractical in standard RAG pipelines.
- Tracking freshness via prompt instructions alone is sufficient for slowly changing static corpora.
