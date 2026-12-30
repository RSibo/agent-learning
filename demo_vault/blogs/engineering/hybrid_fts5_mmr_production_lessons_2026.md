---
title: "Production Hybrid Search Lessons: SQLite FTS5 BM25, MRL Embeddings, and Space Isolation"
source_genre: engineering_blog
published: 2026-08-18
url: "https://eng-notes.example.org/hybrid-fts5-mmr-2026"
authority: 0.76
tags: [engineering, sqlite-fts5, bm25, embeddings, mrl, mmr]
---

# Production Hybrid Search Lessons: SQLite FTS5 BM25, MRL Embeddings, and Space Isolation

## Practical Takeaways from 50M-Chunk RAG Systems
1. **Zero-Dependency Local Hybrid Baseline:** SQLite FTS5 BM25 paired with lightweight hashed n-gram TF-IDF vectors gives a surprisingly strong local baseline with zero heavyweight model downloads—ideal for exploratory workbenches and CI determinism.
2. **Matryoshka (MRL) Dimensions & L2 Normalization:** When truncating modern embedding models (e.g., `gemini-embedding-2` at 768 or 1536 dims), always apply explicit L2 normalization (`v / ||v||_2`) after truncation and distinguish `RETRIEVAL_DOCUMENT` from `RETRIEVAL_QUERY` task types.
3. **Never Fuse Batch Strings Blindly:** For multimodal-capable embedding APIs, dispatch single-item concurrent RPCs rather than passing a list of unrelated document strings in one `contents` payload, which can fuse distinct chunks into a single pooled vector.
4. **Embedding-Space Isolation Invariant:** Tag every cached vector with `(provider, model, dims)`. Never mix raw cosine similarity scores across different providers or fallback embedders—either trigger a clean re-index or fuse exclusively via Reciprocal Rank Fusion (RRF) ranks.
