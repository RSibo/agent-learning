---
title: "Negative Results on Naive LRU Cache Eviction in Research RAG Knowledge Bases"
source_genre: empirical_paper
published: 2025-12-09
arxiv_id: "2512.19842"
venue: "NeurIPS Workshop"
citations: 64
tags: [rag, lru, forgetting, sleeping-beauties, negative-results]
---

# Negative Results on Naive LRU Cache Eviction in Research RAG Knowledge Bases

## Abstract
Borrowing Least-Recently-Used (LRU) eviction policies from web caching appears attractive for controlling vector index growth. We present negative empirical results demonstrating that recency-only or retrieval-count-only forgetting systematically destroys long-tail scientific knowledge.

## Key Failure Modes Quantified
- **The Sleeping Beauty Tragedy:** Naive LRU eviction demotes or deletes **31.5% of rarely queried foundational proofs and negative-result papers** within 180 days, driving Regret Rate to 24.8% during cross-domain literature reviews.
- **Rich-Get-Richer Noise Loops:** Reinforcing chunks by raw top-k retrieval count rather than verified *cited-in-answer* utility amplifies clickbait blog summaries by 2.9x over 90 days.
- **Mitigation:** Enforcing a **Sleeping Beauty Guardrail** (protecting chunks with `authority_score >= 0.80` and `parametric_novelty >= 0.70` at or above `warm_gist`) alongside an `8%` cold-start exploration budget cuts Regret Rate from 24.8% to 2.7%.
