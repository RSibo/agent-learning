---
title: "Memory as Metabolism: Four-Tier Soft Forgetting and Cognitive Gist Consolidation"
source_genre: empirical_paper
published: 2026-04-13
arxiv_id: "2604.12034"
venue: "arXiv"
citations: 134
supersedes: ["arxiv_2104_early_dense_retrieval_benchmark"]
tags: [memory, metabolism, gist, soft-forgetting, agents]
---

# Memory as Metabolism: Four-Tier Soft Forgetting and Cognitive Gist Consolidation

## Abstract
Hard deleting aging documents from an agent knowledge base introduces irreversible regret when historical evidence is later required. Inspired by biological memory consolidation, we frame corpus maintenance as four-tier soft forgetting: Hot Active, Warm Consolidated Gist, Cold Archive, and reversible Tombstone.

## Architecture & Evaluation
- **Tier 0 (Hot Active):** Full chunks with hybrid lexical + dense vectors for high-EVoI core pillars.
- **Tier 1 (Warm Gist):** Structured 10x compressed claim cards preserving exact thesis, key numeric metrics, experimental limitations, and source provenance URI.
- **Tier 2 (Cold Archive) & Tier 3 (Tombstone):** Excluded from default ANN fan-out unless fallback confidence drops below threshold or a human triggers deep-dive resurrection; every transition writes a bit-identical rollback audit entry.
- Across 40,000 academic ML chunks, Tier 0 -> Tier 1 consolidation cuts active index token footprint by **61.8%** while maintaining **96.4% numeric gist faithfulness** and keeping query Regret Rate at **1.9%**.

## Limitations
Unconstrained LLM summarization drops ~14% of critical numeric bounds unless guarded by an automated numeric-entailment Gist Faithfulness Gate (>= 0.95).
