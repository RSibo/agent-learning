---
title: "PathRAG: Flow-Based Relational Path Pruning for Graph-Augmented RAG"
source_genre: empirical_paper
published: 2026-03-14
arxiv_id: "2603.04026"
venue: "AAAI 2026"
citations: 112
tags: [rag, graph-rag, pruning, flow-pruning, agents]
---

# PathRAG: Flow-Based Relational Path Pruning for Graph-Augmented RAG

## Abstract
Graph-based RAG architectures frequently degrade not because of missing facts, but because flat node retrieval injects massive relational redundancy into prompts. PathRAG introduces resource-allocation flow pruning over indexing graphs to extract minimal high-value reasoning paths.

## Empirical Results
- Across six multi-hop reasoning datasets and five evaluation dimensions, flow-based path pruning reduces retrieved context tokens by **53.4%** compared to standard graph RAG baselines.
- Structured path-based prompting improves answer faithfulness by **+9.1%** and decreases hallucinated cross-entity conflation by 44.0%.
- Combining relational path deduplication with token-budget submodular selection cuts end-to-end prompt latency by 37.8% without sacrificing recall of rare multi-hop bridge documents.

## Limitations
Graph extraction overhead adds ~18% ingest compute; best paired with offline sleep-time consolidation jobs rather than synchronous write paths.
