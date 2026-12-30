---
title: "Don't Ask the LLM to Track Freshness: Deterministic Epistemic Supersession in RAG"
source_genre: empirical_paper
published: 2026-05-31
arxiv_id: "2606.01435"
venue: "arXiv"
citations: 98
supersedes: ["arxiv_2104_early_dense_retrieval_benchmark", "deprecated_2023_chunk_size_heuristics", "hot_take_4k_context_rag_dead_2023"]
tags: [rag, freshness, supersession, temporal-accuracy, epistemic]
---

# Don't Ask the LLM to Track Freshness: Deterministic Epistemic Supersession in RAG

## Abstract
Prompting an LLM to resolve conflicting timestamps inside a retrieved context window fails reliably whenever stale documents outnumber newer corrections. We propose deterministic epistemic supersession edges stored in a sidecar provenance graph to govern evolving facts before generation.

## Mechanism & Benchmarks
- Maintain typed provenance edges (`supersedes`, `replicates`, `refutes`, `summarizes`) linking newer benchmark papers and official errata to earlier claims.
- Apply deterministic task-mode damping multipliers (`0.15x` for Executive Briefings, `0.25x` for Precision QA, `0.70x` for historical Research Summaries) during online reranking.
- On evolving ML benchmark corpora, deterministic supersession cuts **stale-fact leakage from 28.4% down to 2.1%** (raising Temporal Accuracy to **97.9%**) compared to timestamp-only prompting.
- Explicitly supersedes legacy 2021-2023 assumptions claiming 4k context windows cap RAG to top-3 passages or justify mixing uncalibrated raw cosine scores across retrievers.

## Limitations
Automated conflict detection produces ~11% false-positive supersession candidates on nuanced methodological caveats; human-in-the-loop verification via a Drift Radar keeps precision above 98%.
