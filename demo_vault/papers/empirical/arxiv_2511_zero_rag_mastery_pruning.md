---
title: "Zero-RAG: Pruning Corpus Redundancy via LLM Mastery Scores"
source_genre: empirical_paper
published: 2025-11-04
arxiv_id: "2511.00505"
venue: "arXiv"
citations: 145
tags: [rag, pruning, parametric-knowledge, mastery-score, llm]
---

# Zero-RAG: Pruning Corpus Redundancy via LLM Mastery Scores

## Abstract
External RAG corpora routinely store millions of tokens of foundational textbook explanations that modern large language models already encode accurately in parametric weights. Zero-RAG introduces a Mastery-Score probe to quantify parametric redundancy and prune high-mastery passages from the active retrieval index.

## Methodology & Quantitative Findings
- For each candidate passage $c$, compute parametric novelty as $\text{Novelty}_{\text{param}}(c) = 1 - \text{MasteryScore}(c)$ via token perplexity and cloze-completion accuracy against the base LLM.
- Pruning passages with $\text{MasteryScore}(c) \ge 0.85$ achieves a **41.2% active index reduction** while simultaneously delivering a **+6.8% F1 gain** on multi-hop technical QA benchmarks.
- High-surprisal passages containing newly published 2025-2026 empirical ablations, exact failure rates, and contrarian hyperparameters provide 3.4x higher marginal information gain per token than generic introductory tutorials.

## Limitations
Parametric mastery shifts whenever the underlying generator LLM is upgraded; mastery scores should be version-tagged to the model family and treated as soft compression triggers rather than permanent deletion.
