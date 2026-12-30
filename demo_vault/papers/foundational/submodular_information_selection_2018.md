---
title: "Foundations of Submodular Information Maximization for Diverse Retrieval"
source_genre: foundational_paper
published: 2018-06-14
arxiv_id: "1806.04912"
venue: "ICML"
citations: 1420
tags: [ml, submodular, retrieval, diversity, mmr]
---

# Foundations of Submodular Information Maximization for Diverse Retrieval

## Abstract
In large-scale document retrieval and extractive summarization, marginal utility exhibits diminishing returns when redundant passages are added to a finite context window. We formalize context assembly as monotone submodular maximization under a knapsack token budget.

## Key Results & Theorems
- Given a facility-location coverage objective over a corpus similarity matrix, greedy Value-Weighted Maximal Marginal Relevance (MMR) achieves a $(1 - 1/e) \approx 63.2\%$ worst-case approximation ratio to the NP-hard optimal subset.
- Marginal information gain $\Delta I(c \mid S) = V(c) \cdot (1 - \max_{s \in S} \text{sim}(c, s)^\gamma)$ prevents near-duplicate echo paraphrases from saturating top-k slots.
- Under heterogeneous passage lengths, normalizing marginal gain by $\text{Tokens}(c)^\alpha$ with $\alpha \in [0.15, 0.35]$ yields a +19.4% gain in unique supported claims per 1,000 tokens over unweighted greedy selection.

## Limitations
Requires well-calibrated pairwise similarity inside a single normalized embedding space; mixing raw cosine scores across incompatible vector models breaks monotonicity guarantees.
