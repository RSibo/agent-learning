---
title: "Guide-RAG: Evidence-Driven Corpus Curation vs. Unfiltered Primary Literature Dumps"
source_genre: empirical_paper
published: 2025-10-17
arxiv_id: "2510.15782"
venue: "arXiv"
citations: 76
tags: [rag, corpus-curation, systematic-reviews, executive-briefing]
---

# Guide-RAG: Evidence-Driven Corpus Curation vs. Unfiltered Primary Literature Dumps

## Abstract
Adding every available preprint and blog post into a flat RAG vector index degrades decision-oriented synthesis. Guide-RAG evaluates six corpus configurations ranging from single guidelines to unfiltered massive literature databases using LLM-as-a-judge faithfulness and comprehensiveness metrics.

## Findings
- Combining authoritative systematic reviews with curated high-value primary papers outperforms unfiltered raw literature dumps by **+14.3% on executive synthesis clarity** and **+11.2% on citation faithfulness**.
- Unfiltered corpora suffer from high Noise Magnet Ratios (0.64 vs. 0.29 after curation) because verbose, keyword-dense secondary commentary crowds out concise primary empirical evidence.
- Task-specific retrieval routing—preferring consolidated reviews for briefings and granular primary chunks for precision Q&A—maximizes expected value across heterogeneous user intents.
