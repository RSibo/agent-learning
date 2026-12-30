---
title: "Rethinking Memory in AI Agents: Taxonomy, Operations, and Long-Term Management"
source_genre: survey_review
published: 2025-05-27
arxiv_id: "2505.00675"
venue: "ACM Computing Surveys"
citations: 420
tags: [survey, agent-memory, taxonomy, consolidation, forgetting]
---

# Rethinking Memory in AI Agents: Taxonomy, Operations, and Long-Term Management

## Abstract
We unify recent literature on LLM agent memory across three representations—parametric memory, contextual-unstructured memory, and contextual-structured memory—and classify six core lifecycle operations spanning management (consolidation, indexing, updating, forgetting) and utilization (retrieval, integration).

## Taxonomy Highlights
- **Consolidation vs. Forgetting:** Effective long-term memory pairs active compression (distilling episodic transcripts into structured semantic gists) with reversible forgetting tiers rather than unbounded append-only storage.
- **Multi-Source Conflict Resolution:** Combining heterogeneous academic papers and practitioner blogs requires explicit authority priors, canonical deduplication, and provenance tracking to avoid cross-textual contradiction.
- **Observability First:** Instrumenting citation-in-output attribution before turning on automated forgetting policies is essential to measure real Noise Magnet Ratios.
