---
title: "SKILL-KD: Contrastive Distillation of Agent Trajectories into Procedural Skill Libraries"
source_genre: empirical_paper
published: 2026-07-19
arxiv_id: "2607.28048"
venue: "arXiv"
citations: 89
tags: [agents, skill-library, continual-learning, sleep-time-compute, distillation]
---

# SKILL-KD: Contrastive Distillation of Agent Trajectories into Procedural Skill Libraries

## Abstract
Declarative RAG retrieval supplies factual passages, yet agents repeatedly rediscover the same research workflows and retrieval heuristics from scratch. SKILL-KD pairs sleep-time trajectory mining with contrastive distillation to compile reusable markdown procedural skill cards.

## Sleep-Time Consolidation & Skill Lifecycle
- **Induction -> Reuse -> Refinement -> Deprecation:** Nightly sleep-time compute compares high-citation successful retrieval trajectories against failed noise-magnet runs to distill explicit procedural rules.
- Pairing cross-domain **Dreaming** (synthetic multi-document synthesis questions rehearsed offline) with procedural skill induction lifts multi-step agent benchmark success from **58.2% to 74.6%** (+16.4 absolute points).
- Ablating the offline dreaming phase causes cross-document fact recall accuracy to drop from 49.1% to 36.4%, confirming that active cross-cluster rehearsal prevents isolation of sparse knowledge islands.

## Limitations
Auto-promoting unreviewed skills risks encoding brittle heuristics; staging distilled skill cards for human review keeps regression rates near zero.
