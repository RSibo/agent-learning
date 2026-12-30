---
title: "ACT-R Base-Level Activation and Spaced Retrieval Decay in Long-Term Memory"
source_genre: foundational_paper
published: 2016-09-20
arxiv_id: "1609.06104"
venue: "Cognitive Science"
citations: 2150
tags: [memory, cognitive-science, act-r, forgetting, decay]
---

# ACT-R Base-Level Activation and Spaced Retrieval Decay in Long-Term Memory

## Abstract
Adaptive Control of Thought-Rational (ACT-R) models human declarative memory accessibility through power-law decay balanced by spaced utility reinforcement. Rather than binary erasure, memory traces lose base-level activation over elapsed intervals and regain strength upon successful retrieval events.

## Base-Level Activation Equation
The activation of a memory chunk $c$ at time $t$ across $N$ historical utility-weighted usage timestamps $t_i$ is:
$A(c, t) = \ln(\sum_{i=1}^N u_i \cdot (t - t_i)^{-d}) + \text{Prior}(c)$.

## Empirical Observations
- Power-law decay ($d \approx 0.5$) preserves a long tail of high-prior foundational principles far longer than exponential decay, avoiding catastrophic forgetting of structural theory.
- Reinforcing only verified outcome utility ($u_i > 0$ when a trace contributes to correct task completion) suppresses interference errors by 38.7% compared to frequency-only exposure reinforcement.
- Spaced rehearsal events across distinct contextual cues strengthen cross-domain retrieval pathways significantly better than massed repetition.
