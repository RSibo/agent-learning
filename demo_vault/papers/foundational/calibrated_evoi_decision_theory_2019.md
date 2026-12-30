---
title: "Expected Value of Information Under Finite Context and Attention Budgets"
source_genre: foundational_paper
published: 2019-11-08
arxiv_id: "1911.03588"
venue: "NeurIPS"
citations: 890
tags: [decision-theory, evoi, information-value, attention]
---

# Expected Value of Information Under Finite Context and Attention Budgets

## Abstract
Classical relevance ranking assumes every relevant document yields equal marginal decision benefit. We derive an Expected Value of Information (EVoI) per token framework tailored to distinct downstream cognitive tasks: precision question answering, comprehensive literature synthesis, and executive decision briefings.

## Theoretical Formulation
For a query $q$ and downstream task mode $M$, the expected net value of admitting chunk $c$ into context set $S$ is:
$\text{EVoI}(c \mid q, M) = \frac{P(\text{relevant} \mid q) \cdot E[\Delta U_M(c \mid S)]}{\text{Tokens}(c)^\alpha + \text{DistractionRisk}(c)}$.

## Implications for Task-Aware Ranking
- Precision QA maximizes exact primary evidence density ($w_{\text{rel}} \approx 0.48$, focused MMR $\lambda \approx 0.80$).
- Research summaries reward broad methodological novelty and multi-school lineage ($\lambda \approx 0.55$, preserving historical context).
- Executive briefings weight epistemic authority and temporal freshness heavily while penalizing distraction risk from redundant commentary by 65%.
