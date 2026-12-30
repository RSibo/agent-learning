# Value-Driven Forgetting & Knowledge Prioritization for Large-Scale RAG

When a Retrieval-Augmented Generation (RAG) knowledge base scales from hundreds to tens or hundreds of thousands of academic papers and blog posts, **more data eventually makes retrieval worse**. This is the *Corpus Pollution Paradox*: dense embedding spaces crowd together, derivative blog posts outvote primary papers via sheer volume, outdated benchmarks linger with high lexical overlap, and your LLM wastes context window tokens reading facts it already memorized during pre-training.

This conceptual companion guide covers:
1. **Six foundational concepts** for forgetting, decaying, and prioritizing knowledge by *informational value* and *expected value*.
2. **An Exploratory Workbench blueprint** with 8 interactive widgets to test policies safely before modifying production pipelines.
3. **A starting configuration** with scoring math, task-mode profiles (Precision Q&A, Research Summaries, Executive Briefings), and the pluggable YAML + metadata contract implemented in this repository.

---

## 1. Six Core Concepts for Forgetting & Value-Based Prioritization

Rather than thinking of forgetting as binary deletion, treat your RAG corpus as a **living memory economy** with finite attention (context window), finite signal-to-noise capacity (nearest-neighbor space), and distinct downstream consumers.

### Concept 1: Parametric Redundancy & Surprisal ("LLM Mastery Pruning")
A large fraction of public blogs and older tutorials repeat foundational concepts your generator LLM already knows cold.
* **Core Idea:** Measure a chunk's **Marginal Information Gain** relative to your base LLM's parametric knowledge:
  $$\text{Novelty}_{\text{param}}(c) = \text{PPL}_{\text{LLM}}(c) \quad \text{or} \quad 1 - \text{MasteryScore}(c)$$
* **Practical Meaning:** High-surprisal content (new empirical benchmarks, niche negative results, contrarian methodology details) has high *informational value*. Low-surprisal textbook prose has low marginal value and is a prime candidate for gist compression or demotion.

### Concept 2: Differentiated Cognitive Decay & Utility Reinforcement (ACT-R / Ebbinghaus)
Not all knowledge ages at the same rate. An engineering blog about an API decays in months; a foundational theory paper stays valid for decades.
* **Core Idea:** Adapt the **ACT-R base-level activation** equation to RAG with **genre-specific half-lives** and **outcome-weighted reinforcement**:
  $$A(c, t) = \ln \left( \sum_{i=1}^{N_{\text{cited}}} u_i \cdot (t - t_i)^{-d_{\text{genre}}} \right) + \text{Prior}(c)$$
  where $d_{\text{genre}}$ decays fast for news/blogs and slowly for foundational theory/surveys, and $u_i$ is **citation utility**—whether the chunk was actually *used and cited* in a final output, **not** merely retrieved.

### Concept 3: Expected Value of Information (EVoI) per Token
A chunk's value depends on **what artifact you are building** and **how many context tokens it consumes**:
$$\text{EVoI}(c \mid q, M) = \frac{P(\text{relevant} \mid q) \cdot \mathbb{E}[\Delta U_M(c \mid \mathcal{S})]}{\text{Tokens}(c)^\alpha + \text{DistractionRisk}(c)}$$

| Dimension | Precision Q&A | Research Summary | Executive Briefing |
| :--- | :--- | :--- | :--- |
| **What creates $\Delta U$?** | Exact facts, definitions, formulas, edge cases, primary evidence | Broad methodological coverage, competing schools of thought, limitations, citations | High-level consensus, strategic implications, recent inflection points, authoritative synthesis |
| **Tolerance for Blogs** | Low (unless official docs/code walkthroughs) | Moderate (paired with primary papers) | Low-Moderate (high-authority analysis only; suppress hype) |
| **Temporal Sensitivity** | Medium | Low-Medium (preserve foundational lineage + frontier) | High (stale trends hurt executive credibility) |
| **Ideal Granularity** | Fine chunks (250–400 tokens) + parent context | Medium chunks + structured abstracts/tables | Consolidated gists + survey/review syntheses |

### Concept 4: Submodular Marginal Gain & Echo-Cluster Collapse
In a mixed papers + blogs corpus, one viral arXiv paper often spawns dozens of derivative blog posts paraphrasing the same abstract.
* **Core Idea:** Treat retrieval and corpus pruning as **submodular optimization**:
  $$\Delta I(c \mid \mathcal{S}) = V(c) \cdot \left(1 - \max_{s \in \mathcal{S}} \text{sim}(c, s)^\gamma \right)$$
* **Index-Time Action:** Cluster near-duplicate paraphrases offline, elect one **Canonical Anchor** (primary peer-reviewed paper > systematic survey > original author blog > third-party summary), and preserve only unique deltas from derivatives.

### Concept 5: Epistemic Supersession (Deterministic Freshness vs. Age)
Wall-clock age is a blunt proxy for staleness. Maintain lightweight **epistemic provenance links** (`supersedes`, `replicates`, `refutes`, `summarizes`) in a sidecar metadata graph so newer empirical findings deterministically damp superseded claims per task mode.

### Concept 6: Tiered "Soft Forgetting" (Memory Metabolism)
Never start with destructive hard deletion. Consolidate aging or redundant chunks into compact **Warm Gists** (10–20× smaller structured claim cards preserving thesis, key metrics, limitations, and provenance URI), archive low-utility items into reversible **Cold Archive** stubs, and record every transition in a rollback-capable audit log.

```mermaid
flowchart LR
    Ingest["Read-Only Obsidian Note"] --> T0["Tier 0: Hot Active\n(Full Chunks + FTS5 + Embeddings)"]
    T0 -->|"Low utility / High redundancy /\nDecayed score"| T1["Tier 1: Warm Consolidated\n(Compressed Structured Gist Card)"]
    T1 -->|"Superseded / Zero utility\nover 2 half-lives"| T2["Tier 2: Cold Archive\n(Metadata + Citation Stub Only)"]
    T2 -->|"Explicit deep-dive OR\nRe-cited / Restored"| T0
    T2 -->|"Duplicate / Stale Noise"| T3["Tier 3: Tombstone\n(Excluded from ANN; Reversible Log)"]
```

---

## 2. Two-Loop Control Architecture & Pluggable Policy

This workbench separates:
1. **Offline Metabolism Loop** (`src/agent_learning/metabolism.py`): Computes intrinsic novelty, density, authority, echo clusters, supersession edges, tiered soft forgetting, Sleep/Dream digests, and staged procedural skill cards.
2. **Online Task-Aware Retrieval Loop** (`src/agent_learning/retrieval.py`): Executes hybrid FTS5 BM25 + dense retrieval (strictly within matching `(provider, model, dims)` spaces or RRF-rank fusion only), task-mode EVoI fusion, cold-start exploration, and submodular Value-Weighted MMR under a token budget.

See `config/rag_value_policy.yaml` for the live pluggable YAML schema and `docs/AGENT_LEARNING_WORKBENCH_TECH_DESIGN.md` for full evaluation formulas and automated test suite requirements.
