# Technical Design Document: Agent Learning Workbench & Value-Driven Knowledge Metabolism

**Status:** Phase 1 Implementation Spec (v1.2 — Public Open-Source Release)
**Target Environment:** Strict read-only connection to a **local Obsidian vault directory** (`OBSIDIAN_VAULT_PATH`), containing **public-domain articles and papers only**. All workbench state, embeddings, gists, and audit logs live in an isolated sidecar store excluded from git.
**Publication Target:** Public GitHub repository built as an open educational workbench (**zero PII, zero proprietary or corporate-internal data, zero real vault snapshots**).

---

## 1. Executive Context & The Corpus Pollution Paradox

As an LLM knowledge base scales from hundreds to tens of thousands of articles and papers, naive expansion degrades retrieval—the **Corpus Pollution Paradox**:
- Dense embedding spaces crowd together; derivative blog posts outvote primary papers through sheer volume.
- Stale benchmarks linger with high lexical overlap, triggering outdated claims.
- Context window tokens are wasted reading foundational prose the generator LLM already memorized during pre-training.

Recent 2026 research confirms this shift: across 3,283 memory papers ([State of AI Agent Memory 2026](https://openchamber.dev/blog/agent-memory-research/)), forgetting is justified by **stale facts 2.5× more often than chance** (vs. 1.35× for cost/latency), and **admission control** (gating what enters long-term memory) rose from 1.9% of papers in 2024 to 10.2% in 2026. Unrestricted memory growth propagates errors and contaminates reasoning ([A Survey on the Evolution of LLM Agent Memory Mechanisms](https://aclanthology.org/2026.findings-acl.2069.pdf)).

---

## 2. Core Concepts: Forgetting, Value Scoring & Continuous Learning

### 2.1 Six Value-Driven Forgetting Mechanisms
1. **Parametric Redundancy & Surprisal ("LLM Mastery Pruning"):**
   `Novelty_param(c) = PPL_LLM(c)` (or `1 - MasteryScore(c)`). High-surprisal content (new empirical numbers, contrarian methodology) is high-value; low-surprisal textbook prose is demoted or compressed.
2. **Differentiated Cognitive Decay & Utility Reinforcement (ACT-R / Ebbinghaus):**
   `A(c, t) = ln( sum_{i=1..N_cited} [ u_i * (t - t_i)^(-d_genre) ] ) + Prior(c)`
   where `d_genre` decays fast for news/blogs and slowly for foundational theory, and `u_i` is **citation utility** (*used and cited* in final output, not merely retrieved).
3. **Expected Value of Information (EVoI) per Token:**
   `EVoI(c | q, M) = ( P(relevant | q) * E[Delta_U_M(c | S)] ) / ( Tokens(c)^alpha + DistractionRisk(c) )`
4. **Submodular Marginal Gain & Echo-Cluster Collapse:**
   `Delta_I(c | S) = V(c) * ( 1 - max_{s in S} sim(c, s)^gamma )`
   Offline clustering elects one **Canonical Anchor** (primary paper > survey > original author blog > third-party summary) and stores only *unique deltas* from derivative commentary.
5. **Epistemic Supersession (Deterministic Freshness vs. Age):**
   Track lightweight provenance links (`supersedes`, `replicates`, `refutes`, `summarizes`) in a sidecar metadata graph so newer benchmarks deterministically damp superseded claims (`0.15×` to `0.70×` depending on task mode) ([Governing Evolving Memory in LLM Agents](https://arxiv.org/html/2603.11768v1)).
6. **Tiered "Soft Forgetting" (Memory Metabolism):**
   - **Tier 0 (Hot Active):** Full chunks, tables, dense + sparse vectors.
   - **Tier 1 (Warm Consolidated / Gist):** 10–20× compressed structured claim card (thesis, key metrics, limitations, provenance URI).
   - **Tier 2 (Cold Archive):** Metadata + citation stub only; resurrected on explicit deep-dive or if re-cited.
   - **Tier 3 (Tombstone):** Excluded from ANN index; kept in a reversible audit log.

### 2.2 Continuous Learning: Sleep-Time Compute, Dreaming & Skill Libraries
- **Sleep-Time Compute ([Letta: Sleep-time Compute](https://www.letta.com/blog/sleep-time-compute/)):** Background idle-time passes reorganize raw articles into *learned context*.
- **Memory Consolidation (The Sleep Framework, 2026):** Transfers fragile short-term observations into stable long-term structures, then clears temporary fast buffers.
- **Dreaming for Self-Improvement:** Generates synthetic cross-domain scenarios/questions across disparate notes, filters for high-utility insights, and rehearses them.
- **Procedural Skill Libraries ([SKILL-KD](https://arxiv.org/html/2607.28048v4); [ACL 2026 Skill Library Survey](https://aclanthology.org/2026.acl-long.69.pdf)):** Distill successful vs. failed trajectories into reusable markdown skill cards (*Induction → Reuse → Refinement → Deprecation*).

---

## 3. System Architecture: Read-Only Local Vault + Two-Loop Control

**Core Safety Guarantee:** The workbench connects strictly to a **local Obsidian vault folder** (`OBSIDIAN_VAULT_PATH`) with **read-only permissions**. No note inside the vault is ever modified, moved, or deleted. All derived artifacts live in a separate **Sidecar Store** excluded from git.

1. **Offline Metabolism & Dream Loop (Batch Job):** Computes intrinsic signals (`authority_score`, `parametric_novelty`, `info_density`, `echo_cluster_id`, `is_canonical`), updates dynamic signals (`supersession_factor`, `utility_ema`, `memory_tier`), enforces the **Sleeping Beauty Guardrail**, and outputs the **Morning Sleep/Dream Digest**.
2. **Online Retrieval & Reranking Loop (Per Query, Task-Mode Aware):**
   - **Stage A (Recall):** Hybrid Dense + SQLite FTS5 BM25 over `hot` and `warm_gist` (`top_n = 60–100`, cold fallback below `cold_fallback_threshold`).
   - **Stage B (Relevance Calibration):** Normalized relevance `S_rel(q, c)` in `[0, 1]`.
   - **Stage C (Task-Aware Fusion):**
     `Score_M(q, c) = w_rel*S_rel + w_nov*S_nov + w_auth*S_auth + w_rec*S_rec(t) + w_util*S_util`
     multiplied by `supersession_factor` and `canonical_multiplier`.
   - **Stage D (Submodular Token-Budget Selection):** Value-Weighted MMR up to token budget `B_M`.

### Embedding Space & Degradation Invariants
1. **Strict `(provider, model, dims)` Tagging:** Every cached embedding vector is tagged with its exact `(provider, model, dims)` tuple. Raw cosine scores are never mixed across mismatched embedding spaces—switching providers or dimensions either triggers re-indexing or fuses ranks via **Reciprocal Rank Fusion (RRF)** only.
2. **Transparent Provenance Badges:** Zero-key offline heuristics and transient API fallback outputs are explicitly badged (`heuristic_offline` or `fallback_offline` with reason) across API payloads and UI widgets; transient API errors never silently impersonate LLM judgments.

### Task-Mode Profiles (Starting Weights)

| Parameter | Precision Q&A | Research Summary | Executive Briefing |
| :--- | :---: | :---: | :---: |
| **w_rel** | `0.48` | `0.30` | `0.28` |
| **w_nov** | `0.16` | `0.26` | `0.14` |
| **w_auth** | `0.16` | `0.20` | `0.26` |
| **w_rec** | `0.10` | `0.12` | `0.22` |
| **w_util** | `0.10` | `0.12` | `0.10` |
| **MMR Diversity (lambda_M)** | `0.80` | `0.55` | `0.65` |
| **Preferred Tiers** | `hot` (+ `cold` fallback) | `hot` + `warm_gist` | `warm_gist` + `hot` |
| **Derivative Multiplier** | `0.45` | `0.65` | `0.35` |
| **Superseded Multiplier** | `0.25` | `0.70` | `0.15` |
| **Token Budget (B_M)** | `3,500` | `12,000` | `6,000` |

---

## 4. Exploratory Learning Workbench: 8 Interactive Modules

1. **Task-Mode Lens & Weight Mixer**
2. **Decay & Half-Life Curve Sculptor** (with "+ Simulate Citation Event")
3. **2D Value Landscape (Quadrant Explorer):** Core Pillars, Sleeping Beauties, Echo/Noise Magnets, Dead Weight
4. **Echo-Cluster & Canonicalization Inspector**
5. **Parametric Mastery & Information-Density Gauge**
6. **Counterfactual Forgetting Lab ("What-If Pareto Simulator")**
7. **Epistemic Drift & Supersession Radar**
8. **Live Policy Diff, YAML Exporter & Dream/Skill Digest**

---

## 5. Data & Configuration Contract (Phase 1: Public Articles Only)

- **Sidecar Chunk Metadata Schema (12 Core Fields):** `chunk_id`, `source_genre` (`foundational_paper`, `empirical_paper`, `survey_review`, `engineering_blog`, `news_commentary_blog`), `published_at_epoch`, `token_count`, `authority_score`, `parametric_novelty`, `info_density`, `echo_cluster_id`, `is_canonical`, `superseded_by`, `utility_ema` (initialized to `0.5` for 30 days), `memory_tier` (`hot`, `warm_gist`, `cold`, `tombstone`) + optional `gist_text`.
- **Policy Config:** Versioned `config/rag_value_policy.yaml`.

---

## 6. Evaluation Metrics: Exact Formulas & Calculation Procedures

1. **Value Density (VD):** `(Supported Novel Claims in Output) / (Retrieved Context Tokens / 1000)` — target `+25%` uplift vs. unpruned baseline.
2. **Regret Rate (RR):** `(Golden Queries missing >=1 answer-critical fact due to Tier 2/3 demotion) / (Total Golden Queries)` — target `< 5%`.
3. **Noise Magnet Ratio (NMR):** `(Retrieved Top-K Chunks NEVER cited in final answer) / (Total Retrieved Top-K Chunks)` — target `< 0.40`.
4. **Temporal Accuracy / Stale-Fact Leakage:** `TA = (Claims consistent with latest non-superseded source) / (Total Time-Sensitive Claims)` (`SFL = 1 - TA`) — target `TA >= 0.95`.
5. **Retrieval Precision@K & Echo Diversity:** `Precision@K = (Relevant Unique-Cluster Chunks in Top-K) / K`; `Diversity = (Unique echo_cluster_ids in Top-K) / K` — target `Diversity >= 0.85` for Summaries.
6. **Rollback Rate & Gist Faithfulness:** `RollbackRate = (Manually restored Cold/Tombstone chunks) / (Total demoted chunks)` — target `< 0.03`; Gist Faithfulness (numeric/claim entailment) `>= 0.95`.

---

## 7. Automated Testing Strategy

1. **Read-Only Vault Isolation Tests:** Fail closed on write/delete/rename; assert 0 SHA-256 checksum changes after full pipeline runs.
2. **Path Sandbox & Anti-Leakage Tests:** Reject `../` path traversal, symlinks resolving outside `OBSIDIAN_VAULT_PATH`, hidden dotfiles, non-`.md`/`.txt` extensions, and verify CI leak scanners (`scripts/leak_scan.py` + `gitleaks`) pass.
3. **Policy Schema & Determinism Unit Tests:** Validate YAML weights sum to `1.0 ± 0.001`, monotonic tier thresholds, decay floors, citation-only ACT-R reinforcement, and provider/embedding space invariants.
4. **Guardrail & Invariant Tests:** Sleeping Beauty protection (`>= warm_gist`), cold-start exploration (`utility_ema = 0.50` + `exploration_epsilon`), echo-cluster collapse, and gist faithfulness gate.
5. **Golden Eval Regression & Reversibility Tests:** Counterfactual CI check failing if `Regret Rate > 5%` or `Stale-Fact Leakage > 5%`; bit-identical audit-log rollback verification.

---

## 8. Public GitHub Safety, Data Isolation & Anti-Leakage Guardrails

- **Zero PII / Zero Proprietary Data:** No personal identifiers, local machine usernames/absolute home paths, API keys, credentials, or corporate-internal data/code anywhere in the repo, tests, or generated digests.
- **Strict Local Path Allowlisting:** Resolve symlinks (`realpath`) on every read and hard-reject anything outside `OBSIDIAN_VAULT_PATH` (or an explicit allowlisted subfolder). Allowlist `.md` and `.txt` only.
- **Blocked External Connectors:** No personal email, chat, cloud-drive, or corporate-domain connectors in Phase 1.
- **Pre-Commit & CI Leak Scanning:** Enforce `gitleaks` plus `scripts/leak_scan.py` regex rules blocking email addresses, phone numbers, internal domains, API keys, and absolute home paths.
- **Gitignore & Synthetic Fixtures:** Ignore all sidecar databases, embeddings, cached vault snapshots, `.env` files, and audit logs. Use synthetic-only test fixtures in the public repository.
