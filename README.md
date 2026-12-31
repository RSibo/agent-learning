# Agent Learning Workbench — Value-Driven Forgetting, Information Surprise & Memory Metabolism for RAG

An open-source exploratory workbench for studying, simulating, and tuning **information-theoretic data surprise**, **value-driven forgetting**, **cognitive memory decay**, **echo-cluster collapse**, **Expected Value of Information (EVoI) retrieval**, and **sleep-time consolidation** over a **read-only local Obsidian vault** of public academic papers and technical blogs.

> **Safety First:** This repository is strictly read-only against `OBSIDIAN_VAULT_PATH`. No file in your Obsidian vault is ever modified, moved, or deleted—all embeddings, FTS5 indexes, gists, epistemic edges, and rollback audit logs live in an isolated sidecar SQLite store excluded from git.

---

## Two Ways to Explore the Workbench

| Mode | Entry Point | Best For | Requirements |
| :--- | :--- | :--- | :--- |
| **1. Zero-Install Standalone HTML Workbench** | [`docs/index.html`](docs/index.html) | Instant desktop & iPhone exploration—5 Guided Interactive Labs, **Data Surprise** (with hover/tap intuition popovers & live incoming-article sandbox), Decay Sculptor, 2D Value Quadrant, Echo & Drift Radar, Counterfactual Pareto Frontier, and live YAML export on all 22 demo notes & 12 Golden Queries. | Any modern browser (no Python, no server, no API keys). Also GitHub Pages-ready (`Settings → Pages → /docs`). |
| **2. Live Python / FastAPI Workbench** | `agent-learning serve` ([`src/agent_learning/static/index.html`](src/agent_learning/static/index.html)) | Connecting read-only to your own local Obsidian vault (`OBSIDIAN_VAULT_PATH`), running live SQLite FTS5 BM25 + vector ingestion, plug-in Gemini/OpenAI/Ollama embeddings, audit-logged tier transitions, rollback, and Golden Eval regressions. | Python 3.10+ (zero API keys required for default local mode). |

---

## Computer Science Topics Explored (Quick Reference)

This project treats a growing RAG knowledge base as a **governed memory system** rather than an append-only document dump. The table below maps each capability in the workbench to its underlying Computer Science / IR / Cognitive Systems foundations:

| CS Domain | Concept / Algorithm | Core Intuition & Formulation | Failure Mode Addressed | Implementation |
| :--- | :--- | :--- | :--- | :--- |
| **Information Theory** | **Corpus-Relative Shannon Surprisal, Cross-Entropy & Excess Bits** | Leave-one-out Dirichlet-smoothed vocabulary prior `P_D(w) = (cnt + α) / (N + α·|V|)`; token self-information `I(w) = −log₂ P_D(w)`; length-invariant **Excess Surprisal** `H(c ∥ D) − H(D)` blended with unseen Out-of-Vocabulary (`OOV`) ratio, alongside `D_KL(P_c ∥ P_D)` and chronological **Bayesian Arrival-Order Surprise**. | Naive TF/cosine misses whether a note introduces *new bits of information* vs. recycled domain buzzwords; raw KL inflates on short snippets. | [`surprise.py`](src/agent_learning/surprise.py), [`docs/index.html`](docs/index.html) |
| **Information Theory & LLM Probing** | **Parametric Redundancy ("LLM Mastery Pruning")** | Scores `parametric_novelty = 1 − MasteryScore(c)` and span-level information density so textbook explanations already encoded in model weights compress to compact gists while empirical ablations remain Hot. | Wasting finite context-window tokens retrieving generic tutorials the generator LLM already knows. | [`metabolism.py`](src/agent_learning/metabolism.py), [`providers/local_zero_key.py`](src/agent_learning/providers/local_zero_key.py) |
| **Metric-Space Geometry & IR** | **Semantic Vector Distance, Asymmetric Containment & Echo-Cluster Collapse** | Measures `S_sem = 1 − (0.80·nn_eff + 0.20·kNN3)` inside a single vector space; uses asymmetric **Szymkiewicz–Simpson containment** (`0.25·cos + 0.75·contain` when `cos ≥ 0.42`) to cluster near-duplicate recaps and elect a single **Canonical Anchor** (`primary paper > survey > eng blog > recap`). | **Echo-chamber dilution:** short viral blog recaps defeat symmetric cosine similarity and crowd out primary papers in Top-k retrieval. | [`metabolism.py`](src/agent_learning/metabolism.py), [`surprise.py`](src/agent_learning/surprise.py) |
| **Representation Learning & Hybrid Search** | **Strict Embedding-Space Isolation, Matryoshka (MRL) Vectors & RRF** | Tags every cached vector with `(provider, model, dims)`; enforces explicit L2 normalization after MRL truncation; fuses heterogeneous sparse (SQLite **FTS5 BM25**) and dense rankings strictly via **Reciprocal Rank Fusion (RRF)**—never mixing raw cosines across incompatible spaces. | Silent score corruption when switching embedding models, truncating MRL dimensions, or falling back to local embeddings. | [`providers/gemini.py`](src/agent_learning/providers/gemini.py), [`retrieval.py`](src/agent_learning/retrieval.py) |
| **Decision Theory & Submodular Optimization** | **Expected Value of Information (EVoI) & Value-Weighted MMR** | Relevance-gated utility density `EVoI(c ∣ q, M) = P(rel ∣ q) · E[ΔU_M(c ∣ S)] / (Tokens(c)^α + DistractionRisk)` paired with greedy **Maximal Marginal Relevance (MMR)** (`(1 − 1/e)` monotone submodular approximation under a knapsack token budget) across 3 task lenses (`Q&A`, `Summary`, `Briefing`). | High-authority but off-topic papers hijacking Q&A, or redundant chunks consuming the context budget with diminishing marginal gain. | [`retrieval.py`](src/agent_learning/retrieval.py), [`config.py`](src/agent_learning/config.py) |
| **Cognitive Architecture & Temporal Dynamics** | **ACT-R Base-Level Activation & Citation-Only Reinforcement** | Genre-stratified **power-law vs. exponential decay** (`foundational_paper` slow tail + floor asymptote vs. fast-decaying `news_commentary_blog`), reinforcing utility EMA **only on verified cited-in-answer attribution** rather than raw retrieval hits. | **Matthew Effect / feedback-loop amplification** where noisy chunks retrieved often (but never cited) reinforce themselves forever. | [`metabolism.py`](src/agent_learning/metabolism.py) |
| **Online Learning & Cache Eviction** | **Sleeping Beauty Guardrail & Explore–Exploit Cold-Start Bandits** | Protects high-authority, high-novelty, rarely queried foundational proofs (`≥ Warm Gist`) against recency eviction and reserves an **8% exploration slot** with neutral `0.50` cold-start priors for unretrieved notes. | **The Sleeping Beauty trap:** naive LRU / frequency eviction archives foundational proofs and negative results right before synthesis needs them. | [`metabolism.py`](src/agent_learning/metabolism.py), [`retrieval.py`](src/agent_learning/retrieval.py) |
| **Knowledge Representation & Non-Monotonic Logic** | **Deterministic Epistemic Supersession DAG** | Maintains typed provenance edges (`supersedes`, `replicates`, `refutes`, `summarizes`) in a sidecar graph to apply deterministic task-aware damping (`0.15×` Briefings, `0.25×` Q&A, `0.70×` Historical Summaries) before generation—plus **Net-New Claim & Metric Delta** (`|Claims(c) \ Prior|`). | **Stale-fact leakage:** LLMs unreliably adjudicate conflicting dates/claims inside prompt context; derivative notes re-quote old numbers as news. | [`store.py`](src/agent_learning/store.py), [`retrieval.py`](src/agent_learning/retrieval.py), [`surprise.py`](src/agent_learning/surprise.py) |
| **Memory Hierarchies & Compression** | **4-Tier Reversible Soft Forgetting, Faithfulness Gate & Audit Rollback** | Softly transitions chunks across `Hot → Warm Gist → Cold Archive → Tombstone`, enforcing a deterministic **≥ 95% Numeric Faithfulness Gate** on compressed gists, human approval queues for Cold/Tombstone archiving, and bit-identical audit-log rollback. | Irreversible knowledge loss from hard deletion, and numeric hallucination/omission during unconstrained LLM summarization. | [`metabolism.py`](src/agent_learning/metabolism.py), [`store.py`](src/agent_learning/store.py) |
| **Complementary Learning Systems (CLS)** | **Offline Sleep/Dream Consolidation & Procedural Skill Distillation** | Offline batch consolidation synthesizes cross-domain **Dream Digests** linking distant papers and distills recurring reasoning trajectories into human-staged **Procedural Skill Cards**. | Fragmented declarative facts that never generalize into reusable cross-document synthesis or agent workflows. | [`metabolism.py`](src/agent_learning/metabolism.py), [`providers/base.py`](src/agent_learning/providers/base.py) |
| **IR Evaluation & Security Engineering** | **Counterfactual Pareto Frontier & Fail-Closed Read-Only Sandboxing** | Evaluates policies over 12 Golden Queries on 6 metrics (**Value Density**, **Regret Rate**, **Temporal Accuracy**, **Echo Diversity**, **Noise Magnet Ratio**, **Gist Faithfulness**) while enforcing `realpath()` path-jails, symlink/dotfile blocking, and static anti-leakage scanning. | Optimizing storage compression blindly while silently increasing answer regret, or risking accidental mutation/leakage of personal notes. | [`evaluation.py`](src/agent_learning/evaluation.py), [`vault.py`](src/agent_learning/vault.py), [`scripts/leak_scan.py`](scripts/leak_scan.py) |

---

## Quickstart

### Option A: Open the Standalone HTML Workbench Immediately (Zero Setup)

Clone the repository and open [`docs/index.html`](docs/index.html) directly in any desktop or mobile browser—no Python install, server, or API keys needed:

```bash
git clone https://github.com/RSibo/agent-learning.git
open agent-learning/docs/index.html   # macOS (or xdg-open on Linux / open in any browser)
```

> **Tip (GitHub Pages):** You can also host [`docs/index.html`](docs/index.html) directly from your fork or this repo by enabling **Settings → Pages → Deploy from branch (`main`, `/docs`)**, making the interactive workbench usable from your iPhone Safari anywhere.

### Option B: Run the Live FastAPI Workbench (Zero API Keys Required by Default)

Out of the box, `agent-learning` runs **100% locally with zero API keys** and zero heavyweight ML downloads (using SQLite FTS5 BM25 + hashed n-gram TF-IDF embeddings + explicitly badged offline heuristics) on the bundled 22-note synthetic AI/Agents/ML demo vault (`demo_vault/`).

```bash
git clone https://github.com/RSibo/agent-learning.git
cd agent-learning

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Launch the 8-tab interactive Workbench UI at http://127.0.0.1:8000
agent-learning serve
```

### Pointing at Your Own Local Obsidian Vault (Read-Only)

```bash
cp .env.example .env
# Edit .env (gitignored) and set OBSIDIAN_VAULT_PATH to a local folder of public articles/papers:
# OBSIDIAN_VAULT_PATH=/path/to/your/public_obsidian_kb
# Optional subfolder allowlist:
# OBSIDIAN_ALLOWED_SUBFOLDER=public_articles

agent-learning serve
```

The connector resolves `realpath()` on every file, hard-rejects `..` path traversal, external symlinks, hidden dotfiles (`.obsidian`, `.git`, `.env`), and non-`.md`/`.txt` files, and auto-detects genre, dates, citations, and `supersedes` links from Obsidian YAML frontmatter, folders, and filenames.

---

## Plug-in LLM & Embedding Providers

| Provider | How to Enable | Embedding Model & Key Details |
| :--- | :--- | :--- |
| **Zero-Key Local (Default)** | `AGENT_LEARNING_PROVIDER=local` (or `auto` with no keys) | SQLite FTS5 BM25 + `hashed-ngram-tfidf-v1` (384d, L2-normalized). Zero `sentence-transformers` dependency. |
| **Gemini (Primary Plug-in)** | `pip install -e ".[gemini]"` + set `GEMINI_API_KEY` **or** `GOOGLE_GENAI_USE_VERTEXAI=true` + `GOOGLE_CLOUD_PROJECT` | Uses `google-genai`, targets `gemini-embedding-2` with configurable MRL `GEMINI_EMBEDDING_DIMS` (e.g., `768` or `1536`), explicit L2 normalization, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types, and **single-item concurrent RPC fan-out** (never passing batched strings that fuse into one multimodal vector). |
| **OpenAI (Optional)** | Set `OPENAI_API_KEY` | `text-embedding-3-small` (configurable dims) + `gpt-4o-mini` via lightweight `httpx`. |
| **Ollama (Optional)** | Set `OLLAMA_BASE_URL=http://localhost:11434` | `nomic-embed-text` + `llama3.2` locally via `httpx`. |

### Enforced Runtime Invariants
1. **Strict Embedding-Space Isolation:** Every cached vector is tagged with `(provider, model, dims)`. Raw cosine scores are **never** mixed across different providers, models, dimensions, or fallback embedders—switching spaces either fuses exclusively via **Reciprocal Rank Fusion (RRF)** ranks or prompts a clean re-index.
2. **Transparent Degradation Badges:** Offline heuristic outputs (`HEURISTIC / OFFLINE`) and transient API fallbacks (`FALLBACK OFFLINE` with error details) are explicitly badged across API payloads and every UI widget—transient API failures never silently masquerade as live LLM judgments.

---

## Repository Structure

```text
agent-learning/
├── docs/
│   ├── index.html                              # Zero-install standalone HTML workbench (desktop + mobile + GitHub Pages)
│   ├── AGENT_LEARNING_WORKBENCH_TECH_DESIGN.md # System architecture, schema, & security specification
│   └── rag_memory_forgetting_workbench.md      # Conceptual design & scoring equations
├── config/
│   └── rag_value_policy.yaml                   # Pluggable policy schema (priors, EVoI weights, guardrails, tiers)
├── demo_vault/                                 # 22 synthetic AI/Agents/ML arXiv papers, surveys, & echo blogs
├── demo_vault_eval/
│   └── golden_queries.json                     # 12 Golden Queries spanning Q&A, Research Summary, & Executive Briefing
├── src/agent_learning/
│   ├── surprise.py                             # Corpus-Relative Surprise engine (Semantic Dist, Shannon Bits, Claim Delta)
│   ├── metabolism.py                           # ACT-R decay, echo clusters, 4-tier soft forgetting, faithfulness gate & dreaming
│   ├── retrieval.py                            # Relevance-gated EVoI, Value-Weighted MMR, supersession damping, RRF
│   ├── providers/                              # Zero-key local + Gemini (MRL/L2/fan-out) + OpenAI + Ollama adapters
│   ├── vault.py                                # Fail-closed read-only Obsidian vault connector & path sandbox
│   ├── store.py                                # Isolated sidecar SQLite + FTS5 + epistemic edge & rollback audit store
│   ├── evaluation.py                           # 6-metric Golden Evaluation & Counterfactual Pareto sweep runner
│   ├── config.py                               # Policy YAML validator & environment configuration
│   ├── models.py                               # Core domain schemas & runtime provenance metadata
│   ├── api.py                                  # FastAPI backend + /api/surprise & /api/surprise/candidate endpoints
│   ├── cli.py                                  # `agent-learning` CLI entrypoint
│   └── static/index.html                       # Live 8-tab FastAPI Workbench UI
├── tests/                                      # 6 automated pytest suites (21 tests)
└── scripts/leak_scan.py                        # Public-repo static PII, secret, and local-path leak scanner
```

---

## CLI Commands

```bash
agent-learning serve                  # Launch live 8-tab FastAPI Workbench UI (127.0.0.1:8000)
agent-learning ingest --clear         # Re-ingest OBSIDIAN_VAULT_PATH into isolated sidecar store
agent-learning metabolize --dry-run   # Preview tier transitions & echo clusters without writing
agent-learning eval                   # Run 6-metric Golden Evaluation regression report
agent-learning sleep-dream            # Run cross-domain Dreaming & Procedural Skill distillation
```

---

## Testing & Public-Repo Anti-Leakage Verification

All 6 automated test suites (`21` tests) plus lint and static anti-leakage checks run locally and in GitHub Actions CI:

```bash
pytest -v
ruff check src tests scripts
python scripts/leak_scan.py
```

1. **Suite 1 ([`tests/test_01_readonly_vault_isolation.py`](tests/test_01_readonly_vault_isolation.py)):** Verifies fail-closed write guards and 0 SHA-256 checksum changes across the vault after full ingest, metabolism, dreaming, and eval passes.
2. **Suite 2 ([`tests/test_02_path_sandbox_and_anti_leakage.py`](tests/test_02_path_sandbox_and_anti_leakage.py)):** Verifies path traversal, external symlink, hidden dotfile, and extension allowlist rejections plus static PII/secret/path leak scanner enforcement.
3. **Suite 3 ([`tests/test_03_policy_schema_and_determinism.py`](tests/test_03_policy_schema_and_determinism.py)):** Verifies YAML weight-sum and threshold invariants, citation-only ACT-R reinforcement, Gemini single-item concurrent RPC fan-out + L2/MRL/Vertex ADC handling, embedding-space isolation, and explicit fallback badging.
4. **Suite 4 ([`tests/test_04_guardrails_and_invariants.py`](tests/test_04_guardrails_and_invariants.py)):** Verifies Sleeping Beauty protection, cold-start exploration slots, canonical anchor election over echo blogs, and the ≥ 95% Gist Faithfulness gate.
5. **Suite 5 ([`tests/test_05_golden_eval_and_reversibility.py`](tests/test_05_golden_eval_and_reversibility.py)):** Verifies Golden Eval CI regression thresholds (`Regret Rate <= 5%`, `Stale-Fact Leakage <= 5%`, `Echo Diversity >= 85%`), FastAPI endpoint smoke checks, and bit-identical audit-log rollback.
6. **Suite 6 ([`tests/test_06_corpus_surprise.py`](tests/test_06_corpus_surprise.py)):** Verifies Corpus-Relative Surprise separation between novel primary papers and derivative recap echoes, chronological arrival-order timelines, read-only candidate scoring, and `/api/surprise` + `/api/surprise/candidate` endpoints.

---

## Documentation
- [Zero-Install Standalone Interactive Workbench (`docs/index.html`)](docs/index.html)
- [Technical Design Document](docs/AGENT_LEARNING_WORKBENCH_TECH_DESIGN.md)
- [Conceptual Specification & Scoring Equations](docs/rag_memory_forgetting_workbench.md)
- [Pluggable Policy Schema (`config/rag_value_policy.yaml`)](config/rag_value_policy.yaml)

## License
MIT — see [LICENSE](LICENSE).
