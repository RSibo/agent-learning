# Agent Learning Workbench — Value-Driven Forgetting & Knowledge Metabolism for RAG

An open-source exploratory workbench for learning, testing, and tuning **value-driven forgetting**, **cognitive decay**, **echo-cluster collapse**, **Expected Value of Information (EVoI) retrieval**, and **sleep-time consolidation** over a **read-only local Obsidian vault** of public academic papers and technical blogs.

> **Safety First:** This repository is strictly read-only against `OBSIDIAN_VAULT_PATH`. No file in your Obsidian vault is ever modified, moved, or deleted—all embeddings, FTS5 indexes, gists, epistemic edges, and rollback audit logs live in an isolated sidecar SQLite store excluded from git.

---

## Why This Exists: The Corpus Pollution Paradox

As a RAG knowledge base scales from hundreds to tens of thousands of arXiv papers and blogs, naive append-only indexing degrades retrieval quality:
- **Echo-chamber dilution:** One viral arXiv paper spawns dozens of paraphrased blog recaps that outvote primary sources via keyword-packed headlines.
- **Parametric redundancy:** Modern LLMs waste context window tokens reading textbook explanations they already memorized during pre-training.
- **Stale-fact leakage:** Outdated 2021–2023 benchmarks linger with high lexical similarity and contradict newer empirical evidence.
- **The Sleeping Beauty trap:** Naive LRU caching evicts rarely queried foundational papers and negative results right before a deep literature synthesis needs them.

---

## Core Architecture & Mechanisms

1. **Parametric Redundancy & Surprisal ("LLM Mastery Pruning")** — Scores `parametric_novelty = 1 - MasteryScore` and span-level information density so high-surprisal empirical evidence stays Hot while textbook boilerplate compresses to Warm Gists.
2. **Genre-Differentiated ACT-R Cognitive Decay** — Separates half-lives and floor asymptotes across `foundational_paper` (power-law, slow tail), `empirical_paper`, `survey_review`, `engineering_blog`, and `news_commentary_blog`, reinforcing **only verified cited-in-answer events** (never raw top-k retrieval hits).
3. **Task-Aware EVoI & Value-Weighted MMR** — Adapts weights, diversity (`mmr_lambda`), supersession damping, and token budgets across three downstream lenses: **Precision Q&A**, **Research Summary**, and **Executive Briefing**.
4. **Echo-Cluster Collapse & Canonical Anchor Election** — Detects near-duplicate paraphrase clusters within a single embedding space and elects one Canonical Anchor (primary paper > survey > engineering blog > derivative recap).
5. **Deterministic Epistemic Supersession** — Maintains typed provenance edges (`supersedes`, `replicates`, `refutes`, `summarizes`) in a sidecar graph to damp outdated claims deterministically rather than asking the LLM to guess freshness.
6. **4-Tier Reversible Soft Forgetting + Sleep/Dream Consolidation** — Transitions chunks through `hot → warm_gist → cold → tombstone` with a **Sleeping Beauty Guardrail**, a **Gist Faithfulness Gate (≥ 95% numeric preservation)**, human approval queues for Cold/Tombstone archiving, bit-identical audit-log rollback, cross-domain **Sleep/Dream Digests**, and staged **Procedural Skill Cards**.

---

## Quickstart (Zero API Keys Required)

Out of the box, `agent-learning` runs **100% locally with zero API keys** and zero heavyweight ML downloads (using SQLite FTS5 BM25 + hashed n-gram TF-IDF embeddings + explicitly badged offline heuristics) on the bundled 22-note synthetic AI/Agents/ML demo vault (`demo_vault/`).

```bash
git clone https://github.com/RSibo/agent-learning.git
cd agent-learning

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Launch the 8-module interactive Workbench UI at http://127.0.0.1:8000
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

## CLI Commands

```bash
agent-learning serve                  # Launch interactive 8-module Workbench UI (127.0.0.1:8000)
agent-learning ingest --clear         # Re-ingest OBSIDIAN_VAULT_PATH into sidecar store
agent-learning metabolize --dry-run   # Preview tier transitions & echo clusters without writing
agent-learning eval                   # Run 6-metric Golden Evaluation regression report
agent-learning sleep-dream            # Run cross-domain Dreaming & Procedural Skill distillation
```

---

## Testing & Public-Repo Anti-Leakage Verification

All 5 automated test suites from `docs/AGENT_LEARNING_WORKBENCH_TECH_DESIGN.md` run via `pytest`:

```bash
pytest -v
ruff check src tests scripts
python scripts/leak_scan.py
```

1. **Suite 1 (`tests/test_01_readonly_vault_isolation.py`):** Verifies fail-closed write guards and 0 SHA-256 checksum changes across the vault after full ingest, metabolism, dreaming, and eval passes.
2. **Suite 2 (`tests/test_02_path_sandbox_and_anti_leakage.py`):** Verifies path traversal, external symlink, hidden dotfile, and extension allowlist rejections plus static PII/secret/path leak scanner enforcement.
3. **Suite 3 (`tests/test_03_policy_schema_and_determinism.py`):** Verifies YAML weight-sum and threshold invariants, citation-only ACT-R reinforcement, Gemini single-item concurrent RPC fan-out + L2/MRL/Vertex ADC handling, embedding-space isolation, and explicit fallback badging.
4. **Suite 4 (`tests/test_04_guardrails_and_invariants.py`):** Verifies Sleeping Beauty protection, cold-start exploration slots, canonical anchor election over echo blogs, and the ≥ 95% Gist Faithfulness gate.
5. **Suite 5 (`tests/test_05_golden_eval_and_reversibility.py`):** Verifies Golden Eval CI regression thresholds (`Regret Rate <= 5%`, `Stale-Fact Leakage <= 5%`, `Echo Diversity >= 85%`), FastAPI endpoint smoke checks, and bit-identical audit-log rollback.

---

## Documentation
- [Technical Design Document](docs/AGENT_LEARNING_WORKBENCH_TECH_DESIGN.md)
- [Conceptual Specification & Scoring Equations](docs/rag_memory_forgetting_workbench.md)
- [Pluggable Policy Schema (`config/rag_value_policy.yaml`)](config/rag_value_policy.yaml)

## License
MIT — see [LICENSE](LICENSE).
