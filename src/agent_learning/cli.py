"""Command-line entry point for the Agent Learning Workbench."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import uvicorn

from .api import WorkbenchRuntime, create_app
from .evaluation import load_golden_queries


def _load_dotenv_if_present(repo_root: Path) -> None:
    env_file = repo_root / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent.parent
    _load_dotenv_if_present(repo_root)

    parser = argparse.ArgumentParser(
        prog="agent-learning",
        description="Value-driven knowledge forgetting, memory metabolism, and EVoI retrieval workbench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch the interactive 8-module Workbench UI & API.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--vault", default=None, help="Override OBSIDIAN_VAULT_PATH (read-only).")
    p_serve.add_argument("--provider", default=None, help="auto|local|gemini|openai|ollama")

    p_ingest = sub.add_parser("ingest", help="Run read-only ingest from OBSIDIAN_VAULT_PATH into sidecar store.")
    p_ingest.add_argument("--vault", default=None)
    p_ingest.add_argument("--clear", action="store_true")
    p_ingest.add_argument("--provider", default=None)

    p_metab = sub.add_parser("metabolize", help="Run Offline Metabolism pass (dry-run or apply).")
    p_metab.add_argument("--vault", default=None)
    p_metab.add_argument("--dry-run", action="store_true")
    p_metab.add_argument("--auto-apply-cold", action="store_true")

    p_eval = sub.add_parser("eval", help="Run 6-metric Golden Evaluation regression suite.")
    p_eval.add_argument("--vault", default=None)
    p_eval.add_argument("--golden", default=str(repo_root / "demo_vault_eval" / "golden_queries.json"))

    p_dream = sub.add_parser("sleep-dream", help="Run Sleep-Time Dreaming & Skill Distillation cycle.")
    p_dream.add_argument("--vault", default=None)

    args = parser.parse_args(argv)

    vault_path = Path(args.vault or os.getenv("OBSIDIAN_VAULT_PATH", str(repo_root / "demo_vault")))
    sidecar_path = Path(os.getenv("SIDECAR_DB_PATH", str(repo_root / "sidecar" / "workbench.db")))
    policy_path = Path(os.getenv("POLICY_PATH", str(repo_root / "config" / "rag_value_policy.yaml")))
    subfolder = os.getenv("OBSIDIAN_ALLOWED_SUBFOLDER") or None

    if args.command == "serve":
        app = create_app(
            vault_path=vault_path,
            sidecar_db_path=sidecar_path,
            policy_path=policy_path,
            allowed_subfolder=subfolder,
            provider_override=args.provider,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    rt = WorkbenchRuntime(
        vault_path=vault_path,
        sidecar_db_path=sidecar_path,
        policy_path=policy_path,
        allowed_subfolder=subfolder,
        provider_override=getattr(args, "provider", None),
        auto_bootstrap=(args.command != "ingest"),
    )

    if args.command == "ingest":
        res = rt.metabolism.ingest_vault(rt.vault, clear_existing=args.clear)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "metabolize":
        res = rt.metabolism.run_metabolism(
            dry_run=args.dry_run,
            stage_cold_for_approval=not args.auto_apply_cold,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "eval":
        golden = load_golden_queries(args.golden)
        res = rt.evaluator.evaluate_golden_set(golden)
        print(json.dumps(res["metrics"], indent=2))
        return 0

    if args.command == "sleep-dream":
        res = rt.metabolism.run_sleep_dream_cycle()
        print(json.dumps(res, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
