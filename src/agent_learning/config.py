"""Validated YAML policy schema, loader, serializer, and diff engine."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .models import MemoryTier, SourceGenre, TaskMode

DecayCurve = Literal["power_law", "exponential"]


class SourcePrior(BaseModel):
    half_life_days: float = Field(..., gt=0)
    decay_curve: DecayCurve = "exponential"
    retention_floor: float = Field(..., ge=0.0, le=1.0)
    base_authority: float = Field(..., ge=0.0, le=1.0)


class UtilityReinforcementConfig(BaseModel):
    signal: Literal["cited_in_answer"] = "cited_in_answer"
    ema_alpha: float = Field(0.20, gt=0.0, le=1.0)
    cold_start_prior: float = Field(0.50, ge=0.0, le=1.0)
    cold_start_days: int = Field(30, ge=0)
    exploration_epsilon: float = Field(0.08, ge=0.0, le=0.5)


class SleepingBeautyGuardrail(BaseModel):
    enabled: bool = True
    min_authority: float = Field(0.80, ge=0.0, le=1.0)
    min_novelty: float = Field(0.70, ge=0.0, le=1.0)
    protected_min_tier: MemoryTier = "warm_gist"


class TierThresholds(BaseModel):
    hot_min_retention: float = Field(0.62, ge=0.0, le=1.0)
    warm_gist_min_retention: float = Field(0.32, ge=0.0, le=1.0)
    cold_archive_min_retention: float = Field(0.12, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_monotonic_thresholds(self) -> "TierThresholds":
        if not (
            self.hot_min_retention
            > self.warm_gist_min_retention
            > self.cold_archive_min_retention
            >= 0.0
        ):
            raise ValueError(
                "Tier thresholds must be strictly monotonic: "
                "hot_min_retention > warm_gist_min_retention > cold_archive_min_retention >= 0"
            )
        return self


class GistCompressionConfig(BaseModel):
    target_ratio: float = Field(0.15, gt=0.0, le=1.0)
    min_faithfulness: float = Field(0.95, ge=0.0, le=1.0)
    preserve_fields: list[str] = Field(
        default_factory=lambda: ["thesis", "key_metrics", "limitations", "provenance_uri"]
    )


class MetabolismConfig(BaseModel):
    echo_cluster_cosine_threshold: float = Field(0.68, ge=0.50, le=0.99)
    derivative_penalty_multiplier: float = Field(0.50, ge=0.05, le=1.0)
    parametric_mastery_prune_above: float = Field(0.85, ge=0.50, le=1.0)
    utility_reinforcement: UtilityReinforcementConfig = Field(
        default_factory=UtilityReinforcementConfig
    )
    sleeping_beauty_guardrail: SleepingBeautyGuardrail = Field(
        default_factory=SleepingBeautyGuardrail
    )
    tier_thresholds: TierThresholds = Field(default_factory=TierThresholds)
    gist_compression: GistCompressionConfig = Field(default_factory=GistCompressionConfig)


class TaskWeights(BaseModel):
    relevance: float = Field(..., ge=0.0, le=1.0)
    novelty: float = Field(..., ge=0.0, le=1.0)
    authority: float = Field(..., ge=0.0, le=1.0)
    recency: float = Field(..., ge=0.0, le=1.0)
    utility: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum_to_one(self) -> "TaskWeights":
        total = self.relevance + self.novelty + self.authority + self.recency + self.utility
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"TaskWeights must sum to 1.0 ± 0.001 (got {total:.6f})")
        return self


class TaskProfile(BaseModel):
    weights: TaskWeights
    mmr_lambda: float = Field(0.70, ge=0.0, le=1.0)
    token_length_exponent: float = Field(0.25, ge=0.0, le=1.0)
    token_budget: int = Field(4000, ge=250)
    allowed_tiers: list[MemoryTier] = Field(default_factory=lambda: ["hot", "warm_gist"])
    cold_fallback_threshold: float = Field(0.55, ge=0.0, le=1.0)
    superseded_multiplier: float = Field(0.25, ge=0.0, le=1.0)
    derivative_multiplier: float = Field(0.50, ge=0.0, le=1.0)

    @field_validator("allowed_tiers")
    @classmethod
    def validate_non_empty_tiers(cls, tiers: list[MemoryTier]) -> list[MemoryTier]:
        if not tiers:
            raise ValueError("allowed_tiers must contain at least one memory tier")
        return tiers


class ValuePolicy(BaseModel):
    policy_version: str = "1.0.0"
    source_priors: dict[SourceGenre, SourcePrior]
    metabolism: MetabolismConfig = Field(default_factory=MetabolismConfig)
    task_profiles: dict[TaskMode, TaskProfile]

    @model_validator(mode="after")
    def validate_required_keys(self) -> "ValuePolicy":
        required_genres: set[SourceGenre] = {
            "foundational_paper",
            "empirical_paper",
            "survey_review",
            "engineering_blog",
            "news_commentary_blog",
        }
        missing_genres = required_genres - set(self.source_priors.keys())
        if missing_genres:
            raise ValueError(f"Missing required source_priors genres: {sorted(missing_genres)}")

        required_modes: set[TaskMode] = {"qa", "research_summary", "executive_briefing"}
        missing_modes = required_modes - set(self.task_profiles.keys())
        if missing_modes:
            raise ValueError(f"Missing required task_profiles modes: {sorted(missing_modes)}")
        return self


def default_policy() -> ValuePolicy:
    """Return the built-in optimal starting policy matching config/rag_value_policy.yaml."""
    return ValuePolicy.model_validate(
        {
            "policy_version": "1.0.0",
            "source_priors": {
                "foundational_paper": {
                    "half_life_days": 3650,
                    "decay_curve": "power_law",
                    "retention_floor": 0.45,
                    "base_authority": 0.92,
                },
                "empirical_paper": {
                    "half_life_days": 730,
                    "decay_curve": "exponential",
                    "retention_floor": 0.20,
                    "base_authority": 0.85,
                },
                "survey_review": {
                    "half_life_days": 1095,
                    "decay_curve": "power_law",
                    "retention_floor": 0.35,
                    "base_authority": 0.90,
                },
                "engineering_blog": {
                    "half_life_days": 365,
                    "decay_curve": "exponential",
                    "retention_floor": 0.10,
                    "base_authority": 0.60,
                },
                "news_commentary_blog": {
                    "half_life_days": 90,
                    "decay_curve": "exponential",
                    "retention_floor": 0.02,
                    "base_authority": 0.35,
                },
            },
            "metabolism": {},
            "task_profiles": {
                "qa": {
                    "weights": {
                        "relevance": 0.48,
                        "novelty": 0.16,
                        "authority": 0.16,
                        "recency": 0.10,
                        "utility": 0.10,
                    },
                    "mmr_lambda": 0.80,
                    "token_length_exponent": 0.25,
                    "token_budget": 3500,
                    "allowed_tiers": ["hot", "warm_gist"],
                    "cold_fallback_threshold": 0.55,
                    "superseded_multiplier": 0.25,
                    "derivative_multiplier": 0.45,
                },
                "research_summary": {
                    "weights": {
                        "relevance": 0.30,
                        "novelty": 0.26,
                        "authority": 0.20,
                        "recency": 0.12,
                        "utility": 0.12,
                    },
                    "mmr_lambda": 0.55,
                    "token_length_exponent": 0.15,
                    "token_budget": 12000,
                    "allowed_tiers": ["hot", "warm_gist"],
                    "cold_fallback_threshold": 0.45,
                    "superseded_multiplier": 0.70,
                    "derivative_multiplier": 0.65,
                },
                "executive_briefing": {
                    "weights": {
                        "relevance": 0.28,
                        "novelty": 0.14,
                        "authority": 0.26,
                        "recency": 0.22,
                        "utility": 0.10,
                    },
                    "mmr_lambda": 0.65,
                    "token_length_exponent": 0.35,
                    "token_budget": 6000,
                    "allowed_tiers": ["warm_gist", "hot"],
                    "cold_fallback_threshold": 0.60,
                    "superseded_multiplier": 0.15,
                    "derivative_multiplier": 0.35,
                },
            },
        }
    )


def load_policy(path: str | Path) -> ValuePolicy:
    """Load and validate a ValuePolicy from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Policy file {path} must deserialize to a YAML mapping")
    return ValuePolicy.model_validate(raw)


def policy_to_yaml(policy: ValuePolicy) -> str:
    """Serialize a ValuePolicy deterministically to clean YAML."""
    data = policy.model_dump(mode="json")
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)


def save_policy(policy: ValuePolicy, path: str | Path) -> None:
    """Persist a validated ValuePolicy YAML file outside the Obsidian vault."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(policy_to_yaml(policy), encoding="utf-8")


def diff_policies(base: ValuePolicy, candidate: ValuePolicy) -> dict[str, Any]:
    """Compute a unified YAML diff and list of changed top-level/nested keys."""
    base_yaml = policy_to_yaml(base)
    cand_yaml = policy_to_yaml(candidate)
    unified = "".join(
        difflib.unified_diff(
            base_yaml.splitlines(keepends=True),
            cand_yaml.splitlines(keepends=True),
            fromfile="saved_policy.yaml",
            tofile="candidate_policy.yaml",
        )
    )
    changed_paths = _flatten_diff(base.model_dump(mode="json"), candidate.model_dump(mode="json"))
    return {
        "has_changes": bool(changed_paths),
        "changed_fields": changed_paths,
        "unified_diff": unified,
        "candidate_yaml": cand_yaml,
    }


def _flatten_diff(a: Any, b: Any, prefix: str = "") -> list[dict[str, Any]]:
    if type(a) is not type(b):
        return [{"path": prefix, "before": a, "after": b}]
    if isinstance(a, dict):
        out: list[dict[str, Any]] = []
        for k in sorted(set(a.keys()) | set(b.keys())):
            key_path = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                out.append({"path": key_path, "before": None, "after": b[k]})
            elif k not in b:
                out.append({"path": key_path, "before": a[k], "after": None})
            else:
                out.extend(_flatten_diff(a[k], b[k], key_path))
        return out
    if a != b:
        return [{"path": prefix, "before": a, "after": b}]
    return []
