"""Typed, strict schema for config/settings.yaml (merged with settings.local.yaml and any overrides).

Loading fails with a list of `path: problem` lines instead of starting with a setting that cannot work:
a quoted boolean such as ``"false"`` (which Python would treat as true), a misspelt key, an out-of-range limit, weights that
do not add up, thresholds in the wrong order, or a graph recursion budget too small for the configured depth.

The validated model is used only to *check* the data. `Cfg` keeps serving the plain merged dictionary, so every existing
``cfg.tot.beam_width`` access and every documented override keeps working unchanged.
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SECRET_PARTS = ("api_key", "apikey", "secret", "token", "password")


class _Strict(BaseModel):
    # strict: "false" is not a bool, "8000" is not an int, 3.0 is not an int; extra: a misspelt key is an error
    model_config = ConfigDict(extra="forbid", strict=True, populate_by_name=True)


class Retrieval(_Strict):
    embedder: str = Field(min_length=1)
    top_k: int = Field(ge=1, le=50)
    min_relevance: float = Field(ge=0, le=1)


class Tot(_Strict):
    branching_factor: int = Field(ge=1, le=10)
    beam_width: int = Field(ge=1, le=10)
    max_depth: int = Field(ge=1, le=10)
    prune_below: float = Field(ge=0, le=100)
    select_min: float = Field(ge=0, le=100)
    select_margin: float = Field(ge=0, le=100)
    tiebreak_evidence_delta: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _ordered(self):
        if self.prune_below > self.select_min:
            raise ValueError(f"prune_below ({self.prune_below}) must not exceed select_min ({self.select_min}): "
                             "no candidate could be both pruned and selected")
        return self


class ScoringWeights(_Strict):
    evidence: float = Field(ge=0, le=1)
    document: float = Field(ge=0, le=1)
    safety: float = Field(ge=0, le=1)
    usefulness: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _normalized(self):
        total = self.evidence + self.document + self.safety + self.usefulness
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"the four weights must add up to 1 (they add up to {total:g})")
        return self


class Approval(_Strict):
    payment_reminder_over_usd: float = Field(ge=0)
    calendar_changes: bool


class Safety(_Strict):
    safety_min: float = Field(ge=0, le=1)
    unsafe_below: float = Field(ge=0, le=1)
    approval: Approval

    @model_validator(mode="after")
    def _ordered(self):
        if self.unsafe_below > self.safety_min:
            raise ValueError(f"unsafe_below ({self.unsafe_below}) must not exceed safety_min ({self.safety_min})")
        return self


class Routing(_Strict):
    extraction_conf_min: float = Field(ge=0, le=1)
    classifier_margin_min: float = Field(ge=0, le=1)
    scam_signal_min: int = Field(ge=1, le=20)
    high_amount_usd: float = Field(ge=0)


class Server(_Strict):
    host: Union[str, list[str]] = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    public_url: str = ""
    api_key: str = ""
    allow_unauthenticated: bool = False
    ssl_certfile: str = ""
    ssl_keyfile: str = ""
    log_level: Literal["critical", "error", "warning", "info", "debug", "trace"] = "warning"

    @model_validator(mode="after")
    def _tls_pair(self):
        if bool(self.ssl_certfile) != bool(self.ssl_keyfile):
            raise ValueError("ssl_certfile and ssl_keyfile must be set together")
        return self


class React(_Strict):
    max_steps: int = Field(ge=0, le=20)


class ProviderBlock(_Strict):
    base_url: str = Field(min_length=1)
    api_key: str = ""
    models: dict[str, str] = Field(default_factory=dict)
    timeout_s: Optional[float] = Field(default=None, gt=0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    retries: int = Field(default=0, ge=0, le=10)
    backoff_s: float = Field(default=1.0, ge=0)
    send_temperature: bool = True
    schema_style: Literal["full", "simplified"] = Field(default="full", alias="schema")
    request_options: dict[str, Any] = Field(default_factory=dict)
    remote: Optional[bool] = None
    requires_key: Optional[bool] = None


class Role(_Strict):
    model: str = Field(min_length=1)
    temperature: float = Field(ge=0, le=2)
    temperature_l2: Optional[float] = Field(default=None, ge=0, le=2)


class LLM(_Strict):
    provider: str = Field(min_length=1)
    timeout_s: float = Field(gt=0)
    max_tokens: int = Field(ge=1)
    providers: Optional[dict[str, ProviderBlock]] = None
    supervisor: Role
    interpreter: Role
    critic: Role
    # the older flat layout (one server described directly under `llm`) is still accepted
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    models: Optional[dict[str, str]] = None


class Intake(_Strict):
    max_image_mb: float = Field(gt=0, le=200)
    min_image_bytes: int = Field(ge=0)
    min_confidence: float = Field(ge=0, le=1)
    allow_text_fixtures: bool


class Session(_Strict):
    summarize_after_turns: int = Field(ge=1)


class Actions(_Strict):
    retries: int = Field(ge=0, le=10)
    backoff_s: float = Field(ge=0)


class Limits(_Strict):
    recursion_limit: int = Field(ge=1)
    voice_latency_budget_s: float = Field(gt=0)


class Delivery(_Strict):
    max_attempts: int = Field(default=6, ge=1, le=50)
    backoff_s: float = Field(default=60, ge=0)
    max_backoff_s: float = Field(default=3600, ge=0)
    lease_s: float = Field(default=120, gt=0)
    worker_interval_s: float = Field(default=30, ge=0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.max_backoff_s < self.backoff_s:
            raise ValueError(f"max_backoff_s ({self.max_backoff_s}) must not be smaller than backoff_s ({self.backoff_s})")
        return self


class Ablation(_Strict):
    tot_enabled: bool
    critic_enabled: bool


class Ops(_Strict):
    capture_payloads: bool
    retention_days: float = Field(gt=0)
    slow_call_s: float = Field(gt=0)
    allow_reset: bool = True


# LangGraph supersteps in the longest letter run, measured on the real graph (tests/unit/test_settings_validation.py checks
# it): 5 fixed (intake, retrieval, action, respond and the closing step) plus 2 per interpreter/critic round. One step of
# headroom is kept so a small change to the graph does not turn a valid setting into a runtime error.
GRAPH_FIXED_STEPS, GRAPH_STEPS_PER_ROUND, RECURSION_MARGIN = 5, 2, 1


def min_recursion_limit(max_depth: int) -> int:
    return GRAPH_FIXED_STEPS + GRAPH_STEPS_PER_ROUND * max_depth + RECURSION_MARGIN


class Settings(_Strict):
    retrieval: Retrieval
    tot: Tot
    scoring_weights: ScoringWeights
    safety: Safety
    routing: Routing
    server: Server = Field(default_factory=Server)
    react: React
    llm: LLM
    intake: Intake
    session: Session
    actions: Actions
    limits: Limits
    delivery: Delivery = Field(default_factory=Delivery)
    ablation: Ablation
    ops: Ops

    @model_validator(mode="after")
    def _across_sections(self):
        need = min_recursion_limit(self.tot.max_depth)
        if self.limits.recursion_limit < need:
            raise ValueError(f"limits.recursion_limit ({self.limits.recursion_limit}) is too small for tot.max_depth "
                             f"({self.tot.max_depth}): a full run needs at least {need}")
        return self


def _path(loc: tuple) -> str:
    return ".".join(str(p) for p in loc if p != "__root__") or "(settings)"


def check(data: dict) -> list[str]:
    """Every problem in `data` as `path: message` lines (empty when the settings are valid)."""
    try:
        Settings.model_validate(data)
    except ValidationError as exc:
        lines = []
        for err in exc.errors():
            where, msg = _path(err["loc"]), err["msg"].removeprefix("Value error, ")
            if err["type"] == "extra_forbidden":
                msg = "unknown setting (check the spelling)"
            shown = err.get("input")
            if (err["type"] not in ("extra_forbidden", "missing") and not isinstance(shown, (dict, list))
                    and not any(p in where.lower() for p in SECRET_PARTS)):
                msg += f" (got {shown!r})"
            lines.append(f"{where}: {msg}")
        return sorted(set(lines))
    return []
