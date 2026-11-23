"""System-engineer API: per-agent / per-model performance, token usage, errors, run traces and health."""
from __future__ import annotations

import collections
import hashlib
import statistics
import time
from datetime import datetime, timezone
from typing import Callable, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from ..config import CONFIG_DIR
from .. import reset as data_reset
from ..explain import explain_run
from ..llm import ConfigError, OpenAICompatLLM, backend_name, resolve_provider
from ..service import MailService

STARTED = time.time()


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def pct(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


def dist(values: list[float]) -> dict:
    return {"n": len(values), "p50": pct(values, 0.5), "p95": pct(values, 0.95), "max": round(max(values), 1) if values else None,
            "mean": round(statistics.fmean(values), 1) if values else None}


def error_class(call: dict) -> Optional[str]:
    err = call.get("error") or ""
    if err.startswith("unavailable"):
        return "unavailable"
    if err.startswith("validation"):
        return "validation"
    if err.startswith("HTTP") or "HTTP " in err[:12]:
        return "http"
    if "unparseable" in err:
        return "unparseable"
    return "other" if err else None


class CaptureIn(BaseModel):
    enabled: bool


class PingIn(BaseModel):
    aliases: list[str] = []


class ResetIn(BaseModel):
    confirm: str = ""                   # must be "RESET" for anything but a dry run
    groups: list[str] = ["all"]         # "all", or any of: letters, memory, calendar, emails, questions, telemetry, profiles
    dry_run: bool = False               # only report what would be removed
    force: bool = False                 # wait for running work to finish (new requests are refused meanwhile), then reset


def build_ops_router(service: MailService, check_key: Callable) -> APIRouter:
    router = APIRouter(prefix="/api/ops", dependencies=[Depends(check_key)])
    deps = service.deps

    def since(hours: float) -> float:
        return 0.0 if hours <= 0 else time.time() - hours * 3600

    @router.get("/summary")
    def summary(hours: float = 24) -> dict:
        t0 = since(hours)
        runs = deps.db.telemetry_rows("runs", t0)
        calls = deps.db.telemetry_rows("llm_calls", t0)
        nodes = deps.db.telemetry_rows("node_timings", t0)
        slow_s = deps.cfg.ops.slow_call_s

        outcomes = collections.Counter((r["kind"], r["outcome"] or "unknown") for r in runs)
        durations = {k: [r["duration_s"] for r in runs if r["kind"] == k and r["duration_s"] is not None] for k in ("letter", "question")}
        ok_calls = [c for c in calls if c["ok"]]
        tps = [c["completion_tokens"] / (c["duration_ms"] / 1000) for c in ok_calls if c["completion_tokens"] and c["duration_ms"] > 200]
        call_stats = {
            "total": len(calls), "failed": sum(1 for c in calls if not c["ok"]),
            "retries": sum(1 for c in calls if c["attempt"] > 1),
            "validation_failures": sum(1 for c in calls if error_class(c) == "validation"),
            "unavailable": sum(1 for c in calls if error_class(c) == "unavailable"),
            "truncated": sum(1 for c in calls if c["finish_reason"] == "length"),
            "slow": sum(1 for c in calls if c["duration_ms"] / 1000 > slow_s),
            "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls), "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
            "reasoning_tokens": sum(c["reasoning_tokens"] or 0 for c in calls),
            "latency_ms": dist([c["duration_ms"] for c in calls]), "tokens_per_second_p50": pct(tps, 0.5),
        }

        by_node = []
        for name in sorted({n["node"] for n in nodes}):
            ns = [n for n in nodes if n["node"] == name]
            by_node.append({
                "node": name, "runs": len(ns), "failed": sum(1 for n in ns if not n["ok"]),
                "latency_ms": dist([n["duration_ms"] for n in ns]),
                "llm_calls": sum(n["llm_calls"] for n in ns),
                "prompt_tokens_avg": round(statistics.fmean(n["prompt_tokens"] for n in ns)),
                "completion_tokens_avg": round(statistics.fmean(n["completion_tokens"] for n in ns)),
                "llm_share": None})
        groups: dict = collections.defaultdict(list)
        for c in calls:
            groups[(c["model"], c["role"])].append(c)
        by_model = []
        for (model, role), cs in sorted(groups.items(), key=lambda kv: -sum(c["duration_ms"] for c in kv[1])):
            good = [c for c in cs if c["ok"]]
            by_model.append({
                "model": model, "role": role, "calls": len(cs), "failed": len(cs) - len(good),
                "retries": sum(1 for c in cs if c["attempt"] > 1), "latency_ms": dist([c["duration_ms"] for c in cs]),
                "prompt_tokens_avg": round(statistics.fmean(c["prompt_tokens"] or 0 for c in cs)),
                "completion_tokens_avg": round(statistics.fmean(c["completion_tokens"] or 0 for c in cs)),
                "tokens_per_second": pct([c["completion_tokens"] / (c["duration_ms"] / 1000) for c in good
                                          if c["completion_tokens"] and c["duration_ms"] > 200], 0.5),
                "truncated": sum(1 for c in cs if c["finish_reason"] == "length"),
                "total_s": round(sum(c["duration_ms"] for c in cs) / 1000, 1)})

        decisions = deps.db.decisions_since(t0, 1000)
        verdicts, modes, rejects, escalations = (collections.Counter() for _ in range(4))
        for d in decisions:
            rec = d["record"]
            verdicts[rec.get("verdict") or "none"] += 1
            modes[rec.get("mode") or "none"] += 1
            for c in rec.get("candidates") or []:
                if c.get("hard_reject"):
                    rejects[c.get("reject_reason") or "unknown"] += 1
            if rec.get("verdict") != "verified" and rec.get("reasons"):
                escalations[str(rec["reasons"][-1])[:90]] += 1
        slowest = sorted(calls, key=lambda c: -c["duration_ms"])[:10]
        return {
            "window_hours": hours, "now": iso(time.time()),
            "runs": {"total": len(runs), "failed": sum(1 for r in runs if not r["ok"]),
                     "outcomes": [{"kind": k, "outcome": o, "n": n} for (k, o), n in sorted(outcomes.items())],
                     "letter_s": dist(durations["letter"]), "question_s": dist(durations["question"])},
            "calls": call_stats, "by_node": by_node, "by_model": by_model,
            "quality": {"verdicts": dict(verdicts), "modes": dict(modes), "hard_rejects": dict(rejects),
                        "escalation_reasons": escalations.most_common(8)},
            "slowest": [{**{k: c[k] for k in ("id", "role", "node", "model", "attempt", "ok", "run_id")},
                         "ts": iso(c["ts"]), "duration_s": round(c["duration_ms"] / 1000, 1),
                         "completion_tokens": c["completion_tokens"]} for c in slowest],
        }

    @router.get("/runs")
    def runs(hours: float = 24, kind: str = "", outcome: str = "", limit: int = 100) -> dict:
        t0 = since(hours)
        rows = deps.db.telemetry_rows("runs", t0, limit=2000)
        per_run: dict = collections.defaultdict(lambda: {"calls": 0, "prompt": 0, "completion": 0, "llm_ms": 0.0, "failed": 0})
        for c in deps.db.telemetry_rows("llm_calls", t0):
            a = per_run[c["run_id"]]
            a["calls"] += 1
            a["prompt"] += c["prompt_tokens"] or 0
            a["completion"] += c["completion_tokens"] or 0
            a["llm_ms"] += c["duration_ms"]
            a["failed"] += 0 if c["ok"] else 1
        out = []
        for r in rows:
            if (kind and r["kind"] != kind) or (outcome and (r["outcome"] or "") != outcome):
                continue
            a = per_run.get(r["run_id"], {})
            out.append({**r, "ts": iso(r["ts"]), "calls": a.get("calls", 0), "prompt_tokens": a.get("prompt", 0),
                        "completion_tokens": a.get("completion", 0), "llm_s": round(a.get("llm_ms", 0) / 1000, 1),
                        "failed_calls": a.get("failed", 0)})
        return {"runs": out[:limit]}

    @router.get("/runs/{run_id:path}")
    def run_detail(run_id: str) -> dict:
        run = deps.db.get_run(run_id)
        if run is None:
            raise HTTPException(404, "unknown run")
        calls = sorted(deps.db.telemetry_rows("llm_calls", run_id=run_id), key=lambda c: c["id"])
        nodes = sorted(deps.db.telemetry_rows("node_timings", run_id=run_id), key=lambda n: n["id"])
        trace, verdict = [], None
        if run["kind"] == "letter":
            try:
                values = service.graph.get_state(service._config(run_id)).values
                trace = values.get("message_log", [])
                verdict = explain_run(values, deps.cfg)
            except Exception as exc:
                verdict = {"available": False, "reason": f"Could not rebuild the explanation: {type(exc).__name__}"}
        t_first = min([c["ts"] - c["duration_ms"] / 1000 for c in calls] + [n["ts"] - n["duration_ms"] / 1000 for n in nodes] + [run["ts"]])
        for c in calls:
            c["error_class"] = error_class(c)
            c["offset_ms"] = round((c["ts"] - c["duration_ms"] / 1000 - t_first) * 1000)
            c["ts"] = iso(c["ts"])
        for n in nodes:
            n["offset_ms"] = round((n["ts"] - n["duration_ms"] / 1000 - t_first) * 1000)
            n["ts"] = iso(n["ts"])
        return {"run": {**run, "ts": iso(run["ts"])}, "calls": calls, "nodes": nodes, "trace": trace, "verdict": verdict,
                "capture_payloads": deps.telemetry.capture}

    @router.get("/errors")
    def errors(hours: float = 24, limit: int = 100) -> dict:
        calls = deps.db.telemetry_rows("llm_calls", since(hours))
        bad = [c for c in calls if not c["ok"] or c["attempt"] > 1 or c["finish_reason"] == "length"]
        groups = collections.Counter()
        for c in bad:
            groups[(c["role"], c["model"], error_class(c) or ("truncated" if c["finish_reason"] == "length" else "retried"))] += 1
        failed_nodes = [n for n in deps.db.telemetry_rows("node_timings", since(hours)) if not n["ok"]]
        failed_runs = [r for r in deps.db.telemetry_rows("runs", since(hours)) if not r["ok"]]
        return {
            "groups": [{"role": r, "model": m, "class": cl, "n": n} for (r, m, cl), n in groups.most_common()],
            "calls": [{**c, "ts": iso(c["ts"]), "error_class": error_class(c)} for c in bad[:limit]],
            "failed_nodes": [{**n, "ts": iso(n["ts"])} for n in failed_nodes[:50]],
            "failed_runs": [{**r, "ts": iso(r["ts"])} for r in failed_runs[:50]],
            "capture_payloads": deps.telemetry.capture,
        }

    def active_models() -> dict:
        """alias -> model id for the provider in use (empty for the offline test double)."""
        models = getattr(deps.llm, "models", None)
        if models:
            return dict(models)
        try:  # the offline double has no model map: show what the settings would use
            return dict(resolve_provider(deps.cfg).models)
        except ConfigError:
            return {}

    def served_models() -> dict:
        llm = deps.llm
        desc = llm.describe()
        info = {"backend": backend_name(), "provider": desc["provider"], "remote": desc["remote"], "base_url": desc["base_url"],
                "api_key_set": desc["api_key_set"], "reachable": None, "latency_ms": None, "served": [], "loaded": None, "error": None}
        if not isinstance(llm, OpenAICompatLLM):
            return info
        t = time.perf_counter()
        try:
            info["served"] = llm.check([llm.resolve_model(a) for a in active_models()])
            info["reachable"], info["latency_ms"] = True, round((time.perf_counter() - t) * 1000)
        except Exception as exc:
            info.update(reachable=False, error=str(exc)[:200])
            return info
        if llm.remote:  # load state is an LM Studio feature; never probe a remote host for it
            return info
        try:  # LM Studio exposes load state; other servers do not
            root = llm.base_url.rsplit("/v1", 1)[0]
            data = httpx.get(root + "/api/v0/models", timeout=5).json()["data"]
            info["loaded"] = [{"id": m["id"], "state": m.get("state"), "type": m.get("type"),
                               "context": m.get("loaded_context_length")} for m in data]
        except Exception:
            info["loaded"] = None
        return info

    @router.get("/health")
    def health() -> dict:
        llm_info = served_models()
        aliases = active_models()
        resolve = getattr(deps.llm, "resolve_model", lambda a: aliases.get(a, a))
        configured = [{"alias": a, "model": resolve(a), "served": (resolve(a) in llm_info["served"]) if llm_info["reachable"] else None,
                       "loaded": next((m["state"] == "loaded" for m in (llm_info["loaded"] or []) if m["id"] == resolve(a)), None)
                       if llm_info["loaded"] is not None else None} for a in aliases]
        return {
            "uptime_s": round(time.time() - STARTED), "llm": llm_info, "models": configured,
            "embedder": deps.chroma.embedder.name, "chroma_available": deps.chroma.available,
            "db": deps.db.table_counts(), "pending_retries": len(deps.db.pending_retries()),
            "deliveries": {"waiting": len(deps.db.pending_retries()),
                           "failed": [{"id": r["id"], "document_id": (r["document_id"] or "")[:8], "subject": r["payload"].get("subject", ""),
                                       "attempts": r["attempts"], "last_error": r["last_error"]} for r in deps.db.failed_deliveries()],
                           "next_attempt_at": min((r["next_attempt_at"] for r in deps.db.deliveries(states=("pending",))), default=None)},
            "unfinished_cleanups": [{"document_id": op["document_id"][:8], "kind": op["kind"], "pending": [k for k, v in op["steps"].items() if v != "done"],
                                     "attempts": op["attempts"], "last_error": op["last_error"]} for op in deps.db.pending_ops()],
            "ops": {"capture_payloads": deps.telemetry.capture, "retention_days": deps.cfg.ops.retention_days,
                    "slow_call_s": deps.cfg.ops.slow_call_s},
            "limits": {"llm_timeout_s": deps.llm.describe().get("timeout_s", deps.cfg.llm.timeout_s),
                       "max_tokens": deps.llm.describe().get("max_tokens", deps.cfg.llm.max_tokens),
                       "recursion_limit": deps.cfg.limits.recursion_limit},
        }

    @router.post("/ping")
    async def ping(body: PingIn) -> dict:
        """Time a tiny request to each configured model: exposes model reload/swap cost and server health."""
        return await run_in_threadpool(_ping, body.aliases)

    def _ping(aliases: list[str]) -> dict:
        llm = deps.llm
        if not isinstance(llm, OpenAICompatLLM):
            return {"results": [], "note": "offline backend: nothing to ping"}
        wanted = aliases or list(active_models())
        out, seen = [], set()
        for alias in wanted:
            model = llm.resolve_model(alias)
            if model in seen:
                continue
            seen.add(model)
            t = time.perf_counter()
            try:
                data = llm.ping(alias)
                out.append({"alias": alias, "model": model, "ok": True, "seconds": round(time.perf_counter() - t, 2),
                            "tokens": (data.get("usage") or {}).get("completion_tokens")})
            except Exception as exc:
                out.append({"alias": alias, "model": model, "ok": False, "seconds": round(time.perf_counter() - t, 2),
                            "error": str(exc)[:200]})
        note = ("Each model is a hosted service call; a slow result is network latency or provider load, and 429 means a rate limit."
                if llm.remote else "A slow first result usually means the model was (re)loaded by the server.")
        return {"results": out, "note": note}

    @router.get("/config")
    def config() -> dict:
        prompts = {}
        for f in sorted((CONFIG_DIR / "prompts").glob("*.md")):
            text = f.read_text()
            prompts[f.name] = {"sha": hashlib.sha1(text.encode()).hexdigest()[:8], "chars": len(text)}
        return {"settings": deps.cfg.redacted(), "llm_active": deps.llm.describe(), "prompts": prompts, "config_dir": str(CONFIG_DIR)}

    @router.get("/data")
    def data() -> dict:
        """What is stored, per group, and whether a reset is currently possible. Changes nothing."""
        return {"groups": data_reset.preview(service), "confirm_word": data_reset.CONFIRM_WORD,
                "allow_reset": data_reset.allowed(deps.cfg), "active_runs": deps.coordinator.active, "maintenance": deps.coordinator.closed}

    @router.post("/reset")
    async def reset(body: ResetIn) -> dict:
        """Delete stored data and start again from zero. Irreversible.

        `{"confirm": "RESET"}` removes everything; `groups` limits it; `dry_run` only reports. Refuses with 409 while
        a letter or question is being processed (unless `force`, which waits for it to finish) and with 403 when switched off in
        the settings. While it runs the system refuses new work with 503 and Retry-After, so nothing can write during the clear."""
        try:
            chosen = data_reset.resolve_groups(body.groups)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        if not body.dry_run and body.confirm != data_reset.CONFIRM_WORD:
            raise HTTPException(422, f'to delete data send "confirm": "{data_reset.CONFIRM_WORD}" (or "dry_run": true to preview)')
        try:
            return await run_in_threadpool(lambda: data_reset.reset(service, chosen, dry_run=body.dry_run, force=body.force))
        except data_reset.ResetRefused as exc:
            raise HTTPException(exc.status, str(exc))

    @router.post("/delivery/retry")
    async def retry_deliveries() -> dict:
        """Send queued care-team emails now, and give failed ones a fresh set of attempts. Safe to repeat: a message
        that was already accepted by the mail system is never sent twice."""
        return await run_in_threadpool(lambda: service.deliver_pending(force=True))

    @router.post("/lifecycle/retry")
    async def retry_cleanups() -> dict:
        """Retry every delete or scam retraction that has not been fully confirmed. Safe to repeat."""
        results = await run_in_threadpool(service.resume_pending_ops)
        return {"retried": len(results), "results": results, "unfinished": len(deps.db.pending_ops())}

    @router.post("/capture")
    def capture(body: CaptureIn) -> dict:
        """Turn prompt/reply preview capture on or off at runtime (it stores redacted letter text; off by default)."""
        deps.telemetry.capture = body.enabled
        return {"capture_payloads": deps.telemetry.capture}

    return router
