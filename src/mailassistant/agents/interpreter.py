"""Document Interpretation agent: ReAct for routine mail, Tree-of-Thought for ambiguous / high-stakes mail."""
from __future__ import annotations

import difflib
import re
from typing import Optional

from ..deps import Deps
from ..llm import LLMError, LLMUnavailable, ask
from ..mcp.client import MCPError, ToolNotAllowed
from ..observability import traced
from ..safety.scam_signals import asks_for_payment_or_personal_info, classify, parse_amount, scam_signals
from ..schemas import ReactStep
from ..state import MailState
from ..tot.beam import BeamSearch, branch_prefix, to_candidate

REACT_TOOLS = ["search_history", "get_profile", "calendar.list_events"]
SENSITIVE_CATEGORIES = {"government_notice", "bank_statement"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def sender_check(state: MailState) -> tuple[bool, str]:
    """(suspicious, why): whether the sender is unknown or a look-alike, with a plain-language reason."""
    sender = (state.get("doc_meta") or {}).get("sender")
    if not sender:
        return True, "no sender could be read from the letter"
    profile = state.get("user_profile") or {}
    known = {_norm(s) for s in profile.get("known_senders", [])}
    known |= {_norm(c["metadata"].get("sender", "")) for c in state.get("retrieved_chunks", [])
              if c["metadata"].get("verified")}
    s = _norm(sender)
    if s in {_norm(b) for b in profile.get("blocklist", [])}:
        return True, f"“{sender}” is on the blocklist (a caregiver marked it as a scam)"
    if s in known:
        return False, f"“{sender}” is a known sender"
    for k in sorted(known):
        if difflib.SequenceMatcher(None, s, k).ratio() >= 0.8:
            return True, f"“{sender}” looks almost like the known sender “{k}” but is not the same"
    guess = (state.get("doc_meta") or {}).get("category")
    top = classify(state.get("extracted_text", ""), profile, sender)[0][0]
    if guess in SENSITIVE_CATEGORIES or top in SENSITIVE_CATEGORIES:
        return True, f"“{sender}” is not a known sender and the letter looks like a {(guess if guess in SENSITIVE_CATEGORIES else top).replace('_', ' ')}"
    return False, f"“{sender}” is a first-time sender of an ordinary kind of mail"


def sender_unknown_or_mismatch(state: MailState) -> bool:
    return sender_check(state)[0]


def routing_signals(state: MailState, cfg) -> dict:
    """Every signal the quick/deep decision looks at, with its value and threshold (recorded so the run can be explained)."""
    text, ex = state.get("extracted_text", ""), state.get("extraction") or {}
    profile, sender = state.get("user_profile") or {}, (state.get("doc_meta") or {}).get("sender")
    r = cfg.routing
    conf = state.get("extraction_confidence", 1.0)
    odd_sender, sender_why = sender_check(state)
    scams = scam_signals(text, profile, sender)
    ranked = classify(text, profile, sender)
    margin = ranked[0][1] - ranked[1][1]
    guess = (state.get("doc_meta") or {}).get("category")
    top = ranked[0][0]
    amounts = [a for a in (parse_amount(x) for x in ex.get("amounts", [])) if a is not None]
    biggest = max(amounts) if amounts else None
    signals = [
        {"id": "extraction_confidence", "group": "ambiguous", "fired": conf < r.extraction_conf_min, "value": round(conf, 2), "threshold": r.extraction_conf_min,
         "setting": "routing.extraction_conf_min", "detail": f"the vision model was {conf:.0%} sure it read the letter correctly"},
        {"id": "sender", "group": "ambiguous", "fired": odd_sender, "value": None, "threshold": None, "setting": None, "detail": sender_why},
        {"id": "scam_signals", "group": "ambiguous", "fired": scams.count >= r.scam_signal_min, "value": scams.count, "threshold": r.scam_signal_min,
         "setting": "routing.scam_signal_min", "detail": ("found: " + ", ".join(scams.hits)) if scams.hits else "no scam wording found"},
        {"id": "classifier_margin", "group": "ambiguous", "fired": margin < r.classifier_margin_min, "value": round(margin, 2), "threshold": r.classifier_margin_min,
         "setting": "routing.classifier_margin_min",
         "detail": f"keyword scorer ranks “{ranked[0][0].replace('_', ' ')}” first and “{ranked[1][0].replace('_', ' ')}” second"},
        {"id": "amount", "group": "high_stakes", "fired": biggest is not None and biggest > r.high_amount_usd, "value": biggest, "threshold": r.high_amount_usd,
         "setting": "routing.high_amount_usd", "detail": f"largest amount in the letter is ${biggest:,.2f}" if biggest is not None else "no amount in the letter"},
        {"id": "government", "group": "high_stakes", "fired": "government_notice" in (guess, top), "value": None, "threshold": None, "setting": None,
         "detail": f"the reading model guessed “{(guess or 'unknown').replace('_', ' ')}” and the keyword scorer says “{top.replace('_', ' ')}”"},
        {"id": "payment_ask", "group": "high_stakes", "fired": asks_for_payment_or_personal_info(text), "value": None, "threshold": None, "setting": None,
         "detail": "the letter asks for gift cards, a wire/crypto payment, or personal details" if asks_for_payment_or_personal_info(text) else "no request for payment methods or personal details"},
        {"id": "memory", "group": "high_stakes", "fired": bool(state.get("chroma_unavailable")), "value": None, "threshold": None, "setting": None,
         "detail": "earlier letters could not be searched, so there is less to cross-check against" if state.get("chroma_unavailable") else "earlier letters were searched normally"},
    ]
    ambiguous = any(x["fired"] for x in signals if x["group"] == "ambiguous")
    high = any(x["fired"] for x in signals if x["group"] == "high_stakes")
    tot_on = bool(cfg.ablation.tot_enabled)
    mode = "tot" if (tot_on and (ambiguous or high)) else "react"
    return {"mode": mode, "ambiguous": ambiguous, "high_stakes": high, "tot_enabled": tot_on, "signals": signals}


def choose_mode(state: MailState, cfg) -> tuple[str, bool, bool]:
    """Deterministic first pass (the model may only add caution): returns (mode, ambiguous, high_stakes)."""
    r = routing_signals(state, cfg)
    return r["mode"], r["ambiguous"], r["high_stakes"]


class InterpreterAgent:
    def __init__(self, deps: Deps):
        self.deps = deps
        self.beam = BeamSearch(deps)

    def _context(self, state: MailState) -> dict:
        meta, profile = state.get("doc_meta") or {}, state.get("user_profile") or {}
        ctx = {
            "extracted_text": state.get("extracted_text", ""),
            "doc_meta": {"sender": meta.get("sender"), "category_guess": meta.get("category"),
                         "date_received": meta.get("date_received")},
            "extraction": state.get("extraction") or {},
            "retrieved_chunks": [{"chunk_id": c["chunk_id"], "text": c["text"], "score": c["score"],
                                 "sender": c["metadata"].get("sender"), "date": c["metadata"].get("date_received")}
                                for c in state.get("retrieved_chunks", [])],
            "profile": {k: profile.get(k, []) for k in ("known_senders", "banks", "providers", "blocklist")},
            "session_summary": state.get("session_summary", ""),
            "corrections": state.get("corrections") or {},
            "today": self.deps.today().isoformat(),
        }
        if state.get("verdict") == "revise":
            ctx["critic_feedback"] = state.get("verdict_reasons", [])
        return ctx

    # ---- ReAct ----------------------------------------------------------------------------------------
    def _tool(self, state: MailState, action) -> dict:
        tool, args = action.tool, action.args
        if tool == "get_profile":
            p = state.get("user_profile") or {}
            return {k: p.get(k, []) for k in ("known_senders", "banks", "providers")}
        if tool == "search_history":
            q = set(re.findall(r"\w+", str(args.get("query", "")).lower()))
            hits = sorted(state.get("retrieved_chunks", []),
                          key=lambda c: -len(q & set(re.findall(r"\w+", c["text"].lower()))))
            return {"results": [{"chunk_id": c["chunk_id"], "text": c["text"]} for c in hits[:3]]}
        try:  # read-only MCP tools only; the allow-list rejects writes
            return self.deps.mcp.call("interpreter", tool, args)
        except (ToolNotAllowed, MCPError) as exc:
            return {"error": str(exc)}

    def _react(self, state: MailState, level: int, generation: int):
        d, cfg = self.deps, self.deps.cfg
        ctx = self._context(state)
        observations: list[dict] = []
        final = None
        for step in range(cfg.react.max_steps + 1):
            payload = {**ctx, "step": step, "observations": observations, "tools": REACT_TOOLS,
                       "must_finish": step >= cfg.react.max_steps}
            out = ask(d.llm, "interpret_react", d.prompts("interpreter_react"), payload, ReactStep,
                      temperature=cfg.llm.interpreter.temperature_l2, model=cfg.llm.interpreter.model)
            if out.final:
                final = out.final
                break
            observations.append({"action": out.action.model_dump(), "observation": self._tool(state, out.action)})
        if final is None:
            raise LLMError("ReAct loop ended without a final answer")
        return to_candidate(final, f"{branch_prefix(generation)}L{level}-B1", None, level, generation)

    # ---- node -----------------------------------------------------------------------------------------
    @traced("interpreter")
    def run(self, state: MailState) -> dict:
        cfg = self.deps.cfg
        rc, gen = state.get("revision_count", 0), state.get("run_generation", 0)
        update: dict = {"revision_count": rc + 1, "active_beam": [], "verdict": None, "selected": None, "provider_failure": None}
        if rc == 0:
            routing = routing_signals(state, cfg)
            mode = routing["mode"]
            update.update(mode=mode, ambiguity_detected=routing["ambiguous"], high_stakes=routing["high_stakes"], routing=routing)
        else:
            mode = state.get("mode", "react")
        try:
            if mode == "react":
                update["candidates"] = [self._react(state, rc + 1, gen)]
            elif rc == 0:
                update["candidates"] = self.beam.level1(self._context(state), gen)
            else:
                by_id = {c["branch_id"]: c for c in state.get("candidates", [])}
                parents = [by_id[b] for b in state.get("active_beam", []) if b in by_id]
                update["candidates"] = self.beam.level2(self._context(state), parents, gen, rc + 1)
        except LLMError as exc:
            role = "interpret_react" if mode == "react" else f"interpret_tot_l{1 if rc == 0 else 2}"
            update["candidates"] = []  # the Critic escalates, and says why, when there is nothing to judge
            update["provider_failure"] = {"role": role, "kind": "unavailable" if isinstance(exc, LLMUnavailable) else "invalid_output",
                                          "detail": str(exc)[:200]}
            update["verdict_reasons"] = [f"interpreter_failed: {exc}"]
        return update
