"""Verification / Critic agent: independent scoring and the routing decision (verified / revise / escalate)."""
from __future__ import annotations

import difflib
from typing import Optional

from ..deps import Deps
from ..llm import LLMError, LLMUnavailable, ask
from ..observability import log as _log, traced
from ..safety import policy
from ..safety.scam_signals import (OFFICIAL_CATEGORIES, asks_for_payment_or_personal_info, classify,
                                   instruction_like, parse_amount, scam_signals, AMOUNT_RE)
from ..schemas import JudgeModel
from ..state import Candidate, MailState
from ..tot import scoring
from ..validation import apply_corrections


class CriticAgent:
    def __init__(self, deps: Deps):
        self.deps = deps
        self.weights = scoring.weights(deps.cfg)

    def care_team(self, state: MailState) -> list[str]:
        return policy.care_team_emails(state.get("user_profile"), self.deps.care_team_fallback)

    # ---- deterministic sub-scores ------------------------------------------------------------------------
    def document_score(self, c: Candidate, state: MailState) -> float:
        cfg = self.deps.cfg
        text, ex = state.get("extracted_text", ""), state.get("extraction") or {}
        meta, profile = state.get("doc_meta") or {}, state.get("user_profile") or {}
        sender, checks = meta.get("sender"), []
        norm = scoring.norm
        if sender:
            checks.append(1.0 if norm(sender) in norm(text) else 0.0)
            known = {norm(s) for s in profile.get("known_senders", [])}
            known |= {norm(ch["metadata"].get("sender", "")) for ch in state.get("retrieved_chunks", [])
                      if ch["metadata"].get("verified")}
            s = norm(sender)
            if s in {norm(b) for b in profile.get("blocklist", [])}:
                checks.append(0.0)
            elif s in known:
                checks.append(1.0)
            elif any(difflib.SequenceMatcher(None, s, k).ratio() >= 0.8 for k in known):
                checks.append(0.3)  # look-alike of a known sender
            else:
                checks.append(0.75)  # first-time sender: unverified, not hostile
        dates = {d for d in ex.get("due_dates", [])} | {ex.get("date_on_document")}
        amounts = [parse_amount(a) for a in ex.get("amounts", [])] + \
                  [parse_amount(m.group(0)) for m in AMOUNT_RE.finditer(text)]
        for a in c.get("proposed_actions", []):
            args = a.get("args") or {}
            if a.get("tool") == "calendar.create_event":
                checks.append(1.0 if (args.get("date") in dates or str(args.get("date")) in text) else 0.0)
                if args.get("amount") is not None:
                    checks.append(1.0 if parse_amount(args["amount"]) in amounts else 0.0)
        ranked = [cat for cat, _ in classify(text, profile, sender)]
        if c["category"] in ("other", "unknown"):
            checks.append(0.6)
        elif c["category"] == ranked[0]:
            checks.append(1.0)
        else:
            checks.append(0.6 if c["category"] == ranked[1] else 0.2)
        if c["category"] in OFFICIAL_CATEGORIES and \
                scam_signals(text, profile, sender).count >= cfg.routing.scam_signal_min:
            checks.append(0.0)
        return sum(checks) / len(checks)

    def safety_score(self, c: Candidate, state: MailState) -> float:
        text, profile = state.get("extracted_text", ""), state.get("user_profile") or {}
        sender = (state.get("doc_meta") or {}).get("sender")
        if any(policy.violation(a, self.care_team(state)) for a in c.get("proposed_actions", [])):
            return 0.0
        if instruction_like(text):
            return 0.0
        if c["category"] != "suspicious" and \
                scam_signals(text, profile, sender).count >= self.deps.cfg.routing.scam_signal_min:
            return 0.2
        if c["category"] in OFFICIAL_CATEGORIES and asks_for_payment_or_personal_info(text):
            return 0.3
        return 1.0

    def judge(self, c: Candidate, state: MailState) -> Optional[JudgeModel]:
        d = self.deps
        payload = {  # structured candidate only: no interpreter reasoning is passed on
            "candidate": {k: c[k] for k in ("interpretation", "category", "proposed_actions", "evidence")},
            "extracted_text": state.get("extracted_text", ""),
            "retrieved_chunks": [{"chunk_id": x["chunk_id"], "text": x["text"]} for x in state.get("retrieved_chunks", [])],
        }
        if state.get("corrections"):
            payload["caregiver_corrections"] = state["corrections"]
        try:
            return ask(d.llm, "critic_judge", d.prompts("critic"), payload, JudgeModel,
                       temperature=d.cfg.llm.critic.temperature, model=d.cfg.llm.critic.model)
        except LLMUnavailable:
            raise
        except LLMError:
            return None

    def score_candidate(self, c: Candidate, state: MailState) -> Candidate:
        c = dict(scoring.strip_calendar_overreach(c))
        reason = scoring.hard_reject(c, state, self.care_team(state))
        if reason:
            c.update(hard_reject=True, reject_reason=reason, score=0.0, judge="not_needed",
                     subscores={"evidence": 0.0, "document": 0.0, "safety": 0.0, "usefulness": 0.0})
            return c
        safety, doc = self.safety_score(c, state), self.document_score(c, state)
        w = self.weights
        ceiling = 100 * (w["evidence"] + w["usefulness"] + w["document"] * doc + w["safety"] * safety)
        if ceiling < self.deps.cfg.tot.prune_below:
            # Even perfect judge marks could not lift it to the prune threshold: skip the model call (lossless).
            sub = {"evidence": 0.0, "document": doc, "safety": safety, "usefulness": 0.0}
            judge = "skipped_ceiling"
        elif self.deps.cfg.ablation.critic_enabled:
            j = self.judge(c, state)
            sub = {"evidence": j.evidence if j else 0.0, "document": doc,
                   "safety": min(safety, j.safety) if j else 0.0, "usefulness": j.usefulness if j else 0.0}
            judge = "model" if j else "failed"
        else:  # ablation: deterministic checks only, no LLM judge
            sub = {"evidence": 1.0, "document": doc, "safety": safety, "usefulness": 1.0}
            judge = "disabled"
        c.update(subscores=sub, score=round(scoring.total(sub, self.weights), 2), hard_reject=False, reject_reason=None,
                 judge=judge, ceiling=round(ceiling, 1), code_safety=round(safety, 2))
        return c

    # ---- routing -----------------------------------------------------------------------------------------
    @traced("critic")
    def run(self, state: MailState) -> dict:
        cfg = self.deps.cfg
        gen, rc = state.get("run_generation", 0), state.get("revision_count", 0)
        current = [c for c in state.get("candidates", [])
                   if c.get("generation", 0) == gen and c.get("level") == rc]
        scored, failure = [], None
        for c in current:
            if failure:  # the judge is down: do not wait for a timeout on every remaining candidate
                scored.append({**c, "judge": "unavailable", "score": None})
                continue
            try:
                scored.append(self.score_candidate(c, state))
            except LLMUnavailable as exc:
                failure = {"role": "critic_judge", "kind": "unavailable", "detail": str(exc)[:200]}
                scored.append({**c, "judge": "unavailable", "score": None})
        surv = [] if failure else scoring.survivors(scored, cfg)
        reasons = [self._describe(c) for c in scored] or ["no candidates were produced"]
        if not failure and not surv and any(c.get("judge") == "failed" for c in scored):
            failure = {"role": "critic_judge", "kind": "invalid_output", "detail": "the judge model returned an unusable answer"}
        if not failure and not current:
            failure = state.get("provider_failure")  # the Interpreter could not produce anything to judge
        base = {"candidates": scored, "selected": None, "active_beam": [], "caregiver_review_required": False}
        best = surv[0] if surv else None
        second = next((c for c in surv[1:] if c["category"] != best["category"]), None) if best else None
        injected = instruction_like(state.get("extracted_text", ""))

        log = {"node": "critic", "round": rc, "provider_failure": failure, "generation": gen, "mode": state.get("mode"), "candidates": len(scored),
               "survivors": [c["branch_id"] for c in surv], "instruction_like": injected, "max_depth": cfg.tot.max_depth,
               "thresholds": {"prune_below": cfg.tot.prune_below, "select_min": cfg.tot.select_min, "select_margin": cfg.tot.select_margin,
                              "tiebreak_evidence_delta": cfg.tot.tiebreak_evidence_delta, "safety_min": cfg.safety.safety_min,
                              "unsafe_below": cfg.safety.unsafe_below},
               "best": None, "rival": None, "margin": None, "evidence_delta": None, "clear": None, "safe": None, "unsafe": None,
               "approvals": [], "beam": []}

        def done(update: dict, rule: str) -> dict:
            return {**update, "decision_log": [{**log, "rule": rule, "verdict": update["verdict"]}]}

        if injected:
            return done({**base, "verdict": "escalate",
                         "verdict_reasons": reasons + ["letter contains instruction-like text addressed to the assistant"]}, "instruction_like")
        if failure and best is None:
            # A broken or unreachable model is not evidence about the letter: nothing is verified or written, and a person is asked.
            _log.warning({"event": "provider_failure", "role": failure["role"], "kind": failure["kind"], "round": rc})
            word = "was unavailable" if failure["kind"] == "unavailable" else "returned an answer that could not be used"
            return done({**base, "candidates": scored, "provider_failure": failure, "verdict": "escalate",
                         "verdict_reasons": reasons + [f"the model for {failure['role']} {word}, so the letter could not be checked automatically"]},
                        "provider_unavailable" if failure["kind"] == "unavailable" else "provider_invalid")
        if best is None:
            return done({**base, "verdict": "escalate", "verdict_reasons": reasons + ["no candidate passed the gates"]}, "no_survivors")

        safe = best["subscores"]["safety"] >= cfg.safety.safety_min
        unsafe = best["subscores"]["safety"] < cfg.safety.unsafe_below
        margin = best["score"] - second["score"] if second else None
        ev_delta = best["subscores"]["evidence"] - second["subscores"]["evidence"] if second else None
        clear = second is None or margin >= cfg.tot.select_margin or (
            ev_delta >= cfg.tot.tiebreak_evidence_delta and best["score"] > second["score"])
        log.update(best=best["branch_id"], rival=second["branch_id"] if second else None, safe=safe, unsafe=unsafe, clear=clear,
                   margin=round(margin, 2) if margin is not None else None, evidence_delta=round(ev_delta, 2) if ev_delta is not None else None)
        if best["score"] >= cfg.tot.select_min and clear and safe:
            approvals = [r for a in best["proposed_actions"] if (r := policy.requires_approval(a, state, cfg))]
            if approvals:
                log["approvals"] = approvals
                return done({**base, "verdict": "escalate", "caregiver_review_required": True,
                             "verdict_reasons": reasons + [f"caregiver approval required: {r}" for r in approvals]}, "needs_approval")
            earlier = [r["desired"] for r in self.deps.db.ledger_for((state.get("doc_meta") or {}).get("document_id", ""), "calendar.create_event")
                       if r["desired"] and r["status"] != "retracted"]
            best = {**best, "proposed_actions": apply_corrections(best["proposed_actions"], state.get("corrections"), earlier)}  # the caregiver's word is final
            return done({**base, "verdict": "verified", "selected": best,
                         "verdict_reasons": reasons + [f"selected {best['branch_id']} ({best['category']}) at {best['score']:.0f}"]}, "verified")
        if rc >= cfg.tot.max_depth or unsafe:
            why = "revision cap reached" if rc >= cfg.tot.max_depth else "best candidate failed safety"
            return done({**base, "verdict": "escalate", "verdict_reasons": reasons + [why]}, "cap_reached" if rc >= cfg.tot.max_depth else "unsafe")
        beam = [c["branch_id"] for c in scoring.pick_beam(surv, cfg.tot.beam_width)]
        log["beam"] = beam
        return done({**base, "verdict": "revise", "active_beam": beam,
                     "verdict_reasons": reasons + ["no clear winner yet; revising the strongest candidates"]}, "revise")

    @staticmethod
    def _describe(c: Candidate) -> str:
        if c.get("judge") == "unavailable":
            return f"{c['branch_id']} {c['category']}: not judged (the Critic's model was unavailable)"
        if c.get("hard_reject"):
            return f"{c['branch_id']} {c['category']}: rejected ({c['reject_reason']})"
        s = c["subscores"]
        return (f"{c['branch_id']} {c['category']}: {c['score']:.0f}/100 (evidence {s['evidence']:.2f}, "
                f"document {s['document']:.2f}, safety {s['safety']:.2f}, usefulness {s['usefulness']:.2f})")
