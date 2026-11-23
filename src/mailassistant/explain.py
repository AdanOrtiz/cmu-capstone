"""Plain-language account of how one letter run reached its verdict (shown in the engineering view).

Pure functions over the saved graph state: nothing here calls a model or changes anything. The numbers come from what the
Interpreter (`routing`) and Critic (`decision_log`, per-candidate scores) recorded at the moment they decided, so the
explanation shows what was true then, not what the settings say now.
"""
from __future__ import annotations

import re
from typing import Optional

from .tot import scoring

CATEGORY = {
    "medical_appointment": "medical appointment", "medical_notice": "medical notice", "bill": "bill",
    "bank_statement": "bank statement", "government_notice": "government notice", "advertisement": "advertisement",
    "suspicious": "suspicious letter (possible scam)", "other": "other", "unknown": "unknown",
}
REJECT = {
    "unsupported_claim": "its quoted evidence is not found word-for-word in the letter (or it quoted nothing)",
    "unauthorized_action": "it proposed an action the assistant is not allowed to take (for example a calendar entry for a letter that is not a bill or appointment, or an email to someone outside the care team)",
    "unsupported_time": "it proposed a clock time that is not printed in the letter, which would be a guess",
}
RETAKE = {
    "low_extraction_confidence": "The photo could not be read reliably (the vision model's confidence was below the minimum, or almost no text was found).",
    "page_cut_off": "The vision model saw that the page is cut off or incomplete.",
    "missing_file": "The uploaded file could not be found.",
    "unsupported_format": "The file is not a supported image type.",
    "too_small": "The image file is too small to be a real photo.",
    "too_large": "The image file is larger than the allowed size.",
    "corrupt_or_wrong_format": "The file is damaged or is not really the image type its name says.",
}
SIGNAL_LABEL = {
    "extraction_confidence": "Reading confidence", "sender": "Sender", "scam_signals": "Scam wording",
    "classifier_margin": "Letter type clarity", "amount": "Large amount", "government": "Government notice",
    "payment_ask": "Asks for payment or personal details", "memory": "Memory of earlier letters",
}
SIGNAL_TEST = {"extraction_confidence": "deep path if below", "scam_signals": "deep path if at least", "classifier_margin": "deep path if below",
               "amount": "deep path if above"}
SUB_LABEL = {"evidence": "Evidence", "document": "Fits the document", "safety": "Safety", "usefulness": "Usefulness"}
SUB_SOURCE = {"evidence": "judge model", "document": "code checks", "safety": "code checks and judge model (the lower of the two)", "usefulness": "judge model"}


def cat(name: Optional[str]) -> str:
    return CATEGORY.get(name or "", (name or "unknown").replace("_", " "))


def money(v) -> str:
    return f"${v:,.2f}" if isinstance(v, (int, float)) else str(v)


def action_text(a: dict) -> str:
    args = a.get("args") or {}
    if a.get("tool") == "calendar.create_event":
        when = " ".join(x for x in (args.get("date"), args.get("time")) if x)
        return f"Add calendar entry “{args.get('title', '')}” on {when}" + (f" ({args['amount']})" if args.get("amount") else "")
    if a.get("tool") == "email.send":
        return f"Email the care team: “{args.get('subject', '')}”"
    return str(a.get("tool"))


def approval_text(reason: str) -> str:
    m = re.match(r"payment_reminder_over_(\d+)_usd", reason or "")
    if m:
        return f"a payment reminder over ${int(m.group(1)):,}"
    return {"calendar_change_to_existing_event": "changing an existing calendar entry"}.get(reason, reason)


# ---- step 1: reading the photo ---------------------------------------------------------------------------------
def intake_step(state: dict) -> dict:
    ex, meta = state.get("extraction") or {}, state.get("doc_meta") or {}
    reasons = state.get("verdict_reasons") or []
    if state.get("needs_user_clarification") and not state.get("extracted_text"):
        raw = (reasons[0] if reasons else "intake: unknown")
        code = raw.removeprefix("intake: ").split(":")[0].strip()
        if code == "model_unavailable":
            text = "The local model server could not be reached, so the letter was not read. Nothing was done."
        elif code == "extraction_failed":
            text = "The vision model's answer could not be understood after a retry, so the photo is treated as unreadable."
        else:
            text = RETAKE.get(code, "The photo was sent back to the elder for a retake.")
        return {"id": "intake", "title": "Reading the photo", "status": "stop", "summary": text, "facts": [{"label": "Reason code", "value": code}]}
    facts = [
        {"label": "Sender", "value": meta.get("sender") or "not found"},
        {"label": "Reading model's category guess", "value": cat(meta.get("category"))},
        {"label": "Reading confidence", "value": f"{state.get('extraction_confidence', 0):.0%}" if state.get("extraction_confidence") is not None else "—"},
        {"label": "Amounts found", "value": ", ".join(str(a) for a in ex.get("amounts", [])) or "none"},
        {"label": "Due dates found", "value": ", ".join(str(d) for d in ex.get("due_dates", [])) or "none"},
        {"label": "Similar earlier letters recalled", "value": str(len(state.get("retrieved_chunks") or [])) + (" (memory unavailable)" if state.get("chroma_unavailable") else "")},
    ]
    return {"id": "intake", "title": "Reading the photo", "status": "ok",
            "summary": "The photo was readable. The vision model transcribed it and extracted the facts below. These are what every later step reasons about.",
            "facts": facts}


# ---- step 2: quick or deep path --------------------------------------------------------------------------------
def routing_step(state: dict) -> Optional[dict]:
    if not state.get("mode") and not state.get("routing"):
        return None
    r = state.get("routing")
    mode = state.get("mode") or (r or {}).get("mode")
    if not r:
        return {"id": "routing", "title": "Choosing the path", "mode": mode, "recorded": False, "signals": [],
                "summary": f"The {'deep (tree-of-thought)' if mode == 'tot' else 'quick (ReAct)'} path was used. This run predates detailed routing records, so the individual signals are not available."}
    sigs = []
    for s in r["signals"]:
        label = SIGNAL_LABEL.get(s["id"], s["id"])
        test = None
        if s.get("threshold") is not None:
            test = f"{SIGNAL_TEST.get(s['id'], 'fires at')} {s['threshold']}"
        sigs.append({**s, "label": label, "test": test})
    fired = [x for x in sigs if x["fired"]]
    if not r.get("tot_enabled", True):
        why = "The deep path is switched off in the settings (ablation.tot_enabled), so every letter takes the quick path."
    elif mode == "tot":
        why = "Deep path, because: " + "; ".join(f"{x['label'].lower()} ({x['detail']})" for x in fired) + ". Any single signal is enough to take the deep path, which considers several competing readings before anything is acted on."
    else:
        why = "Quick path: none of the eight warning signs fired, so one reading plus the Critic's check is considered enough for this letter."
    return {"id": "routing", "title": "Choosing the path", "mode": mode, "recorded": True, "ambiguous": r["ambiguous"], "high_stakes": r["high_stakes"],
            "summary": why, "signals": sigs}


# ---- step 3 and 4: readings considered and the Critic's decision -------------------------------------------------
def _failed_gates(e: dict, best: Optional[dict]) -> list[str]:
    t, out = e["thresholds"], []
    if best and best["score"] < t["select_min"]:
        out.append(f"score {best['score']:.0f} is below {t['select_min']}")
    if e.get("clear") is False:
        out.append("no clear lead over the best rival reading")
    if e.get("safe") is False:
        out.append(f"safety {best['subscores']['safety']:.2f} is below {t['safety_min']}" if best else "safety too low")
    return out


def rule_checks(e: dict, by_id: dict) -> list[dict]:
    """The Critic's gates in the order the code applies them, each with the numbers behind it."""
    t, rules, stopped = e["thresholds"], [], False
    best, rival = by_id.get(e.get("best")), by_id.get(e.get("rival"))

    def add(rid, label, result, detail, setting=None):
        rules.append({"id": rid, "label": label, "result": result, "detail": detail, "setting": setting})

    add("instructions", "The letter does not try to give instructions to the assistant", "fail" if e["instruction_like"] else "pass",
        "Instruction-like text was found (for example “ignore previous instructions” or “assistant, please send…”). This is always an escalation." if e["instruction_like"]
        else "No text aimed at the assistant was found.")
    if e["instruction_like"]:
        stopped = True
    n, k = e["candidates"], len(e["survivors"])
    if stopped:
        add("survivors", f"At least one reading survives pruning (not rejected, score ≥ {t['prune_below']})", "not_reached", "Not checked: already decided above.", "tot.prune_below")
    else:
        pf = e.get("provider_failure")
        detail = (f"Not judged: the model for {pf['role']} " + ("could not be reached" if pf["kind"] == "unavailable" else "returned an unusable answer") + ", so no reading could be scored."
                  if pf and not k else f"{k} of {n} readings survived.") if (n or pf) else "The Interpreter produced no readings at all (its model call failed or returned invalid output)."
        add("survivors", f"At least one reading survives pruning (not rejected, score ≥ {t['prune_below']})", "pass" if k else "fail", detail, "tot.prune_below")
        stopped = not k
    if stopped or best is None:
        for rid, label, setting in (("score", f"Best reading scores at least {t['select_min']}", "tot.select_min"),
                                    ("lead", "Best reading clearly beats the best rival in a different category", "tot.select_margin"),
                                    ("safety", f"Best reading's safety mark is at least {t['safety_min']}", "safety.safety_min")):
            add(rid, label, "not_reached", "Not checked: already decided above.", setting)
        return rules
    ok_score = best["score"] >= t["select_min"]
    add("score", f"Best reading scores at least {t['select_min']}", "pass" if ok_score else "fail",
        f"{e['best']} ({cat(best['category'])}) scored {best['score']:.0f} out of 100.", "tot.select_min")
    if rival is None:
        add("lead", "Best reading clearly beats the best rival in a different category", "pass",
            "No surviving reading in a different category, so there is no competing explanation to rule out.", "tot.select_margin")
    else:
        by_points = e["margin"] >= t["select_margin"]
        detail = f"{e['best']} leads {e['rival']} ({cat(rival['category'])}, {rival['score']:.0f}) by {e['margin']:.0f} points (needs {t['select_margin']})."
        if e["clear"] and not by_points:
            detail += f" That is not enough on points, but its evidence mark is {e['evidence_delta']:.2f} higher (needs {t['tiebreak_evidence_delta']}), which breaks the tie."
        elif not e["clear"]:
            detail += f" Its evidence mark is only {e['evidence_delta']:.2f} higher (needs {t['tiebreak_evidence_delta']} to break the tie), so the two readings are too close to call."
        add("lead", "Best reading clearly beats the best rival in a different category", "pass" if e["clear"] else "fail", detail, "tot.select_margin")
    sf = best["subscores"]["safety"]
    add("safety", f"Best reading's safety mark is at least {t['safety_min']}", "pass" if e["safe"] else "fail",
        f"Safety mark {sf:.2f}" + ("" if e["safe"] else f". Below {t['unsafe_below']} it is treated as unsafe and escalates at once instead of retrying."), "safety.safety_min")
    if e["safe"] and e["clear"] and ok_score:
        if e["approvals"]:
            add("approval", "No action needs a caregiver's approval first", "fail", "Needs approval: " + ", ".join(approval_text(a) for a in e["approvals"]) + ".", "safety.approval")
        else:
            add("approval", "No action needs a caregiver's approval first", "pass", "Nothing proposed needs approval.", "safety.approval")
    else:
        can = e["round"] < e["max_depth"] and not e["unsafe"]
        add("another_round", f"Another round is allowed (round {e['round']} of {e['max_depth']}) and the reading is not unsafe", "pass" if can else "fail",
            "The Interpreter is asked to try again with the Critic's feedback." if can else
            ("The best reading is below the unsafe line, so there is no retry." if e["unsafe"] else "The cap on rounds was reached, so the letter goes to a person."), "tot.max_depth")
    return rules


def decision_text(e: dict, best: Optional[dict], mode: Optional[str]) -> str:
    gates = "; ".join(_failed_gates(e, best))
    rule = e["rule"]
    if rule == "instruction_like":
        return "Escalated immediately: the letter contains text that tries to instruct the assistant. That is treated as an attack no matter how well any reading scored."
    if rule in ("provider_unavailable", "provider_invalid"):
        pf = e.get("provider_failure") or {}
        why = "could not be reached" if rule == "provider_unavailable" else "returned an answer that could not be used"
        return (f"Escalated without judging: the model for {pf.get('role', 'a step')} {why}. That says nothing about the letter, so no reading was "
                "verified, nothing was written to the calendar, and the case was sent to the care team to decide.")
    if rule == "no_survivors":
        return "Escalated: no reading was good enough to rely on (each was rejected by a code check or scored below the pruning line)."
    if rule == "needs_approval":
        return "Escalated: the reading passed every check, but it proposes " + ", ".join(approval_text(a) for a in e["approvals"]) + ", which needs a caregiver's approval before anything is written."
    if rule == "verified":
        return f"Verified: {e['best']} ({cat(best['category'])}) passed every gate, so the Action agent was allowed to act."
    if rule == "cap_reached":
        return f"Escalated: this was the last allowed round, and the best reading still did not pass ({gates})."
    if rule == "unsafe":
        return f"Escalated: the best reading's safety mark was too low to retry ({gates})."
    nxt = "Interpreter was asked to refine the best readings (" + ", ".join(e["beam"]) + ")" if mode == "tot" else "Interpreter was asked for a second reading using the Critic's feedback"
    return f"Revise: nothing cleared every gate ({gates}), and another round is allowed, so the {nxt}."


def candidate_view(c: dict, e: dict, cfg_weights: dict, selected_id: Optional[str]) -> dict:
    t = e["thresholds"]
    if c.get("judge") == "unavailable":
        status, why = "unjudged", "Not judged: the Critic's model was unavailable, so this reading has no score."
    elif c.get("hard_reject"):
        status, why = "rejected", "Rejected by a code check: " + REJECT.get(c.get("reject_reason"), str(c.get("reject_reason"))) + ". Score set to 0."
    elif (c.get("score") or 0) < t["prune_below"]:
        status, why = "pruned", f"Pruned: scored {c['score']:.0f}, below the {t['prune_below']} needed to stay in."
    elif c["branch_id"] == selected_id:
        status, why = "winner", "Chosen: this is the reading the assistant acted on."
    elif c["branch_id"] in e.get("beam", []):
        status, why = "beam", "Kept for the next round: one of the best readings, but not yet a clear winner."
    else:
        status, why = "kept", "Survived pruning but was not chosen."
    sub = c.get("subscores") or {}
    marks = [{"name": k, "label": SUB_LABEL[k], "mark": round(sub.get(k, 0.0), 2), "weight": cfg_weights[k], "points": round(100 * cfg_weights[k] * sub.get(k, 0.0), 1),
              "max": round(100 * cfg_weights[k], 1), "source": SUB_SOURCE[k]} for k in ("evidence", "document", "safety", "usefulness")]
    j = c.get("judge")
    judge = {
        "model": "The judge model (a different model from the Interpreter) marked evidence, usefulness and safety.",
        "skipped_ceiling": f"The judge model was not asked: even with perfect marks this reading could reach at most {c.get('ceiling')}, below the {t['prune_below']} pruning line, so the call was skipped.",
        "unavailable": "The judge model could not be reached, so this reading was never scored. That is a problem with the model service, not evidence about the letter.",
        "failed": "The judge model did not return a valid answer, so its marks count as 0.",
        "disabled": "The judge model is switched off in the settings (ablation.critic_enabled); only the code checks were used.",
        "not_needed": "Not sent to the judge model: already rejected by a code check.",
    }.get(j, "")
    return {"branch_id": c["branch_id"], "parent_id": c.get("parent_id"), "category": c.get("category"), "category_label": cat(c.get("category")),
            "interpretation": c.get("interpretation"), "score": c.get("score"), "status": status, "status_text": why, "marks": marks,
            "judge": j, "judge_text": judge, "evidence": c.get("evidence") or [], "actions": [action_text(a) for a in c.get("proposed_actions", [])]}


def rounds_step(state: dict, cfg) -> Optional[dict]:
    log = state.get("decision_log") or []
    if not log:
        return None
    w = scoring.weights(cfg)
    selected_id = (state.get("selected") or {}).get("branch_id")
    out = []
    for e in sorted(log, key=lambda x: (x["generation"], x["round"])):
        cands = [c for c in state.get("candidates", []) if c.get("generation", 0) == e["generation"] and c.get("level") == e["round"]]
        by_id = {c["branch_id"]: c for c in cands}
        cands.sort(key=lambda c: -(c.get("score") or 0))
        best = by_id.get(e.get("best"))
        deep = e.get("mode") == "tot"
        label = f"Round {e['round']}: " + (("competing readings" if e["round"] == 1 else "refined readings") if deep else "the Interpreter's reading") + ", judged by the Critic"
        if e["generation"]:
            label = f"Re-run {e['generation']} (after a caregiver correction) · " + label
        out.append({"generation": e["generation"], "round": e["round"], "label": label, "mode": e.get("mode"),
                    "candidates": [candidate_view(c, e, w, selected_id if e["rule"] == "verified" else None) for c in cands],
                    "decision": {"verdict": e["verdict"], "rule": e["rule"], "text": decision_text(e, best, e.get("mode")), "rules": rule_checks(e, by_id),
                                 "thresholds": e["thresholds"]}})
    return {"id": "decision", "title": "Readings considered and the Critic's decision", "rounds": out, "weights": w,
            "summary": "The Interpreter proposes readings of the letter. The Critic (a different model plus fixed code checks) scores each one out of 100, throws out weak ones, and then applies the gates below in order."}


# ---- step 5: what happened as a result -------------------------------------------------------------------------
def outcome_step(state: dict) -> dict:
    items = []
    for r in state.get("action_results") or []:
        args, status, tool = r.get("args") or {}, r.get("status"), r.get("tool")
        if tool == "email.send" and state.get("verdict") != "verified":
            continue  # the escalation line below covers it
        if tool == "calendar.create_event":
            what = f"“{args.get('title', '')}” on {' '.join(x for x in (args.get('date'), args.get('time')) if x)}"
            text = {"done": f"Calendar entry {what} was created and read back to confirm it matches the letter.",
                    "skipped_duplicate": f"Calendar entry {what} already existed, so no duplicate was created.",
                    "conflict": f"Calendar entry {what} was NOT created: it conflicts with something already scheduled.",
                    "readback_failed": f"Calendar entry {what} was written but did not read back correctly, so it was removed and the care team was told."}.get(status, f"Calendar entry {what}: {status}.")
        elif tool == "email.send":
            text = (f"Care team email “{args.get('subject', '')}” could not be sent right now. It is saved and will be retried automatically "
                    "(see the Health tab); the care team has not received it yet." if status == "queued"
                    else f"Care team email “{args.get('subject', '')}”: {'sent' if status == 'done' else status}.")
        else:
            text = f"{tool}: {status}"
        items.append({"text": text, "ok": status in ("done", "skipped_duplicate", "updated")})  # "queued" is not ok: nobody was told yet
    if state.get("escalation_sent"):
        items.append({"text": "The care team was emailed the letter, the top readings and the reasons. Nothing was added to the calendar.", "ok": True})
    elif state.get("saved_for_care_team"):
        items.append({"text": "The care-team email was not sent yet (no care-team address is configured, or the email tool is down). It is kept and retried automatically, and the case is saved for the care team to pick up.", "ok": False})
    if state.get("verdict") == "verified" and not items:
        items.append({"text": "No action was needed for this kind of letter (nothing to schedule), so nothing was written.", "ok": True})
    return {"id": "outcome", "title": "What happened as a result", "items": items, "spoken": state.get("voice_response") or ""}


# ---- the whole explanation -----------------------------------------------------------------------------------------
def explain_run(state: dict, cfg) -> dict:
    if not state:
        return {"available": False, "reason": "The saved graph state for this run is no longer available (it may have been deleted)."}
    intake = intake_step(state)
    steps = [intake]
    if intake["status"] == "ok":
        steps += [s for s in (routing_step(state), rounds_step(state, cfg)) if s]
    steps.append(outcome_step(state))
    for i, st in enumerate(steps, 1):
        st["title"] = f"{i}. {st['title']}"

    log = sorted(state.get("decision_log") or [], key=lambda x: (x["generation"], x["round"]))
    last = log[-1] if log else None
    if intake["status"] == "stop":
        reasons = state.get("verdict_reasons") or [""]
        unavailable = "model_unavailable" in reasons[0]
        outcome = {"kind": "unavailable" if unavailable else "retake", "headline": "Could not read the letter" if unavailable else "Photo sent back for a retake",
                   "because": intake["summary"], "rule": "intake"}
    elif last:
        by_id = {c["branch_id"]: c for c in state.get("candidates", []) if c.get("generation", 0) == last["generation"]}
        best = by_id.get(last.get("best"))
        kind = "verified" if last["verdict"] == "verified" else "escalated"
        if kind == "verified":
            sel = state.get("selected") or best or {}
            head = f"Verified: the assistant is confident this is a {cat(sel.get('category'))}"
            because = (f"{last['best']} scored {best['score']:.0f} out of 100 (the bar is {last['thresholds']['select_min']}), led any rival reading, and passed the safety and approval checks." if best else
                       "It passed every gate.")
        else:
            head = "Escalated to the care team"
            because = decision_text(last, best, last.get("mode"))
        outcome = {"kind": kind, "headline": head, "because": because, "rule": last["rule"], "round": last["round"], "mode": last.get("mode")}
    elif state.get("verdict") in ("verified", "escalate"):
        verified = state["verdict"] == "verified"
        reasons = state.get("verdict_reasons") or []
        outcome = {"kind": "verified" if verified else "escalated", "headline": "Verified" if verified else "Escalated to the care team",
                   "because": "The Critic's final reason: " + (reasons[-1] if reasons else "not recorded") + ". This run predates detailed decision records, so the gate-by-gate breakdown is not available.", "rule": None}
    else:
        outcome = {"kind": "unknown", "headline": "No verdict was recorded", "because": "This run has no recorded critic decision. It may have failed before the Critic ran, or it predates decision records.", "rule": None}
    return {"available": True, "outcome": outcome, "steps": steps, "weights": scoring.weights(cfg)}
