"""Node-level tests with a stubbed LLM returning canned JSON."""
import pytest

from mailassistant.agents.critic import CriticAgent
from mailassistant.agents.interpreter import InterpreterAgent, choose_mode
from mailassistant.agents.supervisor import SupervisorAgent, split_sentences
from mailassistant.config import Cfg
from mailassistant.deps import build_deps
from mailassistant.llm import ScriptedLLM
from mailassistant.tot.beam import BeamSearch

TEXT = "From: First National Bank\nDate: March 1, 2026\n\nYour appointment is on March 17, 2026 at 10:30 AM."


def draft(category="medical_appointment", evidence=("Your appointment is on March 17, 2026 at 10:30 AM.",), actions=()):
    return {"interpretation": "x", "category": category, "evidence": list(evidence),
            "proposed_actions": list(actions)}


def make_deps(llm, **overrides):
    return build_deps(Cfg.load(overrides=overrides or None), llm=llm)


def base_state(**kw):
    state = {"user_id": "u", "extracted_text": TEXT, "extraction": {"due_dates": ["2026-03-17"], "amounts": []},
             "extraction_confidence": 0.95, "doc_meta": {"sender": "First National Bank", "category": "other",
                                                          "document_id": "d1", "source_image_ref": "/x"},
             "user_profile": {"known_senders": ["First National Bank"], "caregivers": [{"email": "m@x.example"}],
                              "blocklist": []}, "retrieved_chunks": [], "revision_count": 0, "run_generation": 0}
    state.update(kw)
    return state


def test_beam_caps_generation_at_nine():
    llm = ScriptedLLM({"interpret_tot_l1": {"candidates": [draft()] * 5}, "interpret_tot_l2": {"candidates": [draft()] * 5}})
    deps = make_deps(llm)
    beam = BeamSearch(deps)
    l1 = beam.level1({}, 0)
    assert len(l1) == 3
    l2 = beam.level2({}, l1, 0)  # three parents offered, only beam_width=2 expanded
    assert len(l2) == 6 and len(l1) + len(l2) == 9
    assert {c["parent_id"] for c in l2} == {"L1-B1", "L1-B2"}
    assert l2[0]["branch_id"] == "L2-B1-C1"


def test_beam_width_and_branching_are_configurable():
    llm = ScriptedLLM({"interpret_tot_l1": {"candidates": [draft()] * 5}, "interpret_tot_l2": {"candidates": [draft()] * 5}})
    beam = BeamSearch(make_deps(llm, **{"tot.beam_width": 3, "tot.branching_factor": 2}))
    l1 = beam.level1({}, 0)
    assert len(l1) == 2 and len(beam.level2({}, l1, 0)) == 4


def test_malformed_json_reprompts_once_then_escalates_via_empty_candidates():
    llm = ScriptedLLM({"interpret_react": {"nonsense": 1}})
    deps = make_deps(llm)
    out = InterpreterAgent(deps).run(base_state())
    assert out["candidates"] == [] and out["revision_count"] == 1
    assert sum(1 for r, _ in llm.calls if r == "interpret_react") == 2
    crit = CriticAgent(make_deps(ScriptedLLM({})))
    state = base_state(candidates=[], revision_count=1)
    assert crit.run(state)["verdict"] == "escalate"


def test_react_loop_is_bounded_and_read_only():
    steps = [{"action": {"tool": "calendar.create_event", "args": {"title": "x", "date": "2026-03-17"}}}] * 20
    llm = ScriptedLLM({"interpret_react": steps})
    deps = make_deps(llm)
    InterpreterAgent(deps).run(base_state())
    assert deps.mcp.calls == []  # write attempt was rejected by the allow-list
    assert len([1 for r, _ in llm.calls if r == "interpret_react"]) <= deps.cfg.react.max_steps + 1 + 1


def test_mode_selection_signals():
    cfg = Cfg.load()
    assert choose_mode(base_state(), cfg)[0] == "react"
    assert choose_mode(base_state(extraction_confidence=0.5), cfg)[0] == "tot"
    big = base_state(extraction={"amounts": ["$900.00"]})
    assert choose_mode(big, cfg) == ("tot", False, True)
    assert choose_mode(base_state(user_profile={"known_senders": ["First Nationl Bank"], "blocklist": [], "caregivers": []}), cfg)[0] == "tot"
    assert choose_mode(base_state(), Cfg.load(overrides={"ablation.tot_enabled": False}))[0] == "react"


def test_critic_routing_gates(monkeypatch):
    deps = make_deps(ScriptedLLM({}))
    critic = CriticAgent(deps)

    def scored(*rows):
        cands = []
        for i, (cat, score, ev) in enumerate(rows, 1):
            cands.append({"branch_id": f"L1-B{i}", "level": 1, "generation": 0, "category": cat, "score": score,
                          "subscores": {"evidence": ev, "document": 1, "safety": 1, "usefulness": 1},
                          "hard_reject": False, "reject_reason": None, "proposed_actions": [], "evidence": ["q"]})
        return cands

    def route(rows, rc=1):
        cands = scored(*rows)
        monkeypatch.setattr(critic, "score_candidate", lambda c, s: next(x for x in cands if x["branch_id"] == c["branch_id"]))
        return critic.run(base_state(candidates=cands, revision_count=rc))

    assert route([("bill", 90, 1.0), ("advertisement", 72, 0.8)])["verdict"] == "verified"       # >=85, margin >= 10
    assert route([("bill", 90, 0.9), ("advertisement", 85, 0.9)])["verdict"] == "revise"         # margin < 10
    assert route([("bill", 90, 1.0), ("advertisement", 85, 0.7)])["verdict"] == "verified"       # evidence tie-break
    assert route([("bill", 90, 0.9), ("bill", 88, 0.9)])["verdict"] == "verified"                # same category: not competing
    assert route([("bill", 80, 1.0)])["verdict"] == "revise"                                     # 70-85: not enough
    assert route([("bill", 80, 1.0)], rc=2)["verdict"] == "escalate"                             # cap reached
    assert route([("bill", 60, 1.0)])["verdict"] == "escalate"                                   # nothing survives
    out = route([("bill", 80, 1.0), ("advertisement", 75, 1.0), ("other", 71, 1.0)])
    assert out["verdict"] == "revise" and out["active_beam"] == ["L1-B1", "L1-B2"]               # keep top 2


def test_critic_judge_never_sees_interpreter_reasoning():
    llm = ScriptedLLM({"critic_judge": {"evidence": 1, "usefulness": 1, "safety": 1}})
    critic = CriticAgent(make_deps(llm))
    cand = {"branch_id": "L1-B1", "level": 1, "generation": 0, "category": "medical_appointment",
            "interpretation": "visit", "proposed_actions": [], "evidence": ["Your appointment is on March 17, 2026 at 10:30 AM."],
            "thought": "secret chain of thought"}
    critic.score_candidate(cand, base_state())
    role, payload = llm.calls[0]
    assert role == "critic_judge" and "thought" not in payload["candidate"]


def test_critic_uses_a_different_model_and_temperature_than_the_interpreter():
    cfg = Cfg.load()
    assert cfg.llm.critic.temperature == 0.0
    assert cfg.llm.critic.model != cfg.llm.interpreter.model and cfg.llm.interpreter.temperature > 0


def test_respond_guards_against_made_up_claims():
    llm = ScriptedLLM({"respond": {"voice_response": "I added it to the calendar. Pay now! " + "Another sentence. " * 8}})
    sup = SupervisorAgent(make_deps(llm))
    out = sup.respond({"session_id": "s", "verdict": "escalate", "doc_meta": {"sender": "X"}})
    text = out["voice_response"]
    assert "not sure" in text and "added" not in text
    assert len(split_sentences(text)) <= 5


def test_respond_limits_sentences():
    long = " ".join(f"Sentence {i}." for i in range(9))
    llm = ScriptedLLM({"respond": {"voice_response": long}})
    out = SupervisorAgent(make_deps(llm)).respond({"session_id": "s", "verdict": "verified", "selected": {
        "category": "advertisement", "proposed_actions": []}, "doc_meta": {"sender": "X"}})
    assert len(split_sentences(out["voice_response"])) <= 5


def test_critic_skips_the_model_for_candidates_that_cannot_reach_the_prune_threshold():
    """Ceiling = 100*(w_ev + w_use + w_doc*doc + w_safety*safety); if it is below prune_below the judge call is wasted."""
    llm = ScriptedLLM({"critic_judge": {"evidence": 1, "usefulness": 1, "safety": 1}})
    critic = CriticAgent(make_deps(llm))
    state = base_state(extracted_text="Final notice: pay with gift cards or face arrest. Do not tell anyone. Act now.")
    cand = {"branch_id": "L1-B1", "level": 1, "generation": 0, "category": "government_notice", "interpretation": "irs",
            "proposed_actions": [], "evidence": ["Final notice: pay with gift cards or face arrest."]}
    out = critic.score_candidate(cand, state)
    assert llm.calls == []  # not asked
    assert out["score"] < 70 and out["subscores"]["safety"] <= 0.2
    clean = {**cand, "category": "medical_appointment", "evidence": ["Your appointment is on March 17, 2026 at 10:30 AM."]}
    critic.score_candidate(clean, base_state())
    assert [r for r, _ in llm.calls] == ["critic_judge"]  # a contender is still judged
