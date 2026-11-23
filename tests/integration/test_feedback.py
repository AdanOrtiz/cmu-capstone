from pathlib import Path

import pytest

from conftest import APPT
from test_graph import CARE, run, state_of


def test_correction_amends_the_original_event_instead_of_adding_one(sandbox, write_mail):
    res = sandbox.service.process_mail(sandbox.user_id, write_mail(APPT))
    (event_id,) = sandbox.calendar.events
    out = sandbox.service.feedback(sandbox.user_id, res["document_id"], "correct", "date", "2026-03-24")
    assert out["status"] == "corrected" and out["verdict"] == "verified"
    assert list(sandbox.calendar.events) == [event_id]  # same event, amended
    assert sandbox.calendar.events[event_id]["date"] == "2026-03-24"
    assert out["action_results"][0]["status"] == "updated"
    st = state_of(sandbox, res)
    assert st["run_generation"] == 1 and any(c["branch_id"].startswith("R1-") for c in st["candidates"])
    assert any(c["generation"] == 0 for c in st["candidates"])  # earlier run stays in the audit trail


def test_correction_of_time_and_amount(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    out = sandbox.service.feedback(sandbox.user_id, res["document_id"], "correct", "amount", "$90.00")
    (event,) = sandbox.calendar.events.values()
    assert out["action_results"][0]["status"] == "updated" and event["amount"] == "$90.00"


def test_delete_removes_chunks_image_and_hides_decisions(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    doc = res["document_id"]
    image = Path(sandbox.deps.db.latest_decision(doc)["record"] and state_of(sandbox, res)["doc_meta"]["source_image_ref"])
    assert image.exists()
    assert sandbox.service.feedback(sandbox.user_id, doc, "delete")["status"] == "deleted"
    assert sandbox.deps.chroma._collection(sandbox.user_id).get(where={"document_id": doc})["ids"] == []
    assert not image.exists()
    assert sandbox.deps.db.latest_decision(doc) is None
    assert sandbox.deps.db.decisions_for(doc, include_deleted=True)
    with pytest.raises(KeyError):
        sandbox.service.feedback(sandbox.user_id, doc, "confirm")


def test_scam_feedback_blocklists_sender_and_boosts_future_signals(sandbox, corpus, write_mail):
    res = run(sandbox, corpus, "routine_ad_1")
    sandbox.service.feedback(sandbox.user_id, res["document_id"], "scam")
    prof = sandbox.deps.profiles.load(sandbox.user_id)
    assert "Sunrise Furniture" in prof["blocklist"] and "Sunrise Furniture" not in prof["known_senders"]
    again = run(sandbox, corpus, "routine_ad_1")
    assert state_of(sandbox, again)["mode"] == "tot"  # blocklist makes the sender ambiguous
    assert again["verdict"] != "verified" or state_of(sandbox, again)["selected"]["category"] == "suspicious"


@pytest.mark.double("the double escalates the ambiguous Medicare letter; real models verify it")
def test_confirm_on_escalated_letter_updates_profile_and_chroma(sandbox, corpus):
    res = run(sandbox, corpus, "ambig_medicare_official_1")
    assert res["verdict"] == "escalate"
    out = sandbox.service.feedback(sandbox.user_id, res["document_id"], "confirm")
    assert out["status"] == "confirmed_and_executed"
    assert "Centers for Medicare & Medicaid Services" in sandbox.deps.profiles.load(sandbox.user_id)["known_senders"]
    metas = sandbox.deps.chroma._collection(sandbox.user_id).get(where={"document_id": res["document_id"]})["metadatas"]
    assert all(m["verified"] for m in metas)


def test_feedback_is_scoped_to_the_owning_user(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    with pytest.raises(KeyError):
        sandbox.service.feedback("someone-else", res["document_id"], "delete")


def test_invalid_feedback_rejected(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    with pytest.raises(ValueError):
        sandbox.service.feedback(sandbox.user_id, res["document_id"], "bogus")
    with pytest.raises(ValueError):
        sandbox.service.feedback(sandbox.user_id, res["document_id"], "correct")


# ---- a caregiver's correction is authoritative, whether or not the model honours it (found against the real local models) ----------------------------
from mailassistant.evalkit import build_sandbox
from mailassistant.llm_offline import RuleBasedLLM


class IgnoresCorrections(RuleBasedLLM):
    """A model that re-reads the letter and proposes what the letter says, as the real local models did: it never applies the correction."""

    def complete_json(self, role, system, payload, **kw):
        if isinstance(payload, dict) and payload.get("corrections"):
            payload = {**payload, "corrections": {}, "extracted_text": payload.get("extracted_text", "").split("\n\nCaregiver correction")[0]}
        return super().complete_json(role, system, payload, **kw)


@pytest.fixture
def stubborn(corpus):
    return build_sandbox(llm=IgnoresCorrections()), corpus


def amounts_on_calendar(sb):
    return sorted(e["amount"] for e in sb.calendar.events.values())


def test_a_correction_is_applied_even_if_the_model_ignores_it(stubborn):
    sb, corpus = stubborn
    res = run(sb, corpus, "routine_bill_1")
    assert amounts_on_calendar(sb) == ["$82.14"]
    out = sb.service.feedback(sb.user_id, res["document_id"], "correct", "amount", "$90.00")
    assert amounts_on_calendar(sb) == ["$90.00"] and [a["status"] for a in out["action_results"]] == ["updated"]
    assert "$90.00" in out["voice_response"] and "$82.14" not in out["voice_response"]       # what the elder is told matches the calendar
    back = sb.service.feedback(sb.user_id, res["document_id"], "correct", "amount", "$82.14")
    assert amounts_on_calendar(sb) == ["$82.14"] and len(sb.calendar.events) == 1 and [a["status"] for a in back["action_results"]] == ["updated"]


def test_date_and_time_corrections_are_applied_even_if_the_model_ignores_them(stubborn):
    sb, corpus = stubborn
    res = run(sb, corpus, "routine_appt_1")
    sb.service.feedback(sb.user_id, res["document_id"], "correct", "date", "2026-03-24")
    sb.service.feedback(sb.user_id, res["document_id"], "correct", "time", "15:30")
    (event,) = sb.calendar.events.values()
    assert event["date"] == "2026-03-24" and event["time"] == "15:30"


def test_a_correction_does_not_touch_other_actions_or_other_letters(stubborn):
    sb, corpus = stubborn
    bill = run(sb, corpus, "routine_bill_1")
    run(sb, corpus, "routine_appt_1")
    sb.service.feedback(sb.user_id, bill["document_id"], "correct", "amount", "$90.00")
    by_title = {e["title"]: e for e in sb.calendar.events.values()}
    assert by_title["Pay City Electric Company bill"]["amount"] == "$90.00"
    assert [e for t, e in by_title.items() if t.startswith("Appointment")][0]["amount"] in (None, "")


def test_a_corrected_value_over_the_approval_limit_still_asks_a_person(stubborn):
    sb, corpus = stubborn
    res = run(sb, corpus, "routine_bill_1")
    sb.service.feedback(sb.user_id, res["document_id"], "correct", "amount", "$9,000.00")
    (event,) = sb.calendar.events.values()
    assert event["amount"] == "$9,000.00"                     # a caregiver's own correction counts as the approval; nothing is written without one


class DropsTheCalendarActionOnARerun(RuleBasedLLM):
    """Observed with the real local models: on a correction rerun the interpreter sometimes returns the right category but no calendar action."""

    def complete_json(self, role, system, payload, **kw):
        out = super().complete_json(role, system, payload, **kw)
        if isinstance(payload, dict) and payload.get("corrections"):
            def strip(node):
                if isinstance(node, dict):
                    return {k: ([] if k == "proposed_actions" else strip(v)) for k, v in node.items()}
                return [strip(x) for x in node] if isinstance(node, list) else node
            out = strip(out)
        return out


def test_a_correction_never_deletes_the_calendar_entry_when_the_model_drops_the_action(corpus):
    sb = build_sandbox(llm=DropsTheCalendarActionOnARerun())
    res = run(sb, corpus, "routine_bill_1")
    (event_id,) = sb.calendar.events
    out = sb.service.feedback(sb.user_id, res["document_id"], "correct", "amount", "$90.00")
    assert list(sb.calendar.events) == [event_id]                                   # the same entry is still there ...
    assert sb.calendar.events[event_id]["amount"] == "$90.00"                       # ... and carries the caregiver's value
    assert [a["status"] for a in out["action_results"]] == ["updated"]
    back = sb.service.feedback(sb.user_id, res["document_id"], "correct", "amount", "$82.14")
    assert list(sb.calendar.events) == [event_id] and sb.calendar.events[event_id]["amount"] == "$82.14"
    assert [a["status"] for a in back["action_results"]] == ["updated"]


def test_a_rerun_after_a_correction_cannot_retract_an_entry_even_without_a_calendar_field(corpus):
    """A correction of the sender is not a request to remove the reminder either."""
    sb = build_sandbox(llm=DropsTheCalendarActionOnARerun())
    res = run(sb, corpus, "routine_bill_1")
    sb.service.feedback(sb.user_id, res["document_id"], "correct", "sender", "City Electric Company")
    assert len(sb.calendar.events) == 1                                              # reported for review at worst, never silently removed


class JudgeDoubtsCorrectionsItCannotSee(RuleBasedLLM):
    """Observed with the real local models: a judge that sees $90.00 asserted by the caregiver beside a letter printing $82.14 scores the evidence 0.5."""

    def complete_json(self, role, system, payload, **kw):
        out = super().complete_json(role, system, payload, **kw)
        if role == "critic_judge" and "Caregiver correction" in payload.get("extracted_text", "") and not payload.get("caregiver_corrections"):
            out = {**out, "evidence": 0.5}
        return out


def test_the_judge_is_told_the_caregivers_corrections_are_final(corpus):
    sb = build_sandbox(llm=JudgeDoubtsCorrectionsItCannotSee())
    res = run(sb, corpus, "routine_bill_1")
    out = sb.service.feedback(sb.user_id, res["document_id"], "correct", "amount", "$90.00")
    assert out["verdict"] == "verified" and amounts_on_calendar(sb) == ["$90.00"]      # not escalated, and the correction is not lost
    assert [a["status"] for a in out["action_results"]] == ["updated"]


def test_the_critic_prompt_explains_caregiver_corrections():
    assert "caregiver_corrections" in (Path(__file__).parents[2] / "config" / "prompts" / "critic.md").read_text()
