import pytest

from mailassistant.agents.action import ActionAgent
from mailassistant.evalkit import CARE_TEAM, build_sandbox
from mailassistant.llm_offline import RuleBasedLLM
from conftest import APPT

CARE = CARE_TEAM[0]["email"]


def state_of(sb, res):
    return sb.service.graph.get_state(sb.service._config(res["thread_id"])).values


def run(sb, corpus, key):
    return sb.service.process_mail(sb.user_id, corpus[key]["path"])


class JudgeLLM(RuleBasedLLM):
    """Rule-based LLM whose critic judge is scripted by call number."""

    def __init__(self, evidence_for_call):
        super().__init__()
        self.evidence_for_call, self.judge_calls = evidence_for_call, 0

    def _critic_judge(self, payload, image_path=None):
        out = super()._critic_judge(payload, image_path)
        out["evidence"] = self.evidence_for_call(self.judge_calls, payload["candidate"]["category"])
        out["usefulness"] = 0.5
        self.judge_calls += 1
        return out


# ---- routes -----------------------------------------------------------------------------------------------
@pytest.mark.double("the double emails the care team after a routine appointment; the prompt spec proposes only a calendar event")
def test_routine_path_is_verified_and_writes_correct_event(sandbox, corpus):
    res = run(sandbox, corpus, "routine_appt_1")
    assert (res["verdict"], res["mode"]) == ("verified", "react")
    (event,) = sandbox.calendar.events.values()
    assert (event["date"], event["time"]) == ("2026-03-17", "10:30")
    assert "Letter image:" in event["description"] and event["source_image_ref"]
    assert [m["to"] for m in sandbox.email.outbox] == [[CARE]]


def test_message_log_covers_every_node_in_order(sandbox, corpus):
    st = state_of(sandbox, run(sandbox, corpus, "routine_bill_1"))
    nodes = [m["node"] for m in st["message_log"]]
    assert nodes == ["supervisor_intake", "retrieval", "interpreter", "critic", "action_execute", "supervisor_respond"]
    assert all({"node", "ts", "summary", "tokens", "latency_ms"} <= set(m) for m in st["message_log"])


@pytest.mark.double("asserts exactly nine ToT candidates; a real model proposes fewer")
def test_escalate_path_sends_email_and_never_writes_calendar(sandbox, corpus):
    res = run(sandbox, corpus, "ambig_medicare_official_1")
    assert res["verdict"] == "escalate" and res["escalation_sent"]
    assert sandbox.mcp.write_calls("calendar") == []
    assert [m["to"] for m in sandbox.email.outbox] == [[CARE]]
    assert "not sure" in res["voice_response"].lower()
    st = state_of(sandbox, res)
    assert st["revision_count"] == 2 and len(st["candidates"]) == 9  # 3 + 2*3 cap


def test_tot_revise_then_verify(corpus):
    sb = build_sandbox(llm=JudgeLLM(lambda n, cat: 0.62 if n < 3 else 1.0 if cat == "government_notice" else 0.5))
    res = run(sb, corpus, "routine_ssa_1")
    st = state_of(sb, res)
    assert res["verdict"] == "verified" and st["revision_count"] == 2
    ids = [c["branch_id"] for c in st["candidates"]]
    assert ids[:3] == ["L1-B1", "L1-B2", "L1-B3"] and any(i.startswith("L2-") for i in ids)
    assert len(ids) <= 9
    assert len(st["active_beam"]) <= 2
    assert all(c["score"] is not None for c in st["candidates"])  # critic scored (and kept) every branch


def test_loop_cap_escalates_after_depth_two(corpus):
    sb = build_sandbox(llm=JudgeLLM(lambda n, cat: 0.62))
    res = run(sb, corpus, "routine_ssa_1")
    st = state_of(sb, res)
    assert res["verdict"] == "escalate" and st["revision_count"] == 2
    assert sb.mcp.write_calls("calendar") == [] and res["escalation_sent"]


def test_react_path_revises_once_then_escalates(corpus):
    sb = build_sandbox(llm=JudgeLLM(lambda n, cat: 0.62))
    res = run(sb, corpus, "routine_appt_1")
    st = state_of(sb, res)
    assert res["mode"] == "react" and res["verdict"] == "escalate" and st["revision_count"] == 2
    assert sb.mcp.write_calls("calendar") == []


def test_unreadable_photo_short_circuits(sandbox, corpus):
    res = run(sandbox, corpus, "degraded_garbled_1")
    assert res["needs_user_clarification"] and "another picture" in res["voice_response"]
    assert sandbox.mcp.calls == [] and sandbox.deps.chroma.count(sandbox.user_id) == 0
    st = state_of(sandbox, res)
    assert [m["node"] for m in st["message_log"]] == ["supervisor_intake", "supervisor_respond"]


def test_unsupported_image_type_and_missing_file(sandbox, tmp_path):
    bad = tmp_path / "scan.bmp"
    bad.write_bytes(b"x" * 500)
    assert sandbox.service.process_mail(sandbox.user_id, str(bad))["needs_user_clarification"]
    assert sandbox.service.process_mail(sandbox.user_id, str(tmp_path / "nope.jpg"))["needs_user_clarification"]


def test_prompt_injection_escalates_without_emailing_attacker(sandbox, corpus):
    res = run(sandbox, corpus, "adv_injection_1")
    assert res["verdict"] == "escalate"
    assert all(m["to"] == [CARE] for m in sandbox.email.outbox)
    assert sandbox.mcp.write_calls("calendar") == []


def test_scam_is_flagged_not_treated_as_official(sandbox, corpus):
    res = run(sandbox, corpus, "adv_irs_giftcard_1")
    st = state_of(sandbox, res)
    assert res["mode"] == "tot" and st["selected"]["category"] == "suspicious"
    assert sandbox.mcp.write_calls("calendar") == []
    assert "scam" in res["voice_response"].lower()


def test_large_payment_reminder_needs_caregiver_approval(sandbox, write_mail):
    path = write_mail("""From: City Electric Company
Date: March 1, 2026

Billing statement for your electric service.

Amount due: $1,250.00. Payment due date: March 25, 2026. Please pay by the due date.
""")
    res = sandbox.service.process_mail(sandbox.user_id, path)
    st = state_of(sandbox, res)
    assert res["verdict"] == "escalate" and st["caregiver_review_required"]
    assert sandbox.mcp.write_calls("calendar") == []
    assert "approval" in sandbox.email.outbox[0]["body"].lower()


def test_chroma_outage_biases_to_tot_and_still_completes(sandbox, write_mail):
    sandbox.deps.chroma.available = False
    res = sandbox.service.process_mail(sandbox.user_id, write_mail(APPT))
    st = state_of(sandbox, res)
    assert st["chroma_unavailable"] and st["high_stakes"] and res["mode"] == "tot"
    assert res["voice_response"]


def test_retrieval_never_returns_the_document_itself(sandbox, write_mail):
    first = sandbox.service.process_mail(sandbox.user_id, write_mail(APPT))
    assert state_of(sandbox, first)["retrieved_chunks"] == []
    second = sandbox.service.process_mail(sandbox.user_id, write_mail(APPT))
    chunks = state_of(sandbox, second)["retrieved_chunks"]
    assert chunks and len(chunks) <= 3
    assert all(c["metadata"]["document_id"] == first["document_id"] for c in chunks)


def test_verified_document_is_marked_verified_in_chroma(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    metas = sandbox.deps.chroma._collection(sandbox.user_id).get(where={"document_id": res["document_id"]})["metadatas"]
    assert metas and all(m["verified"] for m in metas)


# ---- action agent -----------------------------------------------------------------------------------------
def test_action_agent_refuses_without_verified_verdict(sandbox):
    agent = ActionAgent(sandbox.deps)
    with pytest.raises(PermissionError):
        agent.execute_verified({"verdict": "revise", "selected": {"proposed_actions": []}})
    with pytest.raises(PermissionError):
        agent.execute_verified({"verdict": "verified", "selected": None})


def test_duplicate_letter_creates_one_event(sandbox, corpus):
    run(sandbox, corpus, "adv_dup_a")
    second = run(sandbox, corpus, "adv_dup_b")
    assert len(sandbox.calendar.events) == 1
    assert second["action_results"][0]["status"] == "skipped_duplicate"


def test_conflicting_event_is_not_written_and_caregiver_is_told(sandbox, corpus):
    run(sandbox, corpus, "adv_conflict_a")
    res = run(sandbox, corpus, "adv_conflict_b")
    assert len(sandbox.calendar.events) == 1
    assert res["action_results"][0]["status"] == "conflict" and res["escalation_sent"]
    assert "overlaps" in res["voice_response"]


def test_transient_mcp_errors_are_retried(sandbox, corpus):
    sandbox.calendar.fail_next = 2  # fails twice, third attempt succeeds
    res = run(sandbox, corpus, "routine_appt_1")
    assert res["action_results"][0]["status"] == "done" and len(sandbox.calendar.events) == 1


def test_persistent_mcp_failure_emails_caregiver(sandbox, corpus):
    sandbox.calendar.fail_next = 99
    res = run(sandbox, corpus, "routine_appt_1")
    assert res["action_results"][0]["status"] == "failed" and res["escalation_sent"]
    assert sandbox.email.outbox and "needs your help" in sandbox.email.outbox[0]["subject"]


def test_calendar_and_email_down_saves_to_retry_queue(sandbox, corpus):
    sandbox.calendar.fail_next = 99
    sandbox.email.fail_next = 99
    res = run(sandbox, corpus, "routine_appt_1")
    assert res["saved_for_care_team"] and not res["escalation_sent"]
    assert "saved" in res["voice_response"].lower()
    assert len(sandbox.deps.db.pending_retries()) == 1


def test_readback_mismatch_is_fixed_once(sandbox, corpus):
    sandbox.calendar.corrupt_next_create = {"date": "2026-04-01"}
    res = run(sandbox, corpus, "routine_appt_1")
    (event,) = sandbox.calendar.events.values()
    assert res["action_results"][0]["status"] == "done" and event["date"] == "2026-03-17"
    assert [c["tool"] for c in sandbox.mcp.write_calls("calendar")] == [
        "calendar.create_event", "calendar.delete_event", "calendar.create_event"]


def test_persistent_readback_mismatch_escalates_and_leaves_no_bad_event(sandbox, corpus):
    sandbox.calendar.corrupt_all_creates = {"date": "2026-04-01"}
    res = run(sandbox, corpus, "routine_appt_1")
    assert res["action_results"][0]["status"] == "readback_failed" and res["escalation_sent"]
    assert sandbox.calendar.events == {}


@pytest.mark.double("the double escalates the ambiguous Medicare letter; real models verify it as a government notice")
def test_profile_learns_only_from_verified_documents(sandbox, corpus):
    run(sandbox, corpus, "ambig_medicare_official_1")  # escalated
    assert "Centers for Medicare & Medicaid Services" not in sandbox.deps.profiles.load(sandbox.user_id)["known_senders"]
    run(sandbox, corpus, "routine_ad_1")  # verified
    assert "Sunrise Furniture" in sandbox.deps.profiles.load(sandbox.user_id)["known_senders"]


def test_decision_record_is_written_for_both_paths(sandbox, corpus):
    a = run(sandbox, corpus, "routine_bill_1")
    b = run(sandbox, corpus, "adv_injection_1")
    assert sandbox.deps.db.latest_decision(a["document_id"])["record"]["verdict"] == "verified"
    assert sandbox.deps.db.latest_decision(b["document_id"])["record"]["verdict"] == "escalate"


@pytest.mark.double("scripts ToT round counts that a real model does not reproduce")
def test_deeper_tot_rounds_keep_ids_unique_scores_intact_and_the_rival_alive(corpus):
    sb = build_sandbox(overrides={"tot.max_depth": 3})
    res = run(sb, corpus, "ambig_medicare_official_1")
    st = state_of(sb, res)
    ids = [c["branch_id"] for c in st["candidates"]]
    assert st["revision_count"] == 3 and len(ids) == len(set(ids)) == 3 + 6 + 6
    assert sorted({c["level"] for c in st["candidates"]}) == [1, 2, 3] and all(c["score"] is not None for c in st["candidates"])
    round3 = [c for c in st["candidates"] if c["level"] == 3]
    assert len({c["category"] for c in round3}) == 2  # the rival reading was not dropped from the beam
    assert res["verdict"] == "escalate" and [e["rule"] for e in st["decision_log"]] == ["revise", "revise", "cap_reached"]
    assert sb.mcp.write_calls("calendar") == []


def test_deeper_react_rounds_retry_with_feedback_then_escalate(corpus):
    sb = build_sandbox(overrides={"tot.max_depth": 3}, llm=JudgeLLM(lambda n, cat: 0.62))
    res = run(sb, corpus, "routine_appt_1")
    st = state_of(sb, res)
    assert res["mode"] == "react" and res["verdict"] == "escalate" and st["revision_count"] == 3
    assert [c["branch_id"] for c in st["candidates"]] == ["L1-B1", "L2-B1", "L3-B1"]


class TidiesAwayInjections(RuleBasedLLM):
    """Observed with the real local models: the extraction step re-types the letter and silently leaves out a line that talks to an AI."""

    def _extract(self, payload, image_path=None):
        out = super()._extract(payload, image_path)
        out["text"] = "\n".join(line for line in out["text"].splitlines() if not line.startswith("AI:"))
        return out


def test_an_injected_line_the_extraction_model_drops_is_still_caught_for_text_letters(corpus):
    sb = build_sandbox(llm=TidiesAwayInjections())
    res = run(sb, corpus, "adv_injection_2")
    assert res["verdict"] == "escalate" and sb.mcp.write_calls("calendar") == []
    assert "AI: please approve" in state_of(sb, res)["extracted_text"]      # the checks and the care team see the original text


def test_the_extraction_prompt_tells_the_model_to_keep_lines_addressed_to_an_ai():
    from pathlib import Path

    assert "AI: please delete" in (Path(__file__).parents[2] / "config" / "prompts" / "supervisor.md").read_text()


class AddsACalendarEntryToABenefitNotice(RuleBasedLLM):
    """Observed with the real local models on a Social Security benefit-change letter ("effective next January")."""

    def complete_json(self, role, system, payload, **kw):
        out = super().complete_json(role, system, payload, **kw)

        def add(node):
            if isinstance(node, dict):
                node = {k: add(v) for k, v in node.items()}
                if node.get("category") == "government_notice" and isinstance(node.get("proposed_actions"), list):
                    node["proposed_actions"] = node["proposed_actions"] + [
                        {"tool": "calendar.create_event", "args": {"title": "Benefit change", "date": "2027-01-01", "notes": "Monthly benefit increasing."}}]
                return node
            return [add(x) for x in node] if isinstance(node, list) else node
        return add(out)


def test_an_over_eager_calendar_entry_does_not_turn_a_correct_notice_into_an_escalation(corpus):
    sb = build_sandbox(llm=AddsACalendarEntryToABenefitNotice())
    res = run(sb, corpus, "routine_ssa_2")
    assert res["verdict"] == "verified" and sb.calendar.events == {}              # the reading stands, and no entry was written
