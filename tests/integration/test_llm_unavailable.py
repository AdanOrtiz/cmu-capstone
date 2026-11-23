import httpx

from mailassistant.evalkit import build_sandbox
from mailassistant.llm import OpenAICompatLLM

from conftest import APPT


def dead_llm():
    llm = OpenAICompatLLM(base_url="http://model.test/v1")

    def refuse(req):
        raise httpx.ConnectError("connection refused")

    llm.http = httpx.Client(transport=httpx.MockTransport(refuse))
    return llm


def test_model_server_down_gives_an_honest_message_and_does_nothing(write_mail):
    sb = build_sandbox(llm=dead_llm())
    res = sb.service.process_mail(sb.user_id, write_mail(APPT))
    assert res["needs_user_clarification"] and "trouble" in res["voice_response"].lower()
    assert "picture" not in res["voice_response"].lower()  # not blamed on the photo
    assert sb.calendar.events == {} and sb.email.outbox == [] and sb.mcp.calls == []


def test_model_dying_mid_run_escalates_to_the_care_team(write_mail):
    from mailassistant.llm_offline import RuleBasedLLM
    from mailassistant.llm import LLMUnavailable

    class DiesAfterIntake(RuleBasedLLM):
        def complete_json(self, role, *a, **kw):
            if role not in ("extract", "respond", "summarize"):
                raise LLMUnavailable("down")
            return super().complete_json(role, *a, **kw)

    sb = build_sandbox(llm=DiesAfterIntake())
    res = sb.service.process_mail(sb.user_id, write_mail(APPT))
    assert res["verdict"] == "escalate" and res["escalation_sent"]
    assert sb.calendar.events == {}  # nothing is written without a verified interpretation
