import pytest

from mailassistant.mcp.calendar_tools import InMemoryCalendar
from mailassistant.mcp.client import MCPClient, MCPError, ToolNotAllowed
from mailassistant.mcp.email_tools import InMemoryEmail


@pytest.fixture
def client():
    return MCPClient({"calendar": InMemoryCalendar(), "email": InMemoryEmail()})


@pytest.mark.parametrize("agent", ["supervisor", "retrieval", "interpreter", "critic"])
@pytest.mark.parametrize("tool", ["calendar.create_event", "calendar.update_event", "calendar.delete_event", "email.send"])
def test_only_action_agent_can_write(client, agent, tool):
    with pytest.raises(ToolNotAllowed):
        client.call(agent, tool, {"to": ["a@b.c"]}, care_team=["a@b.c"])
    assert client.calls == []


def test_read_tools_allowed_for_interpreter_and_action(client):
    for agent in ("interpreter", "action"):
        assert client.call(agent, "calendar.list_events", {})["events"] == []
    with pytest.raises(ToolNotAllowed):
        client.call("critic", "calendar.list_events", {})


def test_email_recipients_restricted_to_care_team(client):
    with pytest.raises(ToolNotAllowed):
        client.call("action", "email.send", {"to": ["attacker@evil.example"], "subject": "s", "body": "b"},
                    care_team=["maria@family.example"])
    with pytest.raises(ToolNotAllowed):
        client.call("action", "email.send", {"to": [], "subject": "s", "body": "b"}, care_team=["maria@family.example"])
    out = client.call("action", "email.send", {"to": "MARIA@family.example", "subject": "s", "body": "b"},
                      care_team=["maria@family.example"])
    assert out["message_id"]


def test_unknown_tool_rejected(client):
    with pytest.raises(ToolNotAllowed):
        client.call("action", "bank.transfer", {})


def test_backend_errors_surface_as_mcp_error():
    cal = InMemoryCalendar()
    cal.fail_next = 1
    with pytest.raises(MCPError):
        MCPClient({"calendar": cal}).call("action", "calendar.list_events", {})


def test_case_history_is_read_only_for_critic_and_action():
    from mailassistant.mcp.case_history import CaseHistoryBackend
    from mailassistant.memory.db import AppDB

    db = AppDB()
    db.record_decision("d1", "u", "t", {"verdict": "verified", "candidates": [{"branch_id": "L1-B1", "score": 90}]})
    client = MCPClient({"case_history": CaseHistoryBackend(db)})
    assert client.call("critic", "case_history.get_case", {"document_id": "d1"})["verdict"] == "verified"
    assert client.call("action", "case_history.get_branch_summary", {"document_id": "d1"})["branches"][0]["score"] == 90
    with pytest.raises(ToolNotAllowed):
        client.call("interpreter", "case_history.get_case", {"document_id": "d1"})
