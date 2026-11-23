import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import APPT
from mailassistant.api.main import create_app
from mailassistant.deps import build_deps
from mailassistant.evalkit import CARE_TEAM, build_sandbox
from mailassistant.config import Cfg
from mailassistant.memory.chroma_store import ChromaStore, HashEmbedder
from mailassistant.service import MailService

USER = "demo-user"


@pytest.fixture
def env():
    sb = build_sandbox()
    return TestClient(create_app(sb.service, allow_text_uploads=True)), sb


def mail(client, body=APPT, user=USER):
    return client.post("/mail", data={"user_id": user}, files={"image": ("letter.txt", body.encode())}).json()


def test_pages_are_served_with_strict_csp(env):
    client, _ = env
    for path, marker in (("/", "Physical Mail Assistant"), ("/elder", "Mail Helper"), ("/care", "Care team")):
        r = client.get(path)
        assert r.status_code == 200 and marker in r.text
        csp = r.headers["content-security-policy"]
        assert "script-src 'self'" in csp and "unsafe-inline" not in csp
    assert client.get("/static/common.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_pages_contain_no_inline_script_or_style():
    web = Path(__file__).resolve().parents[2] / "src" / "mailassistant" / "web"
    for html in web.glob("*.html"):
        text = html.read_text()
        assert not re.search(r"<script(?![^>]*\bsrc=)", text) and " style=" not in text and "<style" not in text


def test_js_never_uses_innerhtml_for_untrusted_text():
    web = Path(__file__).resolve().parents[2] / "src" / "mailassistant" / "web"
    for js in web.glob("*.js"):
        assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", js.read_text()), js.name


@pytest.mark.double("asserts the backend is the offline double")
def test_config_and_samples(env):
    client, _ = env
    cfg = client.get("/api/config").json()
    assert cfg["demo_mode"] and cfg["default_user"] == USER and cfg["llm"] == "offline"
    assert cfg["llm_base_url"] is None
    samples = client.get("/api/samples").json()["samples"]
    assert len(samples) >= 40 and {"id", "title", "group"} <= set(samples[0])
    r = client.post("/api/samples/routine_bill_1/process", json={"user_id": USER})
    assert r.status_code == 200 and r.json()["verdict"] == "verified"
    assert client.post("/api/samples/../../etc/passwd/process", json={"user_id": USER}).status_code in (404, 405)
    assert client.post("/api/samples/nope/process", json={"user_id": USER}).status_code == 404


def test_samples_unavailable_outside_demo_mode():
    sb = build_sandbox()
    client = TestClient(create_app(sb.service, allow_text_uploads=False))
    assert client.get("/api/samples").json() == {"samples": []}
    assert client.post("/api/samples/routine_bill_1/process", json={"user_id": USER}).status_code == 404


@pytest.mark.double("the double emails the care team after a routine appointment")
def test_calendar_and_emails_endpoints_reflect_actions(env):
    client, sb = env
    res = mail(client)
    events = client.get("/api/calendar").json()["events"]
    assert [(e["date"], e["time"]) for e in events] == [("2026-03-17", "10:30")]
    assert events[0]["metadata"]["document_id"] == res["document_id"]
    emails = client.get("/api/emails").json()["emails"]
    assert emails[0]["to"] == [CARE_TEAM[0]["email"]] and emails[0]["metadata"]["document_id"] == res["document_id"]
    assert emails[0]["metadata"]["kind"] == "update" and emails[0]["ts"]


@pytest.mark.double("the double escalates the ambiguous Medicare letter; real models verify it")
def test_documents_list_and_status(env, corpus):
    client, sb = env
    ok = mail(client)
    esc = client.post("/api/samples/ambig_medicare_official_1/process", json={"user_id": USER}).json()
    docs = {d["document_id"]: d for d in client.get("/api/documents", params={"user_id": USER}).json()["documents"]}
    assert docs[ok["document_id"]]["status"] == "handled" and docs[ok["document_id"]]["calendar_added"]
    assert docs[esc["document_id"]]["status"] == "needs_review" and docs[esc["document_id"]]["escalated"]
    assert docs[ok["document_id"]]["sender"] == "Riverside Family Clinic"
    emails = client.get("/api/emails").json()["emails"]
    assert any(m["metadata"]["kind"] == "escalation" and m["metadata"]["document_id"] == esc["document_id"] for m in emails)


@pytest.mark.double("asserts exactly nine ToT candidates")
def test_document_detail_has_everything_the_care_team_needs(env):
    client, _ = env
    esc = client.post("/api/samples/ambig_medicare_official_1/process", json={"user_id": USER}).json()
    d = client.get(f"/api/documents/{esc['document_id']}", params={"user_id": USER}).json()
    assert d["status"] == "needs_review" and "not sure" in d["voice_response"].lower()
    assert "Medicare" in d["extracted_text"] and d["has_image"] and d["image_kind"] == "text"
    assert len(d["candidates"]) == 9 and d["reasons"] and [t["node"] for t in d["trace"]][0] == "supervisor_intake"
    assert {"branch_id", "score", "subscores", "evidence"} <= set(d["candidates"][0])


def test_confirm_resolves_review_and_scam_marks_it(env):
    client, _ = env
    esc = client.post("/api/samples/ambig_medicare_official_1/process", json={"user_id": USER}).json()
    r = client.post("/feedback", json={"user_id": USER, "document_id": esc["document_id"], "kind": "confirm"})
    assert r.status_code == 200
    doc = client.get("/api/documents", params={"user_id": USER}).json()["documents"][0]
    assert doc["status"] == "handled" and doc["verdict"] == "verified"
    client.post("/feedback", json={"user_id": USER, "document_id": esc["document_id"], "kind": "scam"})
    assert client.get("/api/documents", params={"user_id": USER}).json()["documents"][0]["status"] == "scam"


def test_delete_and_scam_remove_the_calendar_event(env):
    client, _ = env
    a = mail(client)
    assert len(client.get("/api/calendar").json()["events"]) == 1
    client.post("/feedback", json={"user_id": USER, "document_id": a["document_id"], "kind": "delete"})
    assert client.get("/api/calendar").json()["events"] == []
    assert client.get("/api/documents", params={"user_id": USER}).json()["documents"] == []
    b = mail(client)
    client.post("/feedback", json={"user_id": USER, "document_id": b["document_id"], "kind": "scam"})
    assert client.get("/api/calendar").json()["events"] == []


def test_correction_shows_updated_event(env):
    client, _ = env
    a = mail(client)
    client.post("/feedback", json={"user_id": USER, "document_id": a["document_id"], "kind": "correct", "field": "date", "value": "2026-03-24"})
    events = client.get("/api/calendar").json()["events"]
    assert len(events) == 1 and events[0]["date"] == "2026-03-24"
    d = client.get(f"/api/documents/{a['document_id']}", params={"user_id": USER}).json()
    assert d["revisions"] == 2 and d["feedback"][0]["kind"] == "correct"


def test_documents_are_scoped_to_their_owner(env):
    client, _ = env
    a = mail(client)
    assert client.get("/api/documents", params={"user_id": "other"}).json()["documents"] == []
    assert client.get(f"/api/documents/{a['document_id']}", params={"user_id": "other"}).status_code == 404
    assert client.get(f"/api/documents/{a['document_id']}/image", params={"user_id": "other"}).status_code == 404
    assert client.get("/api/documents", params={"user_id": "../x"}).status_code == 422


def test_image_endpoint_is_locked_down(env):
    client, _ = env
    a = mail(client)
    r = client.get(f"/api/documents/{a['document_id']}/image", params={"user_id": USER})
    assert r.status_code == 200 and "Dr. Lee" in r.text
    assert r.headers["x-content-type-options"] == "nosniff" and "sandbox" in r.headers["content-security-policy"]
    assert r.headers["content-type"].startswith("text/plain")


def test_api_key_protects_data_endpoints(env, monkeypatch):
    client, _ = env
    monkeypatch.setenv("MAILASSISTANT_API_KEY", "secret")
    for path in ("/api/calendar", "/api/emails", "/api/samples"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/api/documents", params={"user_id": USER}).status_code == 401
    assert client.get("/api/config").json()["api_key_required"] is True
    assert client.get("/elder").status_code == 200  # static shell has no data


def test_sandbox_calendar_and_email_persist_across_restarts(tmp_path):
    from mailassistant.mcp.client import MCPClient
    from mailassistant.mcp.calendar_tools import PersistentCalendar
    from mailassistant.mcp.email_tools import PersistentEmail
    from mailassistant.memory.db import AppDB

    db_path = tmp_path / "app.sqlite"
    db = AppDB(db_path)
    cal, mailer = PersistentCalendar(db), PersistentEmail(db)
    client = MCPClient({"calendar": cal, "email": mailer})
    eid = client.call("action", "calendar.create_event", {"title": "t", "date": "2026-01-02"})["event_id"]
    client.call("action", "email.send", {"to": ["a@b.c"], "subject": "s", "body": "b"}, care_team=["a@b.c"])
    cal2, mail2 = PersistentCalendar(AppDB(db_path)), PersistentEmail(AppDB(db_path))
    assert eid in cal2.events and mail2.list_all_messages()[0]["subject"] == "s"
    assert cal2.call_tool("create_event", {"title": "u", "date": "2026-01-03"})["event_id"] != eid
    client2 = MCPClient({"calendar": cal2})
    client2.call("action", "calendar.delete_event", {"event_id": eid})
    assert eid not in PersistentCalendar(AppDB(db_path)).events


@pytest.mark.double("the double emails the care team after a routine appointment")
def test_emails_deep_link_to_the_care_view_when_public_url_set(env, monkeypatch):
    client, _ = env
    monkeypatch.setenv("MAILASSISTANT_PUBLIC_URL", "http://care.example:8000/")
    res = mail(client)
    body = client.get("/api/emails").json()["emails"][0]["body"]
    assert f"http://care.example:8000/care#letter-{res['document_id']}" in body
    assert "/images/" not in body


def test_js_never_passes_arrays_straight_to_append():
    """append([...]) stringifies elements ("[object HTMLElement]"); lists must go through h() or be spread."""
    web = Path(__file__).resolve().parents[2] / "src" / "mailassistant" / "web"
    for js in web.glob("*.js"):
        for m in re.finditer(r"\.append\(\s*[^()]*\?\s*[^():]*\.map\(", js.read_text()):
            raise AssertionError(f"{js.name}: append() of a mapped array near {m.group(0)[:60]!r}")
