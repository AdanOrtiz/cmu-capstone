import base64

import pytest
from fastapi.testclient import TestClient

from conftest import APPT
from mailassistant.api.main import create_app
from mailassistant.evalkit import build_sandbox


@pytest.fixture
def client_and_sb():
    sb = build_sandbox()
    return TestClient(create_app(sb.service, allow_text_uploads=True)), sb


def post_mail(client, user="demo-user", name="letter.txt", body=APPT, **extra):
    return client.post("/mail", data={"user_id": user, **extra}, files={"image": (name, body.encode())})


def test_health(client_and_sb):
    assert client_and_sb[0].get("/health").json() == {"status": "ok"}


def test_mail_endpoint_returns_plain_language_response(client_and_sb):
    client, sb = client_and_sb
    r = post_mail(client)
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "verified" and "calendar" in body["voice_response"]
    assert len(sb.calendar.events) == 1


def test_feedback_endpoint_roundtrip(client_and_sb):
    client, sb = client_and_sb
    doc = post_mail(client).json()["document_id"]
    r = client.post("/feedback", json={"user_id": "demo-user", "document_id": doc, "kind": "correct",
                                       "field": "time", "value": "11:15"})
    assert r.status_code == 200 and r.json()["status"] == "corrected"
    assert list(sb.calendar.events.values())[0]["time"] == "11:15"
    assert client.post("/feedback", json={"user_id": "demo-user", "document_id": "nope", "kind": "delete"}).status_code == 404
    assert client.post("/feedback", json={"user_id": "demo-user", "document_id": doc, "kind": "correct"}).status_code == 422


def test_voice_endpoint_transcribes_and_speaks(client_and_sb):
    client, _ = client_and_sb
    r = client.post("/voice", data={"user_id": "demo-user"},
                    files={"image": ("l.txt", APPT.encode()), "audio": ("q.wav", b"What is this letter?")})
    body = r.json()
    assert r.status_code == 200 and body["question"] == "What is this letter?"
    assert base64.b64decode(body["audio_base64"]).decode() == body["voice_response"]


def test_rejects_bad_user_id_and_file_type(client_and_sb):
    client, _ = client_and_sb
    assert post_mail(client, user="../etc").status_code == 422
    assert post_mail(client, name="x.exe").status_code == 415


def test_text_uploads_disabled_by_default():
    sb = build_sandbox()
    client = TestClient(create_app(sb.service))
    assert post_mail(client).status_code == 415


def test_api_key_enforced_when_configured(client_and_sb, monkeypatch):
    client, _ = client_and_sb
    monkeypatch.setenv("MAILASSISTANT_API_KEY", "secret")
    assert post_mail(client).status_code == 401
    r = client.post("/mail", data={"user_id": "demo-user"}, files={"image": ("l.txt", APPT.encode())},
                    headers={"X-API-Key": "secret"})
    assert r.status_code == 200
