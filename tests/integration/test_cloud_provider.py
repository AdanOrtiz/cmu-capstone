"""A whole run on the cloud provider, against a mock of Google's OpenAI-compatible endpoint.

The mock answers each call with the rule-based double's reply for that task, so the graph, critic and actions behave as
in the other integration tests; what is under test is the cloud request path and what the engineering view reveals."""
import json
import re

import httpx
from fastapi.testclient import TestClient

from mailassistant.api.main import create_app
from mailassistant.config import Cfg
from mailassistant.evalkit import build_sandbox
from mailassistant.llm import OpenAICompatLLM, resolve_provider
from mailassistant.llm_offline import RuleBasedLLM

KEY = "integration-secret-9876"
OVERRIDES = {"llm.provider": "cloud", "llm.providers.cloud.api_key": KEY}


def fake_gemini(log):
    double = RuleBasedLLM()

    def handler(req):
        path = req.url.path
        if req.method == "GET":
            ids = ["models/gemini-3.1-flash-lite", "models/gemini-3.5-flash-lite"]
            return httpx.Response(200, json={"data": [{"id": i} for i in ids]})
        assert req.headers["authorization"] == "Bearer " + KEY and path == "/v1beta/openai/chat/completions"
        body = json.loads(req.content)
        user = body["messages"][-1]["content"]  # a ping has only the user message
        text = user if isinstance(user, str) else next(p["text"] for p in user if p["type"] == "text")
        role = re.search(r"Task: (\w+)", text).group(1) if "Task: " in text else "ping"
        log.append({"role": role, "model": body["model"], "temperature": "temperature" in body, "schema": "response_format" in body})
        if role == "ping":
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}], "usage": {"completion_tokens": 1}})
        payload = json.loads(text.split("Context (JSON):\n", 1)[1])
        fenced = re.search(r"<untrusted_mail_text>\n(.*?)\n</untrusted_mail_text>", text, re.S)
        if fenced:
            payload["extracted_text"] = fenced.group(1)
        out = double.complete_json(role, body["messages"][0]["content"], payload)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(out)}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 20}})

    return handler


def cloud_sandbox(log):
    llm = OpenAICompatLLM.from_provider(resolve_provider(Cfg.load(overrides=OVERRIDES), environ={}))
    llm.http = httpx.Client(transport=httpx.MockTransport(fake_gemini(log)))
    return build_sandbox(overrides=OVERRIDES, llm=llm)


def test_a_letter_runs_end_to_end_on_the_requested_gemini_models(corpus):
    log = []
    sb = cloud_sandbox(log)
    res = sb.service.process_mail(sb.user_id, corpus["routine_appt_1"]["path"])
    assert res["verdict"] == "verified" and len(sb.calendar.events) == 1 and sb.email.outbox
    models_by_role = {}
    for c in log:
        models_by_role.setdefault(c["role"], set()).add(c["model"])
    assert models_by_role == {"extract": {"gemini-3.1-flash-lite"}, "interpret_react": {"gemini-3.1-flash-lite"},
                              "critic_judge": {"gemini-3.5-flash-lite"}, "respond": {"gemini-3.1-flash-lite"}}
    assert not any(c["temperature"] for c in log) and all(c["schema"] for c in log)


def test_a_question_and_the_deep_path_also_work_on_the_cloud_provider(corpus):
    log = []
    sb = cloud_sandbox(log)
    deep = sb.service.process_mail(sb.user_id, corpus["adv_irs_giftcard_1"]["path"])
    assert deep["mode"] == "tot" and deep["verdict"] in ("verified", "escalate")
    sb.service.process_mail(sb.user_id, corpus["routine_bill_1"]["path"])
    sb.service.ask(sb.user_id, "What bills are due?")
    roles = {c["role"] for c in log}
    assert {"interpret_tot_l1", "critic_judge", "answer"} <= roles
    assert {c["model"] for c in log if c["role"].startswith("interpret")} == {"gemini-3.1-flash-lite"}


def test_engineering_view_shows_the_provider_and_never_the_key(corpus):
    log = []
    sb = cloud_sandbox(log)
    sb.service.process_mail(sb.user_id, corpus["routine_appt_1"]["path"])
    client = TestClient(create_app(sb.service, allow_text_uploads=True))

    cfg = client.get("/api/ops/config").json()
    assert cfg["llm_active"]["provider"] == "cloud" and cfg["llm_active"]["remote"] is True and cfg["llm_active"]["api_key_set"] is True
    assert cfg["llm_active"]["models"]["strong-model-b"] == "gemini-3.5-flash-lite" and cfg["llm_active"]["send_temperature"] is False
    assert cfg["settings"]["llm"]["providers"]["cloud"]["api_key"] == "(set)"

    health = client.get("/api/ops/health").json()
    assert health["llm"]["provider"] == "cloud" and health["llm"]["remote"] is True and health["llm"]["reachable"] is True
    assert health["llm"]["loaded"] is None  # no LM Studio probe against a remote host
    assert {m["alias"]: m["served"] for m in health["models"]} == {"fast-model": True, "strong-model": True, "strong-model-b": True}
    assert health["limits"]["max_tokens"] == 8192 and health["limits"]["llm_timeout_s"] == 120

    ping = client.post("/api/ops/ping", json={}).json()
    assert {r["model"] for r in ping["results"]} == {"gemini-3.1-flash-lite", "gemini-3.5-flash-lite"} and all(r["ok"] for r in ping["results"])
    assert "rate limit" in ping["note"]

    web = client.get("/api/config").json()
    assert web["llm_provider"] == "cloud" and web["llm_remote"] is True
    everything = json.dumps([cfg, health, ping, web]) + json.dumps([client.get("/api/ops/runs").json(), client.get("/api/ops/summary").json()])
    assert KEY not in everything


def test_local_provider_is_described_as_on_device(sandbox):
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    web = client.get("/api/config").json()
    assert web["llm_remote"] is False
    assert client.get("/api/ops/config").json()["llm_active"]["remote"] is False
