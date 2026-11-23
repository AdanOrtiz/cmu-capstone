"""Local and cloud (Google Gemini) providers: selection from settings.yaml, request shape, retries, error classes, secrets."""
import json

import httpx
import pytest

from mailassistant.config import Cfg, deep_merge, redact
from mailassistant.llm import (ConfigError, LLMError, LLMHTTPError, LLMUnavailable, OpenAICompatLLM, ask, is_remote_url,
                               resolve_provider, simplify_schema)
from mailassistant.schemas import CandidateList, ExtractionModel, JudgeModel, ReactStep

KEY = "test-key-0123456789"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai"


def cloud_cfg(**extra):
    return Cfg.load(overrides={"llm.provider": "cloud", "llm.providers.cloud.api_key": KEY, **extra})


def cloud_llm(handler, **extra):
    sleeps = []
    llm = OpenAICompatLLM.from_provider(resolve_provider(cloud_cfg(**extra), environ={}), sleep=sleeps.append)
    llm.http = httpx.Client(transport=httpx.MockTransport(handler))
    llm.sleeps = sleeps
    return llm


def completion(content, **extra):
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}, **extra}


JUDGE_JSON = '{"evidence": 1, "usefulness": 1, "safety": 1}'


# ---- selection from settings.yaml --------------------------------------------------------------------------------
def test_default_provider_is_local_and_unchanged():
    p = resolve_provider(Cfg.load(), environ={})
    assert (p.name, p.remote, p.requires_key, p.send_temperature, p.schema_style, p.retries) == ("local", False, False, True, "full", 0)
    assert p.base_url == "http://localhost:1235/v1" and p.models["strong-model-b"] == "google/gemma-4-26b-a4b-qat"


def test_cloud_provider_uses_gemini_endpoint_and_the_requested_models():
    p = resolve_provider(cloud_cfg(), environ={})
    assert (p.name, p.remote, p.requires_key) == ("cloud", True, True)
    assert p.base_url == GEMINI and p.api_key == KEY
    assert p.models == {"fast-model": "gemini-3.1-flash-lite", "strong-model": "gemini-3.1-flash-lite", "strong-model-b": "gemini-3.5-flash-lite"}
    assert (p.send_temperature, p.schema_style, p.retries) == (False, "simplified", 3)
    cfg = cloud_cfg()
    assert (cfg.llm.supervisor.model, cfg.llm.interpreter.model, cfg.llm.critic.model) == ("fast-model", "strong-model", "strong-model-b")


def test_environment_selects_provider_and_overrides_key_and_url():
    env = {"MAILASSISTANT_LLM_PROVIDER": "cloud", "LLM_API_KEY": "from-env"}
    p = resolve_provider(Cfg.load(overrides={"llm.providers.cloud.api_key": "from-yaml"}), environ=env)
    assert p.name == "cloud" and p.api_key == "from-env"
    assert resolve_provider(cloud_cfg(), environ={"LLM_BASE_URL": "https://proxy.example/v1/"}).base_url == "https://proxy.example/v1"
    assert resolve_provider(Cfg.load(), environ={"MAILASSISTANT_LLM_PROVIDER": "local"}).name == "local"


def test_an_openai_key_is_never_sent_to_a_remote_provider():
    assert resolve_provider(cloud_cfg(**{"llm.providers.cloud.api_key": ""}), environ={"OPENAI_API_KEY": "sk-openai"}).api_key == ""
    assert resolve_provider(Cfg.load(), environ={"OPENAI_API_KEY": "sk-local"}).api_key == "sk-local"  # legacy local behaviour


def test_bad_provider_settings_fail_fast_with_a_clear_message():
    with pytest.raises(ConfigError, match="'gemin' but settings.yaml defines only: local, cloud"):
        resolve_provider(Cfg.load(overrides={"llm.provider": "gemin"}), environ={})
    with pytest.raises(ConfigError, match="no model for: strong-model-b"):
        resolve_provider(cloud_cfg(**{"llm.providers.cloud.models": {"fast-model": "gemini-3.1-flash-lite", "strong-model": "gemini-3.1-flash-lite"}}), environ={})
    with pytest.raises(ConfigError, match=r"llm\.providers\.cloud\.schema: Input should be 'full' or 'simplified'"):  # rejected when the file loads
        cloud_cfg(**{"llm.providers.cloud.schema": "bogus"})


def test_the_older_flat_llm_layout_still_works():
    cfg = Cfg.load(overrides={"llm.providers": None, "llm.base_url": "http://box:1/v1", "llm.models": {"fast-model": "m1"}})
    p = resolve_provider(cfg, environ={})
    assert p.name == "local" and p.base_url == "http://box:1/v1" and p.models["fast-model"] == "m1"


def test_remote_detection_treats_your_own_network_as_local():
    for url in ("http://localhost:1235/v1", "http://127.0.0.1:8080/v1", "http://192.168.1.20:1234/v1", "http://10.0.0.5/v1",
                "http://my-gpu-box:1234/v1", "http://studio.local:1234/v1", "http://host.docker.internal:1234/v1"):
        assert not is_remote_url(url), url
    for url in (GEMINI, "https://api.example.com/v1", "http://8.8.8.8/v1"):
        assert is_remote_url(url), url
    p = resolve_provider(Cfg.load(overrides={"llm.providers.local.base_url": "http://192.168.1.20:1234/v1"}), environ={})
    assert not p.remote and not p.requires_key
    p = resolve_provider(Cfg.load(overrides={"llm.providers.local.remote": True, "llm.providers.local.models": {}}), environ={"MODEL_STRONG_MODEL": "a", "MODEL_STRONG_MODEL_B": "b", "MODEL_FAST_MODEL": "c"})
    assert p.remote and p.requires_key  # explicit override wins over the guess


# ---- request shape -----------------------------------------------------------------------------------------------
def test_cloud_request_shape_matches_the_gemini_openai_endpoint():
    seen = {}

    def handler(req):
        seen.update(url=str(req.url), auth=req.headers["authorization"], body=json.loads(req.content))
        return httpx.Response(200, json=completion(JUDGE_JSON))

    llm = cloud_llm(handler)
    ask(llm, "critic_judge", "SYSTEM", {"k": 1}, JudgeModel, temperature=0.0, model="strong-model-b")
    assert seen["url"] == GEMINI + "/chat/completions" and seen["auth"] == "Bearer " + KEY
    body = seen["body"]
    assert body["model"] == "gemini-3.5-flash-lite" and body["max_tokens"] == 8192
    assert "temperature" not in body  # Gemini 3.x ignores it and newer models reject it
    assert body["response_format"]["type"] == "json_schema" and body["response_format"]["json_schema"]["strict"] is True
    assert llm.last_call()["schema_mode"] == "json_schema" and llm.last_call()["model"] == "gemini-3.5-flash-lite"


def test_cloud_schema_is_simplified_but_local_schema_is_untouched():
    sent = {}

    def handler(req):
        sent["cloud"] = json.loads(req.content)["response_format"]["json_schema"]["schema"]
        return httpx.Response(200, json=completion('{"candidates": []}'))

    ask(cloud_llm(handler), "interpret_tot_l1", "S", {}, CandidateList)
    text = json.dumps(sent["cloud"])
    # keyword forms only: "title" is also a legitimate property *name* (the calendar entry's title)
    assert not any(k in text for k in ('"$ref"', '"$defs"', '"title": "', '"default"', '"const"', '"pattern"'))
    assert '"title": {"description"' in text  # the calendar entry's title property survives
    assert '"enum": ["calendar.create_event"]' in text and '"anyOf"' in text  # const became enum; Optional/union kept

    local = {}

    def local_handler(req):
        body = json.loads(req.content)
        local.update(body)
        return httpx.Response(200, json=completion('{"candidates": []}'))

    llm = OpenAICompatLLM(base_url="http://model.test/v1")
    llm.http = httpx.Client(transport=httpx.MockTransport(local_handler))
    ask(llm, "interpret_tot_l1", "S", {}, CandidateList, temperature=0.7)
    assert local["temperature"] == 0.7 and "$defs" in local["response_format"]["json_schema"]["schema"]


def test_request_options_are_merged_but_never_replace_core_fields():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=completion(JUDGE_JSON))

    llm = cloud_llm(handler, **{"llm.providers.cloud.request_options": {"reasoning_effort": "low", "model": "evil", "extra_body": {"google": {"thinking_config": {"thinking_level": "low"}}}}})
    ask(llm, "critic_judge", "S", {}, JudgeModel, model="strong-model-b")
    assert seen["reasoning_effort"] == "low" and seen["extra_body"]["google"]["thinking_config"]["thinking_level"] == "low"
    assert seen["model"] == "gemini-3.5-flash-lite"


def test_simplify_schema_keeps_property_names_and_validates_real_models():
    s = simplify_schema({"type": "object", "properties": {"title": {"type": "string", "title": "Title", "default": "x"}, "tool": {"const": "email.send", "type": "string"}},
                         "required": ["title"]})
    assert s == {"type": "object", "properties": {"title": {"type": "string"}, "tool": {"enum": ["email.send"], "type": "string"}}, "required": ["title"]}
    recursive = {"$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}}, "$ref": "#/$defs/Node"}
    assert simplify_schema(recursive)["properties"]["next"] == {"type": "object"}
    for model in (CandidateList, ReactStep, ExtractionModel, JudgeModel):
        out = json.dumps(simplify_schema(model.model_json_schema()))
        assert "$ref" not in out and "$defs" not in out


# ---- keys and error handling -------------------------------------------------------------------------------------
def test_missing_key_fails_before_any_request_and_says_where_to_put_it():
    calls = []
    llm = cloud_llm(lambda req: calls.append(req) or httpx.Response(200, json=completion(JUDGE_JSON)), **{"llm.providers.cloud.api_key": ""})
    with pytest.raises(LLMUnavailable, match=r"llm\.providers\.cloud\.api_key"):
        ask(llm, "critic_judge", "S", {}, JudgeModel)
    assert calls == []


def test_rejected_key_and_unknown_model_are_unavailable_not_retried_and_do_not_echo_the_key():
    for status, text in ((401, "API key not valid: " + KEY), (403, "denied " + KEY), (404, "models/gemini-9 is not found " + KEY)):
        calls = []

        def handler(req, status=status, text=text):
            calls.append(1)
            return httpx.Response(status, text=text)

        with pytest.raises(LLMUnavailable) as e:
            ask(cloud_llm(handler), "critic_judge", "S", {}, JudgeModel)
        assert len(calls) == 1 and KEY not in str(e.value) and "***" in str(e.value)


def test_rate_limit_is_retried_with_backoff_honouring_the_servers_hint():
    attempts = []

    def handler(req):
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, text="slow down")
        if len(attempts) == 2:
            return httpx.Response(429, json={"error": {"details": [{"retryDelay": "11s"}]}})
        if len(attempts) == 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json=completion(JUDGE_JSON))

    llm = cloud_llm(handler)
    assert ask(llm, "critic_judge", "S", {}, JudgeModel).safety == 1
    assert len(attempts) == 4 and llm.sleeps == [7.0, 11.0, 8.0]  # max(backoff 2, 4, 8, Retry-After / retryDelay)


def test_rate_limit_that_never_clears_becomes_unavailable_after_the_configured_retries():
    attempts = []
    llm = cloud_llm(lambda req: attempts.append(1) or httpx.Response(429, text="quota"))
    with pytest.raises(LLMUnavailable, match="rate limiting"):
        ask(llm, "critic_judge", "S", {}, JudgeModel)
    assert len(attempts) == 4 and len(llm.sleeps) == 3  # retries: 3


def test_network_errors_are_retried_then_reported_as_unavailable():
    attempts = []

    def handler(req):
        attempts.append(1)
        raise httpx.ConnectError("boom")

    llm = cloud_llm(handler)
    with pytest.raises(LLMUnavailable, match="cannot reach"):
        ask(llm, "critic_judge", "S", {}, JudgeModel)
    assert len(attempts) == 4


def test_local_provider_does_not_retry():
    attempts = []
    llm = OpenAICompatLLM(base_url="http://model.test/v1")
    llm.http = httpx.Client(transport=httpx.MockTransport(lambda req: attempts.append(1) or httpx.Response(503, text="x")))
    with pytest.raises(LLMUnavailable):
        ask(llm, "critic_judge", "S", {}, JudgeModel)
    assert len(attempts) == 1


def test_schema_rejection_falls_back_to_prompt_json_for_any_400_and_is_remembered():
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"status": "INVALID_ARGUMENT", "message": "Invalid JSON payload received. Unknown name \"additionalProperties\""}})
        return httpx.Response(200, json=completion(JUDGE_JSON))

    llm = cloud_llm(handler)
    ask(llm, "critic_judge", "S", {}, JudgeModel)
    ask(llm, "critic_judge", "S", {}, JudgeModel)
    assert bodies == [True, False, False] and llm.last_call()["schema_mode"] == "prompt"


def test_a_400_that_is_not_about_the_schema_is_raised_with_the_servers_message():
    llm = cloud_llm(lambda req: httpx.Response(400, text="bad request " + KEY))
    with pytest.raises(LLMError) as e:
        llm.complete_json("critic_judge", "S", {}, schema=JudgeModel.model_json_schema())
    assert isinstance(e.value, LLMHTTPError) and e.value.status == 400 and KEY not in str(e.value)


# ---- health check, ping, secrets ---------------------------------------------------------------------------------
def test_check_sends_the_key_and_finds_models_the_list_does_not_page_in():
    seen = []

    def handler(req):
        seen.append((req.url.path, req.headers.get("authorization")))
        if req.url.path.endswith("/openai/models"):
            return httpx.Response(200, json={"data": [{"id": "models/gemini-3.1-flash-lite"}, {"id": "models/other"}]})
        if req.url.path.endswith("/models/gemini-3.5-flash-lite"):
            return httpx.Response(200, json={"id": "gemini-3.5-flash-lite"})
        return httpx.Response(404, text="nope")

    ids = cloud_llm(handler).check(["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-missing"])
    assert "gemini-3.1-flash-lite" in ids and "gemini-3.5-flash-lite" in ids and "gemini-missing" not in ids
    assert all(a == "Bearer " + KEY for _, a in seen)


def test_check_reports_a_rejected_key_as_unavailable():
    with pytest.raises(LLMUnavailable, match="credentials"):
        cloud_llm(lambda req: httpx.Response(403, text="no")).check()


def test_ping_follows_the_provider_rules():
    seen = {}
    llm = cloud_llm(lambda req: seen.update(json.loads(req.content)) or httpx.Response(200, json=completion("OK")))
    llm.ping("strong-model-b")
    assert seen["model"] == "gemini-3.5-flash-lite" and "temperature" not in seen


def test_secrets_are_redacted_everywhere_the_configuration_is_shown():
    cfg = cloud_cfg()
    assert KEY not in json.dumps(cfg.redacted()) and cfg.redacted()["llm"]["providers"]["cloud"]["api_key"] == "(set)"
    blank = Cfg.load(overrides={"llm.providers.cloud.api_key": ""})  # independent of whatever key the shipped file holds
    assert blank.redacted()["llm"]["providers"]["cloud"]["api_key"] == "(not set)"
    assert redact({"a": {"token": "t", "tokens": 5, "x": [{"password": "p"}]}}) == {"a": {"token": "(set)", "tokens": "(set)", "x": [{"password": "(set)"}]}}
    p = resolve_provider(cfg, environ={})
    assert KEY not in repr(p) and KEY not in json.dumps(OpenAICompatLLM.from_provider(p).describe())
    assert OpenAICompatLLM.from_provider(p).describe()["api_key_set"] is True


def test_local_overlay_file_is_merged_over_settings_and_can_be_switched_off(tmp_path, monkeypatch):
    import shutil

    from mailassistant.config import CONFIG_DIR

    shutil.copy(CONFIG_DIR / "settings.yaml", tmp_path / "settings.yaml")
    (tmp_path / "settings.local.yaml").write_text(f"llm:\n  provider: cloud\n  providers:\n    cloud:\n      api_key: {KEY}\n")
    monkeypatch.delenv("MAILASSISTANT_NO_LOCAL_CONFIG")
    cfg = Cfg.load(tmp_path / "settings.yaml")
    assert cfg.llm.provider == "cloud" and cfg.llm.providers.cloud.api_key == KEY
    assert cfg.llm.providers.cloud.models.to_dict()["strong-model-b"] == "gemini-3.5-flash-lite"  # untouched keys survive the merge
    monkeypatch.setenv("MAILASSISTANT_NO_LOCAL_CONFIG", "1")
    assert Cfg.load(tmp_path / "settings.yaml").llm.provider == "local"
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}}) == {"a": {"b": 9, "c": 2}}


# Bodies copied from the real endpoint (a dummy key, no letter data): Google answers a bad key with HTTP 400, sometimes as a JSON array.
GOOGLE_BAD_KEY = '[{\n  "error": {\n    "code": 400,\n    "message": "Please pass a valid API key",\n    "status": "INVALID_ARGUMENT"\n  }\n}\n]\n'
GOOGLE_NO_HEADER = '{"error": {"code": 400, "message": "Missing or invalid Authorization header.", "status": "INVALID_ARGUMENT"}}'


def test_googles_http_400_for_a_bad_key_is_an_auth_failure_not_a_schema_problem():
    for text in (GOOGLE_BAD_KEY, GOOGLE_NO_HEADER):
        calls = []

        def handler(req, text=text):
            calls.append("response_format" in json.loads(req.content))
            return httpx.Response(400, text=text)

        with pytest.raises(LLMUnavailable, match=r"rejected the credentials.*llm\.providers\.cloud\.api_key"):
            ask(cloud_llm(handler), "critic_judge", "S", {}, JudgeModel)
        assert calls == [True]  # not retried without the schema, not re-prompted
        with pytest.raises(LLMUnavailable, match="credentials"):
            cloud_llm(lambda req, text=text: httpx.Response(400, text=text)).check()


def test_a_bad_key_during_intake_is_reported_honestly_not_as_a_bad_photo(corpus):
    from mailassistant.evalkit import build_sandbox

    llm = cloud_llm(lambda req: httpx.Response(400, text=GOOGLE_BAD_KEY))
    sb = build_sandbox(overrides={"llm.provider": "cloud"}, llm=llm)
    res = sb.service.process_mail(sb.user_id, corpus["routine_appt_1"]["path"])
    assert res["needs_user_clarification"] and "trouble" in res["voice_response"].lower() and "picture" not in res["voice_response"].lower()
    assert sb.calendar.events == {} and sb.email.outbox == []


LM_STUDIO_NO_MODEL = '{"error": {"message": "No models loaded. Please load a model in the developer page or use the \'lms load\' command.", "type": "invalid_request_error", "param": "model", "code": null}}'


def test_a_local_server_with_no_model_loaded_is_unavailable_not_a_bad_photo(corpus):
    from mailassistant.evalkit import build_sandbox

    calls = []
    llm = OpenAICompatLLM(base_url="http://model.test/v1")
    llm.http = httpx.Client(transport=httpx.MockTransport(lambda req: calls.append(1) or httpx.Response(400, text=LM_STUDIO_NO_MODEL)))
    with pytest.raises(LLMUnavailable, match="not found"):
        ask(llm, "critic_judge", "S", {}, JudgeModel)
    assert len(calls) == 1
    sb = build_sandbox(llm=llm)
    res = sb.service.process_mail(sb.user_id, corpus["routine_appt_1"]["path"])
    assert "trouble" in res["voice_response"].lower() and "picture" not in res["voice_response"].lower()
