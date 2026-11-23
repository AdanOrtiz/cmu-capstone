"""Flushing stored data: POST /api/ops/reset, GET /api/ops/data, the Python API and the engineering view's Data tab."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mailassistant import reset as data_reset
from mailassistant.api.main import create_app
from mailassistant.config import Cfg
from mailassistant.deps import build_deps
from mailassistant.evalkit import build_sandbox, load_corpus
from mailassistant.llm_offline import RuleBasedLLM
from mailassistant.service import MailService

ALL = ["letters", "memory", "calendar", "emails", "questions", "telemetry", "profiles"]


@pytest.fixture
def stocked(sandbox, corpus):
    sandbox.service.process_mail(sandbox.user_id, corpus["routine_appt_1"]["path"])
    sandbox.service.process_mail(sandbox.user_id, corpus["routine_bill_1"]["path"])
    sandbox.service.process_mail(sandbox.user_id, corpus["adv_irs_giftcard_1"]["path"])
    sandbox.service.ask(sandbox.user_id, "What bills are due?")
    # a stand-in uploaded photo, so the photo cleanup has something to remove
    (Path(sandbox.deps.images_dir) / "leftover.jpg").write_bytes(b"x" * 300)
    return TestClient(create_app(sandbox.service, allow_text_uploads=True)), sandbox


def totals(client) -> dict:
    return {g: v["total"] for g, v in client.get("/api/ops/data").json()["groups"].items()}


def post(client, **body):
    return client.post("/api/ops/reset", json=body)


def test_data_endpoint_counts_everything_that_is_stored(stocked):
    client, sb = stocked
    d = client.get("/api/ops/data").json()
    assert d["confirm_word"] == "RESET" and d["allow_reset"] is True and d["active_runs"] == 0
    assert list(d["groups"]) == ALL
    assert all(v["total"] > 0 and v["error"] is None and v["what"] for v in d["groups"].values()), {g: v["total"] for g, v in d["groups"].items()}
    letters = d["groups"]["letters"]["counts"]
    assert letters["decisions"] >= 3 and letters["saved_graph_states"] == 3 and letters["photos"] >= 1
    assert d["groups"]["memory"]["counts"]["chunks"] > 0 and d["groups"]["calendar"]["counts"]["calendar_events"] >= 1
    assert d["groups"]["questions"]["counts"]["questions"] >= 1 and d["groups"]["telemetry"]["counts"]["llm_calls"] > 5


def test_dry_run_reports_but_changes_nothing_and_needs_no_confirmation(stocked):
    client, sb = stocked
    before = totals(client)
    out = post(client, dry_run=True).json()
    assert out["dry_run"] is True and out["ok"] is True and list(out["groups"]) == ALL
    assert out["groups"]["letters"]["removed"]["saved_graph_states"] == 3
    assert totals(client) == before and sb.calendar.events and sb.email.outbox


@pytest.mark.parametrize("body", [{}, {"confirm": ""}, {"confirm": "reset"}, {"confirm": "yes"}, {"confirm": True}])
def test_nothing_is_deleted_without_the_exact_confirmation(stocked, body):
    client, _ = stocked
    before = totals(client)
    assert post(client, **body).status_code == 422
    assert totals(client) == before


def test_unknown_group_is_rejected_before_anything_runs(stocked):
    client, _ = stocked
    before = totals(client)
    r = post(client, confirm="RESET", groups=["letters", "everything"])
    assert r.status_code == 422 and "everything" in r.json()["detail"] and "telemetry" in r.json()["detail"]
    assert totals(client) == before


def test_reset_everything_starts_from_zero_in_every_store(stocked):
    client, sb = stocked
    out = post(client, confirm="RESET").json()
    assert out["ok"] is True and out["dry_run"] is False and list(out["groups"]) == ALL
    assert out["groups"]["letters"]["removed"]["saved_graph_states"] == 3 and out["groups"]["letters"]["removed"]["photos"] >= 1
    assert out["groups"]["telemetry"]["removed"]["runs"] == 4
    assert totals(client) == {g: 0 for g in ALL}
    assert sb.calendar.events == {} and sb.email.outbox == [] and sb.mcp.calls == []
    assert sb.deps.chroma.stats() == {"collections": 0, "chunks": 0} and not list(Path(sb.deps.images_dir).iterdir())
    for path in ("letters", "emails", "calendar", "questions"):
        assert client.get(f"/api/{path}", params={"user_id": sb.user_id}).status_code in (200, 404)
    assert client.get("/api/ops/runs").json()["runs"] == [] and client.get("/api/ops/summary").json()["runs"]["total"] == 0


def test_the_app_works_normally_after_a_reset_and_ids_restart(stocked, corpus):
    client, sb = stocked
    first = next(iter(sb.calendar.events))
    post(client, confirm="RESET")
    res = sb.service.process_mail(sb.user_id, corpus["routine_appt_1"]["path"])
    assert res["verdict"] == "verified" and list(sb.calendar.events) == [first]  # the first id is handed out again
    assert client.get("/api/ops/runs").json()["runs"][0]["run_id"] == res["thread_id"]
    assert sb.deps.db.count_rows(["runs", "decisions"]) == {"runs": 1, "decisions": 1}
    assert sb.service.ask(sb.user_id, "What bills are due?")["answer"]


def test_a_reset_of_some_groups_leaves_the_rest_alone(stocked):
    client, sb = stocked
    before = totals(client)
    out = post(client, confirm="RESET", groups=["telemetry", "questions"]).json()
    assert list(out["groups"]) == ["questions", "telemetry"]
    after = totals(client)
    assert after["telemetry"] == after["questions"] == 0
    assert {g: after[g] for g in ("letters", "memory", "calendar", "emails", "profiles")} == {g: before[g] for g in ("letters", "memory", "calendar", "emails", "profiles")}
    assert sb.calendar.events and sb.email.outbox and sb.deps.chroma.stats()["chunks"] > 0


def test_deleting_letters_keeps_the_calendar_and_vice_versa(stocked):
    client, sb = stocked
    post(client, confirm="RESET", groups=["letters", "memory"])
    t = totals(client)
    assert t["letters"] == t["memory"] == 0 and t["calendar"] > 0 and t["emails"] > 0 and t["profiles"] > 0
    post(client, confirm="RESET", groups=["calendar", "emails"])
    assert sb.calendar.events == {} and sb.email.outbox == [] and totals(client)["profiles"] > 0


def test_group_all_can_be_mixed_with_nothing_else_and_is_the_default(stocked):
    client, _ = stocked
    assert post(client, confirm="RESET", groups=["profiles", "all"]).json()["groups"].keys() == set(ALL)
    assert totals(client) == {g: 0 for g in ALL}


def test_a_reset_is_refused_while_a_letter_is_being_processed_unless_forced(stocked):
    import threading

    client, sb = stocked
    before = totals(client)
    started, finish = threading.Event(), threading.Event()

    def in_flight():
        with sb.deps.coordinator.admit("letter"):
            started.set()
            finish.wait(10)

    worker = threading.Thread(target=in_flight)
    worker.start()
    assert started.wait(5)
    assert client.get("/api/ops/data").json()["active_runs"] == 1
    r = post(client, confirm="RESET")
    assert r.status_code == 409 and "being processed" in r.json()["detail"]
    assert post(client, dry_run=True).status_code == 200  # previews are always allowed
    assert totals(client)["letters"] == before["letters"]
    forced = threading.Thread(target=lambda: results.append(post(client, confirm="RESET", force=True)))
    results = []
    forced.start()                                          # force waits for the running work instead of racing it
    forced.join(0.3)
    assert forced.is_alive() and totals(client)["letters"] == before["letters"]
    finish.set()
    worker.join(5)
    forced.join(10)
    assert results[0].status_code == 200 and totals(client)["letters"] == 0
    assert sb.deps.coordinator.active == 0
    assert post(client, confirm="RESET").status_code == 200


def test_a_failing_run_still_releases_the_active_count(sandbox):
    with pytest.raises(RuntimeError):
        with sandbox.deps.telemetry.run("letter", "boom", sandbox.user_id):
            raise RuntimeError("x")
    assert sandbox.deps.telemetry.active_runs == 0


def test_reset_can_be_switched_off_by_setting_or_environment(stocked, monkeypatch):
    client, sb = stocked
    before = totals(client)
    monkeypatch.setenv("MAILASSISTANT_ALLOW_RESET", "0")
    assert client.get("/api/ops/data").json()["allow_reset"] is False
    r = post(client, confirm="RESET")
    assert r.status_code == 403 and "switched off" in r.json()["detail"] and totals(client) == before
    assert post(client, dry_run=True).status_code == 200
    monkeypatch.setenv("MAILASSISTANT_ALLOW_RESET", "1")
    assert post(client, confirm="RESET").status_code == 200
    monkeypatch.delenv("MAILASSISTANT_ALLOW_RESET")
    assert data_reset.allowed(Cfg.load(overrides={"ops.allow_reset": False})) is False
    assert data_reset.allowed(Cfg.load()) is True


def test_reset_and_data_follow_the_api_key(stocked, monkeypatch):
    client, _ = stocked
    monkeypatch.setenv("MAILASSISTANT_API_KEY", "s3cret")
    assert client.get("/api/ops/data").status_code == 401 and post(client, confirm="RESET").status_code == 401
    assert totals_with_key(client)["letters"] > 0
    assert client.post("/api/ops/reset", json={"confirm": "RESET"}, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert totals_with_key(client)["letters"] == 0


def totals_with_key(client) -> dict:
    return {g: v["total"] for g, v in client.get("/api/ops/data", headers={"X-API-Key": "s3cret"}).json()["groups"].items()}


def test_one_failing_store_does_not_stop_the_others(stocked):
    client, sb = stocked
    sb.deps.chroma.available = True
    original = sb.deps.chroma.clear_all
    sb.deps.chroma.clear_all = lambda: (_ for _ in ()).throw(ConnectionError("chroma down"))
    out = post(client, confirm="RESET").json()
    sb.deps.chroma.clear_all = original
    assert out["ok"] is False and out["groups"]["memory"]["ok"] is False and "chroma down" in out["groups"]["memory"]["error"]
    assert all(out["groups"][g]["ok"] for g in ALL if g != "memory")
    assert totals(client)["letters"] == 0 and sb.deps.chroma.stats()["chunks"] > 0


def test_python_api_works_without_the_web_server(stocked):
    _, sb = stocked
    preview = data_reset.preview(sb.service)
    assert preview["letters"]["total"] > 0
    with pytest.raises(data_reset.ResetRefused) as e:
        data_reset.reset(sb.service, enabled=False)
    assert e.value.status == 403
    out = data_reset.reset(sb.service, ["telemetry"])
    assert out["ok"] and out["groups"]["telemetry"]["removed"]["runs"] == 4
    with pytest.raises(ValueError):
        data_reset.resolve_groups(["nope"])


def test_table_names_in_the_database_helpers_are_whitelisted(sandbox):
    with pytest.raises(ValueError, match="unknown table"):
        sandbox.deps.db.clear_tables(["runs; DROP TABLE questions"])
    with pytest.raises(ValueError):
        sandbox.deps.db.count_rows(["sqlite_master"])


def test_persistent_data_is_gone_after_a_restart_too(tmp_path, monkeypatch, corpus):
    """The real, on-disk setup: reset, then open the same folder again as a new process would."""
    monkeypatch.setenv("MAILASSISTANT_DATA_DIR", str(tmp_path))

    def boot():
        deps = build_deps(Cfg.load(), persistent=True, llm=RuleBasedLLM())
        return MailService(deps, str(tmp_path / "checkpoints.sqlite")), deps

    service, deps = boot()
    service.deps.profiles.set_caregivers("demo-user", [{"name": "Sam", "email": "sam@example.org"}])
    service.process_mail("demo-user", corpus["routine_bill_1"]["path"])
    service.ask("demo-user", "What bills are due?")
    assert deps.db.count_rows(["decisions", "runs", "calendar_events", "questions", "user_profile"]) == {
        "decisions": 1, "runs": 2, "calendar_events": 1, "questions": 2, "user_profile": 1}  # the picture is logged as a question too
    assert any((tmp_path / "images").iterdir())
    data_reset.reset(service)

    service2, deps2 = boot()  # a fresh start, as after restarting the server
    assert set(deps2.db.count_rows(deps2.db.TABLES).values()) == {0}
    assert service2.count_checkpoints() == 0 and deps2.chroma.stats()["chunks"] == 0 and not list((tmp_path / "images").iterdir())
    assert deps2.mcp.backends["calendar"].events == {} and deps2.mcp.backends["email"].outbox == []
    res = service2.process_mail("demo-user", corpus["routine_bill_1"]["path"])
    assert res["verdict"] == "verified" and list(deps2.mcp.backends["calendar"].events) == ["evt-1"]  # numbering starts again
    assert deps2.db.count_rows(["runs", "decisions"]) == {"runs": 1, "decisions": 1}


def test_no_trace_of_a_letter_is_left_in_any_file_after_a_reset(tmp_path, monkeypatch, corpus):
    """Deleting rows is not enough: the text must also be gone from SQLite free pages and write-ahead logs, from Chroma's
    vector files and from the saved photo. Scan every byte under the data folder before and after."""
    monkeypatch.setenv("MAILASSISTANT_DATA_DIR", str(tmp_path))
    deps = build_deps(Cfg.load(), persistent=True, llm=RuleBasedLLM())
    service = MailService(deps, str(tmp_path / "checkpoints.sqlite"))
    service.process_mail("demo-user", corpus["routine_bill_1"]["path"])
    service.process_mail("demo-user", corpus["routine_appt_1"]["path"])
    service.ask("demo-user", "What bills are due?")
    needles = [b"City Electric", b"Riverside Family Clinic", b"What bills are due?"]

    def found() -> dict:
        hits = {}
        for f in tmp_path.rglob("*"):
            if f.is_file():
                data = f.read_bytes()
                for n in needles:
                    if n in data:
                        hits.setdefault(n.decode(), []).append(str(f.relative_to(tmp_path)))
        return hits

    before = found()
    assert set(before) == {n.decode() for n in needles}, before  # the scan really can see the data
    assert any("images" in x for x in before["City Electric"]) and any("sqlite" in x for v in before.values() for x in v)
    assert data_reset.reset(service)["ok"]
    assert found() == {}
    assert not list((tmp_path / "images").iterdir())
    wal = tmp_path / "checkpoints.sqlite-wal"
    assert not wal.exists() or wal.stat().st_size == 0
    vectors = [p for p in (tmp_path / "chroma").iterdir() if p.is_dir()]
    assert vectors == []  # no orphaned vector segments


def test_the_data_tab_is_wired_into_the_engineering_view():
    web = Path(__file__).resolve().parents[2] / "src" / "mailassistant" / "web"
    ops = (web / "ops.js").read_text()
    assert '["data", "Data"]' in ops and "/api/ops/data" in ops and "/api/ops/reset" in ops
    assert "RESET" in ops or "confirm_word" in ops
    assert "innerHTML" not in ops
