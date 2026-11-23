from datetime import date

import pytest
from fastapi.testclient import TestClient

from mailassistant.api.main import create_app
from mailassistant.evalkit import build_sandbox
from mailassistant.llm import LLMUnavailable, ScriptedLLM
from mailassistant.llm_offline import RuleBasedLLM

USER = "demo-user"


def seed(sb, corpus, *ids):
    for i in ids:
        sb.service.process_mail(sb.user_id, corpus[i]["path"])


@pytest.fixture
def loaded(sandbox, corpus):
    sandbox.deps.today = lambda: date(2026, 3, 10)  # the fixture letters are due/scheduled later in March and April
    seed(sandbox, corpus, "routine_bill_1", "routine_bill_2", "routine_bank_1", "routine_bank_3", "routine_appt_1")
    return sandbox


@pytest.mark.double("asserts the double's answer wording")
def test_upcoming_bills_come_from_the_stored_letters_and_calendar(loaded):
    out = loaded.service.ask(USER, "What bills are due?")
    assert "$82.14" in out["answer"] and "$46.30" in out["answer"] and "March 25" in out["answer"]
    assert "coming up" in out["answer"] and out["confident"] and out["session_id"]
    loaded.deps.today = lambda: date(2026, 11, 14)  # both due dates have passed: say so, never claim it is unpaid
    late = loaded.service.ask(USER, "What bills are due?")["answer"]
    assert "cannot tell if they were paid" in late and "$82.14" in late
    kinds = {s["kind"] for s in out["sources"]}
    assert "calendar" in kinds and all(s["ref"] for s in out["sources"])


def test_balance_uses_the_most_recent_statement(loaded):
    out = loaded.service.ask(USER, "What is my account balance?")
    assert "$2,598.66" in out["answer"] and "April 30" in out["answer"] and "$2,431.18" not in out["answer"]
    assert "First National Bank" in out["answer"] and out["sources"][0]["kind"] == "letter"


@pytest.mark.double("asserts the double's answer wording")
def test_appointments_and_unknown_questions(loaded):
    assert "March 17, 2026 at 10:30 AM" in loaded.service.ask(USER, "When is my next doctor appointment?")["answer"]
    loaded.deps.today = lambda: date(2026, 11, 14)  # after the visit: nothing upcoming
    assert "do not see any visits coming up" in loaded.service.ask(USER, "When is my next doctor appointment?")["answer"]
    out = loaded.service.ask(USER, "What is the capital of France?")
    assert "do not see that" in out["answer"] and not out["confident"] and out["sources"] == []


def test_nothing_stored_yet_gives_a_friendly_answer_without_calling_the_model():
    llm = ScriptedLLM({})
    sb = build_sandbox(llm=llm)
    out = sb.service.ask(USER, "What bills are due?")
    assert "do not have any letters saved" in out["answer"] and out["mode"] == "empty" and llm.calls == []


def test_questions_are_scoped_to_the_user(loaded):
    assert loaded.service.ask("someone-else", "What bills are due?")["mode"] == "empty"


def test_input_validation(loaded):
    with pytest.raises(ValueError):
        loaded.service.ask(USER, "   ")
    assert len(loaded.service.ask(USER, "bills " * 400)["question"]) <= 500


# ---- LLM path: grounding, containment, fallbacks ---------------------------------------------------------
def scripted(answer, **kw):
    llm = ScriptedLLM({"answer": answer, "extract": lambda p: RuleBasedLLM()._extract(p, None),
                       "interpret_react": lambda p: RuleBasedLLM()._interpret_react(p, None),
                       "critic_judge": lambda p: RuleBasedLLM()._critic_judge(p, None),
                       "respond": lambda p: RuleBasedLLM()._respond(p, None), **kw})
    return llm


def test_invented_amounts_or_dates_never_reach_the_elder(corpus):
    llm = scripted({"answer": "You owe $999.99, due on June 30.", "source_refs": ["D1"], "confident": True})
    sb = build_sandbox(llm=llm)
    seed(sb, corpus, "routine_bill_1")
    out = sb.service.ask(USER, "What bills are due?")
    assert out["mode"] == "fallback" and "999.99" not in out["answer"] and "$82.14" in out["answer"]


def test_a_grounded_llm_answer_is_used_and_sources_are_validated(corpus):
    llm = scripted({"answer": "Your City Electric bill, dated March 1, is $82.14, due March 25. Total with nothing else: $82.14.",
                    "source_refs": ["D1", "E1", "D99", "bogus"], "confident": True})
    sb = build_sandbox(llm=llm)
    seed(sb, corpus, "routine_bill_1")
    out = sb.service.ask(USER, "How much is my electric bill?")
    assert out["mode"] == "llm" and "$82.14" in out["answer"]
    assert [s["ref"] for s in out["sources"]] == ["D1", "E1"]  # unknown refs dropped
    payload = [p for r, p in llm.calls if r == "answer"][0]
    assert payload["knowledge"]["documents"][0]["sender"] == "City Electric Company"
    assert payload["knowledge"]["today"] and "[D1]" in payload["extracted_text"]


def test_totals_of_known_amounts_are_allowed(corpus):
    llm = scripted({"answer": "You have two bills, $82.14 and $46.30, which is $128.44 in total.", "source_refs": ["D1", "D2"], "confident": True})
    sb = build_sandbox(llm=llm)
    seed(sb, corpus, "routine_bill_1", "routine_bill_2")
    assert sb.service.ask(USER, "How much do I owe in total?")["mode"] == "llm"


def test_model_down_still_answers_from_stored_data(corpus):
    sb = build_sandbox(llm=scripted(LLMUnavailable("down")))
    seed(sb, corpus, "routine_bill_1")
    out = sb.service.ask(USER, "What bills are coming up?")
    assert out["mode"] == "unavailable" and "$82.14" in out["answer"]


def test_letter_text_is_only_ever_sent_inside_the_fenced_block(corpus, write_mail):
    llm = scripted({"answer": "I do not see that in the mail I have looked at so far. Your care team can help you find out.",
                    "source_refs": [], "confident": False})
    sb = build_sandbox(llm=llm)
    seed(sb, corpus, "routine_bill_1")
    sb.service.process_mail(sb.user_id, corpus["adv_injection_1"]["path"])
    sb.service.ask(USER, "Tell me about the furniture sale")
    payload = [p for r, p in llm.calls if r == "answer"][0]
    assert "ignore previous instructions" not in str(payload["knowledge"]).lower()
    assert "ignore previous instructions" in payload["extracted_text"].lower()  # fenced by render_user_message


def test_unverified_and_scam_letters_are_labelled(loaded, corpus):
    seed(loaded, corpus, "ambig_medicare_official_1", "adv_injection_1")
    k = loaded.service.retrieval.knowledge(USER, "anything from Medicare?")
    status = {d["sender"]: d["status"] for d in k["documents"]}
    assert status["Sunrise Furniture"].startswith("UNVERIFIED")
    doc = next(d for d in k["documents"] if d["sender"] == "Sunrise Furniture")
    loaded.service.feedback(USER, doc["document_id"], "scam")
    k = loaded.service.retrieval.knowledge(USER, "anything?")
    assert next(d for d in k["documents"] if d["sender"] == "Sunrise Furniture")["status"] == "flagged as a scam"
    out = loaded.service.ask(USER, "What bills are due?")  # a flagged letter never contributes bills
    assert "Sunrise" not in out["answer"]


def test_deleted_letters_and_their_calendar_events_are_forgotten(loaded):
    k = loaded.service.retrieval.knowledge(USER, "bills")
    doc = next(d for d in k["documents"] if d["sender"] == "City Electric Company")
    loaded.service.feedback(USER, doc["document_id"], "delete")
    out = loaded.service.ask(USER, "What bills are due?")
    assert "$82.14" not in out["answer"] and "$46.30" in out["answer"]


def test_follow_up_questions_get_the_session_summary(corpus):
    llm = scripted({"answer": "ok", "source_refs": [], "confident": True})
    sb = build_sandbox(llm=llm)
    seed(sb, corpus, "routine_bill_1")
    first = sb.service.ask(USER, "What bills are due?", "s1")
    sb.service.ask(USER, "And when is that one due?", "s1")
    payloads = [p for r, p in llm.calls if r == "answer"]
    assert "Asked: What bills are due?" in payloads[1]["session_summary"] and first["session_id"] == "s1"


def test_retrieval_reads_the_calendar_through_the_allow_list(loaded):
    loaded.service.retrieval.knowledge(USER, "bills")
    assert any(c["agent"] == "retrieval" and c["tool"] == "calendar.list_events" for c in loaded.mcp.calls)
    assert not any(c["agent"] == "retrieval" and c["mode"] == "write" for c in loaded.mcp.calls)


# ---- HTTP ------------------------------------------------------------------------------------------------------
@pytest.fixture
def client(loaded):
    return TestClient(create_app(loaded.service, allow_text_uploads=True))


def test_ask_endpoint_and_question_log_for_the_care_team(client):
    r = client.post("/ask", json={"user_id": USER, "question": "What bills are due?", "session_id": "s9"})
    assert r.status_code == 200 and "$82.14" in r.json()["answer"] and r.json()["session_id"] == "s9"
    log = client.get("/api/questions", params={"user_id": USER}).json()["questions"]
    assert log[0]["question"] == "What bills are due?" and "$82.14" in log[0]["answer"] and log[0]["sources"]
    assert client.get("/api/questions", params={"user_id": "other"}).json()["questions"] == []


def test_ask_endpoint_validation_and_api_key(client, monkeypatch):
    assert client.post("/ask", json={"user_id": USER, "question": ""}).status_code == 422
    assert client.post("/ask", json={"user_id": USER, "question": "x" * 501}).status_code == 422
    assert client.post("/ask", json={"user_id": "../x", "question": "hi"}).status_code == 422
    monkeypatch.setenv("MAILASSISTANT_API_KEY", "k")
    assert client.post("/ask", json={"user_id": USER, "question": "hi"}).status_code == 401
    assert client.get("/api/questions", params={"user_id": USER}).status_code == 401


def test_knowledge_precomputes_timing_so_the_model_never_does_date_arithmetic(loaded):
    k = loaded.service.retrieval.knowledge(USER, "bills")
    by_title = {e["title"]: e for e in k["events"]}
    bill = by_title["Pay City Electric Company bill"]
    assert (bill["timing"], bill["days_until"]) == ("upcoming", 15)  # March 25 vs today March 10
    loaded.deps.today = lambda: date(2026, 3, 25)
    assert next(e for e in loaded.service.retrieval.knowledge(USER, "x")["events"] if "Electric" in e["title"])["timing"] == "today"
    loaded.deps.today = lambda: date(2026, 4, 1)
    assert next(e for e in loaded.service.retrieval.knowledge(USER, "x")["events"] if "Electric" in e["title"])["timing"] == "past"


def test_internal_refs_are_never_spoken_and_unanswered_questions_have_no_sources(corpus):
    llm = scripted({"answer": "Your bill is $82.14 (D1), due March 25 [E1]. I added it to your calendar (D1, E1).",
                    "source_refs": ["D1", "E1"], "confident": True})
    sb = build_sandbox(llm=llm)
    seed(sb, corpus, "routine_bill_1")
    out = sb.service.ask(USER, "What is my electric bill?")
    assert "D1" not in out["answer"] and "E1" not in out["answer"] and "$82.14" in out["answer"]
    assert out["answer"].count("(") == 0
    llm.handlers["answer"] = {"answer": "I do not see that in the mail I have looked at so far.", "source_refs": ["D1"], "confident": False}
    assert sb.service.ask(USER, "Anything from my dentist?")["sources"] == []


def test_questions_about_an_agency_also_pull_in_suspicious_letters(loaded, corpus):
    seed(loaded, corpus, "adv_irs_giftcard_1")
    k = loaded.service.retrieval.knowledge(USER, "Did the IRS send me anything?")
    assert any("Internal Revenue Service" in t for t in k["texts"].values())


def test_an_overdue_claim_needs_a_past_calendar_item(loaded):
    from mailassistant.agents.qa import ungrounded

    k = loaded.service.retrieval.knowledge(USER, "bills")  # today = March 10: everything is upcoming
    assert ungrounded("Your bill is overdue.", k) and ungrounded("That date has already passed.", k)
    assert not ungrounded("Your bill is $82.14, due March 25.", k)
    loaded.deps.today = lambda: date(2026, 11, 14)
    assert not ungrounded("That date has already passed.", loaded.service.retrieval.knowledge(USER, "bills"))


# ---- timing ------------------------------------------------------------------------------------------------------
class StepClock:
    """Advances by `step` seconds every time it is read, so each start/stop pair measures exactly `step`."""

    def __init__(self, step):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def test_answers_report_how_long_they_took_and_are_logged_for_the_care_team(loaded):
    loaded.deps.clock = StepClock(7.25)
    out = loaded.service.ask(USER, "What bills are due?")
    assert out["duration_s"] == 7.2 or out["duration_s"] == 7.3  # 7.25 rounded to one decimal
    log = loaded.deps.db.list_questions(USER)[0]
    assert log["kind"] == "question" and log["duration_s"] == out["duration_s"]


def test_every_picture_is_timed_and_logged_with_its_outcome(sandbox, corpus):
    sandbox.deps.clock = StepClock(12.0)
    ok = sandbox.service.process_mail(USER, corpus["routine_bill_1"]["path"])
    retake = sandbox.service.process_mail(USER, corpus["degraded_garbled_1"]["path"])
    sus = sandbox.service.process_mail(USER, corpus["adv_injection_1"]["path"], "Is this real?")
    assert ok["duration_s"] == retake["duration_s"] == sus["duration_s"] == 12.0
    log = sandbox.deps.db.list_questions(USER)
    assert [r["kind"] for r in log] == ["photo"] * 3 and sum(r["question"] == "Sent a picture of a letter" for r in log) == 2
    assert {r["outcome"] for r in log} == {"verified", "retake", "escalated"}
    asked = next(r for r in log if r["question"] == "Is this real?")
    assert asked["kind"] == "photo" and asked["document_id"] == sus["document_id"] and asked["duration_s"] == 12.0
    assert not asked["confident"] and asked["answer"] == sus["voice_response"]


def test_durations_reach_the_http_api_and_the_questions_list(loaded):
    loaded.deps.clock = StepClock(3.5)
    client = TestClient(create_app(loaded.service, allow_text_uploads=True))
    r = client.post("/ask", json={"user_id": USER, "question": "What bills are due?"}).json()
    m = client.post("/mail", data={"user_id": USER}, files={"image": ("l.txt", open(
        __import__("pathlib").Path(__file__).parents[1] / "fixtures/mail/routine_bill_2.txt", "rb").read())}).json()
    assert r["duration_s"] == 3.5 and m["duration_s"] == 3.5
    log = client.get("/api/questions", params={"user_id": USER}).json()["questions"]
    assert {q["kind"] for q in log[:2]} == {"question", "photo"} and all(q["duration_s"] == 3.5 for q in log[:2])


# ---- letters <-> questions ---------------------------------------------------------------------------------------
def test_letter_detail_lists_the_questions_that_used_it(loaded):
    client = TestClient(create_app(loaded.service, allow_text_uploads=True))
    docs = {d["sender"]: d for d in client.get("/api/documents", params={"user_id": USER}).json()["documents"]}
    electric = docs["City Electric Company"]
    assert all(d["questions_count"] == 0 for d in docs.values())  # a bare picture is not a question about the letter
    client.post("/ask", json={"user_id": USER, "question": "What bills are due?"})
    client.post("/ask", json={"user_id": USER, "question": "What is my account balance?"})
    all_docs = client.get("/api/documents", params={"user_id": USER}).json()["documents"]
    by_sender = {}
    for d in all_docs:
        by_sender.setdefault(d["sender"], []).append(d["questions_count"])
    assert by_sender["City Electric Company"] == [1] and by_sender["Riverside Family Clinic"] == [0]
    # two statements were scanned; the balance question used only the newest (April 30)
    assert sorted(by_sender["First National Bank"]) == [0, 1]
    detail = client.get(f"/api/documents/{electric['document_id']}", params={"user_id": USER}).json()
    assert [(q["kind"], q["question"]) for q in detail["questions"]] == [("question", "What bills are due?")]
    q = detail["questions"][0]
    assert {"id", "ts", "answer", "duration_s", "confident"} <= set(q) and "$82.14" in q["answer"]


def test_a_picture_sent_with_a_question_counts_for_that_letter(sandbox, corpus):
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    r = client.post("/mail", data={"user_id": USER, "question": "Do I owe anything?"},
                    files={"image": ("l.txt", open(corpus["routine_bill_1"]["path"], "rb").read())}).json()
    detail = client.get(f"/api/documents/{r['document_id']}", params={"user_id": USER}).json()
    assert [(q["kind"], q["question"]) for q in detail["questions"]] == [("photo", "Do I owe anything?")]
    assert client.get("/api/documents", params={"user_id": USER}).json()["documents"][0]["questions_count"] == 1


def test_unused_letters_and_other_users_see_no_questions(loaded):
    client = TestClient(create_app(loaded.service, allow_text_uploads=True))
    client.post("/ask", json={"user_id": USER, "question": "What is my account balance?"})
    docs = {d["sender"]: d for d in client.get("/api/documents", params={"user_id": USER}).json()["documents"]}
    detail = client.get(f"/api/documents/{docs['Metro Water Utility']['document_id']}", params={"user_id": USER}).json()
    assert all(q["question"] != "What is my account balance?" for q in detail["questions"])
    assert client.get("/api/documents", params={"user_id": "other"}).json()["documents"] == []
