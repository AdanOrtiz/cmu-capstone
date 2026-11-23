"""The whole archive is searched before the context budget is applied, and answers never sound exhaustive when it was cut."""
from datetime import date

import pytest

from mailassistant.agents import retrieval
from mailassistant.evalkit import build_sandbox

USER = "demo-user"
TODAY = date(2026, 3, 10)


def add_letter(sb, doc_id, sender, category, text, received="2026-02-01", user=USER, ts_offset=0.0, amounts=None):
    sb.deps.db.record_decision(doc_id, user, "t", {
        "verdict": "verified", "doc_meta": {"sender": sender, "category": category, "date_received": received},
        "selected": {"category": category, "interpretation": text[:60]}, "extraction": {"amounts": amounts or [], "date_on_document": received},
        "extracted_text": text})
    sb.deps.chroma.ingest(user, {"document_id": doc_id, "sender": sender, "category": category, "date_received": received}, text)


def add_event(sb, title, when, owner=None, amount=None):
    args = {"title": title, "date": when, "time": "09:00", **({"amount": amount} if amount else {}), **({"metadata": {"document_id": owner}} if owner else {})}
    sb.calendar.call_tool("create_event", args)


def fillers(sb, n=45, category="advertisement"):
    for i in range(n):  # newer than anything else and unrelated to it
        add_letter(sb, f"filler-{i:03d}", f"Shop {i}", category, f"Shop {i} big sale on garden gnomes", received=f"2026-03-{(i % 9) + 1:02d}")


@pytest.fixture
def sb():
    box = build_sandbox()
    box.deps.today = lambda: TODAY
    return box


def listed(k):
    return {d["document_id"] for d in k["documents"]}


# ---- documents older than the newest 40 -----------------------------------------------------------------------------------------
def test_an_old_letter_found_only_by_meaning_is_not_lost_behind_forty_newer_scans(sb):
    add_letter(sb, "old-newsletter", "Garden Society", "other", "Rosebush trimming newsletter from the Zanzibar gardening society", received="2025-01-05")
    fillers(sb, 45)
    k = sb.service.retrieval.knowledge(USER, "what did the rosebush trimming newsletter say?")
    assert "old-newsletter" in listed(k) and k["coverage"]["documents_total"] == 46 and k["coverage"]["documents_listed"] == 40
    ref = next(d["ref"] for d in k["documents"] if d["document_id"] == "old-newsletter")
    assert "Zanzibar" in k["texts"][ref]                                           # its text reaches the answerer, not just its metadata


def test_without_the_meaning_search_the_same_letter_is_left_out_and_the_answer_says_so(sb, monkeypatch):
    add_letter(sb, "old-newsletter", "Garden Society", "other", "Rosebush trimming newsletter from the Zanzibar gardening society", received="2025-01-05")
    fillers(sb, 45)
    monkeypatch.setattr(sb.deps.chroma, "query", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index offline")))
    k = sb.service.retrieval.knowledge(USER, "what did the rosebush trimming newsletter say?")
    assert "old-newsletter" not in listed(k)                                      # proves the search is what found it above
    assert k["coverage"]["semantic_search"] == "unavailable" and k["coverage"]["complete"] is False
    out = sb.service.ask(USER, "what did the rosebush trimming newsletter say?")
    assert "may not have looked at all of your older mail" in out["answer"]


def test_a_sender_named_in_the_question_is_found_in_the_full_index(sb, monkeypatch):
    add_letter(sb, "old-bank", "Lakeview Credit Union", "other", "A note about your membership", received="2024-06-01")
    fillers(sb, 45)
    monkeypatch.setattr(sb.deps.chroma, "query", lambda *a, **k: [])
    k = sb.service.retrieval.knowledge(USER, "Did Lakeview Credit Union write to me?")
    assert "old-bank" in listed(k)


def test_recall_does_not_depend_on_the_prompt_budget(sb, monkeypatch):
    add_letter(sb, "old-newsletter", "Garden Society", "other", "Rosebush trimming newsletter from the Zanzibar gardening society", received="2025-01-05")
    fillers(sb, 45)
    for budget in (3, 10, 40):
        monkeypatch.setattr(retrieval, "MAX_DOCS", budget)
        k = sb.service.retrieval.knowledge(USER, "what did the rosebush trimming newsletter say?")
        assert "old-newsletter" in listed(k) and len(k["documents"]) <= budget
        assert k["coverage"]["documents_omitted"] == 46 - len(k["documents"])


def test_every_old_letter_in_a_topic_is_listed_not_just_the_newest_few(sb):
    for i in range(8):
        add_letter(sb, f"bill-{i}", f"Utility {i}", "bill", f"Utility {i} amount due", received=f"2025-0{i + 1}-01")
    fillers(sb, 45)
    k = sb.service.retrieval.knowledge(USER, "what bills do I have?")
    assert {f"bill-{i}" for i in range(8)} <= listed(k)


def test_a_small_archive_is_reported_complete_and_answers_get_no_caveat(sb):
    add_letter(sb, "only", "City Electric", "bill", "Electric bill $10.00", amounts=["$10.00"])
    k = sb.service.retrieval.knowledge(USER, "what bills do I have?")
    assert k["coverage"]["complete"] is True and k["coverage"]["documents_omitted"] == 0
    assert "may not have looked" not in sb.service.ask(USER, "do I have any garden letters?")["answer"]


def test_other_peoples_letters_never_enter_the_listing(sb):
    add_letter(sb, "mine", "My Bank", "bank_statement", "my statement")
    add_letter(sb, "theirs", "Their Bank", "bank_statement", "their statement", user="someone-else")
    assert listed(sb.service.retrieval.knowledge(USER, "bank statement")) == {"mine"}


# ---- calendar events ---------------------------------------------------------------------------------------------------------------
@pytest.mark.double("a real model may judge a dentist visit not to be a doctor appointment (the retrieval half is checked separately)")
def test_a_future_visit_after_sixty_past_visits_is_still_found(sb):
    for i in range(60):
        add_event(sb, f"Old visit {i}", f"2025-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}")
    add_event(sb, "Dentist next month", "2026-04-01")
    k = sb.service.retrieval.knowledge(USER, "when is my next appointment?")
    assert any(e["title"] == "Dentist next month" for e in k["events"]) and len(k["events"]) <= 60
    assert k["coverage"]["events_total"] == 61 and k["coverage"]["events_omitted_past"] >= 1 and k["coverage"]["complete"] is False
    assert "Dentist next month" in sb.service.ask(USER, "when is my next doctor appointment?")["answer"]


def test_upcoming_events_come_first_when_there_are_too_many_of_both(sb):
    for i in range(70):
        add_event(sb, f"Soon {i}", f"2026-04-{(i % 27) + 1:02d}")
        add_event(sb, f"Before {i}", f"2025-05-{(i % 27) + 1:02d}")
    k = sb.service.retrieval.knowledge(USER, "when is my next appointment?")
    titles = [e["title"] for e in k["events"]]
    assert sum(t.startswith("Soon") for t in titles) > sum(t.startswith("Before") for t in titles) and len(titles) == 60
    assert k["coverage"]["events_omitted_upcoming"] + k["coverage"]["events_omitted_past"] == 140 - 60


def test_a_question_about_the_past_gets_the_recent_past_first(sb):
    for i in range(70):
        add_event(sb, f"Soon {i}", f"2026-04-{(i % 27) + 1:02d}")
        add_event(sb, f"Before {i}", f"2025-05-{(i % 27) + 1:02d}")
    k = sb.service.retrieval.knowledge(USER, "what appointments did I have last year?")
    titles = [e["title"] for e in k["events"]]
    assert sum(t.startswith("Before") for t in titles) > sum(t.startswith("Soon") for t in titles)


def test_an_entry_from_a_scam_letter_outside_the_listing_still_does_not_count_as_a_bill(sb):
    add_letter(sb, "scam", "Lottery Prize Office", "suspicious", "You won! Pay a fee", received="2024-01-01")
    add_event(sb, "Pay lottery fee", "2026-03-20", owner="scam", amount="$500.00")
    add_letter(sb, "real", "City Electric", "bill", "Electric bill $10.00", amounts=["$10.00"], received="2026-03-01")
    add_event(sb, "Pay City Electric bill", "2026-03-25", owner="real", amount="$10.00")
    fillers(sb, 45, category="advertisement")
    k = sb.service.retrieval.knowledge(USER, "what bills are due?")
    lottery = next(e for e in k["events"] if e["title"] == "Pay lottery fee")
    assert lottery["from_category"] == "suspicious"
    answer = sb.service.ask(USER, "what bills are due?")["answer"]
    assert "lottery" not in answer.lower() and "$10.00" in answer


@pytest.mark.double("asserts the double's answer wording")
def test_the_older_bill_count_is_not_understated_when_old_events_were_cut(sb):
    for i in range(80):
        add_event(sb, f"Pay bill {i}", f"2025-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}", amount=f"${i + 1}.00")
    add_event(sb, "Pay upcoming", "2026-04-01", amount="$9.00")
    answer = sb.service.ask(USER, "what bills are due?")["answer"]
    assert "At least" in answer and "$9.00" in answer


def test_the_answer_model_is_told_what_was_left_out(sb):
    from mailassistant.llm import ScriptedLLM
    from mailassistant.llm_offline import RuleBasedLLM
    seen = {}

    def answer(payload):
        seen.update(payload)
        return {"answer": "You have no other letters.", "source_refs": [], "confident": True}

    llm = ScriptedLLM({"answer": answer, **{r: (lambda p, r=r: getattr(RuleBasedLLM(), f"_{r}")(p, None)) for r in ("extract", "respond")}})
    box = build_sandbox(llm=llm)
    box.deps.today = lambda: TODAY
    fillers(box, 45)
    out = box.service.ask(USER, "do I have any letters about taxes?")
    assert seen["knowledge"]["coverage"]["complete"] is False and seen["knowledge"]["coverage"]["documents_omitted"] == 5
    assert out["answer"].endswith("so please ask your care team to check.")        # "no other letters" is not claimed as exhaustive


def test_the_letter_behind_a_listed_calendar_entry_is_listed_too_even_when_it_is_old(sb):
    add_letter(sb, "old-visit", "Dr. Lee", "other", "Reminder from Dr. Lee", received="2024-02-01")
    add_event(sb, "Visit Dr. Lee", "2026-03-30", owner="old-visit")
    fillers(sb, 45)
    k = sb.service.retrieval.knowledge(USER, "what is on my calendar?")
    (ev,) = [e for e in k["events"] if e["title"] == "Visit Dr. Lee"]
    assert ev["from_document"] and "old-visit" in listed(k)


def test_when_past_entries_must_be_cut_the_most_recent_ones_are_kept(sb):
    for i in range(100):
        add_event(sb, f"Past {i:03d}", f"2025-{i // 28 + 1:02d}-{i % 28 + 1:02d}")        # Past 000 is the oldest, Past 099 the newest
    add_event(sb, "Future one", "2026-04-01")
    k = sb.service.retrieval.knowledge(USER, "when is my next appointment?")
    kept = sorted(e["title"] for e in k["events"] if e["title"].startswith("Past"))
    assert kept == [f"Past {i:03d}" for i in range(100 - len(kept), 100)] and 0 < len(kept) < 100
