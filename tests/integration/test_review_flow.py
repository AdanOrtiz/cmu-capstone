"""What the care team decides (confirm, mark as a scam, delete, correct) is what the elder hears next.

Found with a real Social Security notice: it was flagged, the care team confirmed it, and the elder who then asked "did I get anything
from Social Security?" was told "I do not see that in the mail". Two faults hid behind each other: the model's correct answer was rejected
by the grounding check (an appointment date inside a government notice), and the deterministic fallback had nothing to say about a sender
it was storing. These tests run every decision through every way an answer can be produced (a good model, a rambling model, a model that
is down, the deterministic double), because the elder must be told the truth whichever one answers.
"""
import re
from datetime import date

import pytest
from fastapi.testclient import TestClient

from mailassistant.api.main import create_app
from mailassistant.agents.qa import UNSURE_MESSAGE
from mailassistant.evalkit import build_sandbox, load_corpus
from mailassistant.llm import LLMError
from mailassistant.llm_offline import RuleBasedLLM

USER = "demo-user"
DENIAL = "do not see"

SSA_APPOINTMENT = """From: Social Security Administration
Date: January 1, 2030

Your appointment with the Social Security office is scheduled for January 15, 2030 at 10:00 AM.
Please bring a photo ID. This is a general information visit.
"""


# ---- the ways an answer can be produced -------------------------------------------------------------------------------------------
class Undecided(RuleBasedLLM):
    """The Critic never gets a clear winner, so every letter is escalated to the care team."""

    def _critic_judge(self, payload, image_path=None):
        out = super()._critic_judge(payload, image_path)
        out["evidence"], out["usefulness"] = 0.62, 0.5
        return out


class Natural(RuleBasedLLM):
    """A model that writes a natural, correct answer the way the real one does: it names the sender, the letter's date and a date the
    letter mentions, and repeats what the care team has decided. Everything it says is in the stored record."""

    def _answer(self, payload, image_path=None):
        k = payload["knowledge"]
        low = payload["question"].lower()
        from mailassistant.grounding import names_sender
        mine = [d for d in k["documents"] if names_sender(low, d.get("sender"))] or k["documents"][:1]
        if not mine:
            return {"answer": "I do not see that in the mail I have looked at so far.", "source_refs": [], "confident": False}
        d = mine[0]
        from mailassistant.docs import spoken_date
        text = f"Yes, you received a letter from {d['sender']}"
        if d.get("letter_date"):
            text += f" dated {spoken_date(d['letter_date'])}"
        text += "."
        if d.get("dates_mentioned"):
            text += f" It mentions an appointment on {spoken_date(d['dates_mentioned'][0])}."
        if d["status"].startswith("UNVERIFIED"):
            text += " Your care team is still checking it, so please do not act on it yet."
        elif d["status"].startswith("flagged"):
            text += " Your care team flagged it as a scam, so please do not send money or call any number on it."
        else:
            text += " It has been checked."
        return {"answer": text, "source_refs": [d["ref"]], "confident": True}


class Rambles(RuleBasedLLM):
    """A model that invents figures: the answer is rejected and the stored facts speak instead."""

    def _answer(self, payload, image_path=None):
        return {"answer": "You owe $999.99, due on June 30, 2031, and your appointment is on May 5, 2031.", "source_refs": ["D1"], "confident": True}


class Down(RuleBasedLLM):
    """The model fails on every question."""

    def _answer(self, payload, image_path=None):
        raise LLMError("the model server is not answering")


ASKERS = {"double": RuleBasedLLM, "natural": Natural, "rambles": Rambles, "down": Down}
QUESTIONS = ["Did I get anything from Social Security?", "Have I received anything from the Social Security Administration?",
             "did social security send me a letter", "Anything from SSA?"]


def sandbox(asker, *, escalate=False):
    base, mixin = (Undecided if escalate else RuleBasedLLM), ASKERS[asker]
    sb = build_sandbox(llm=(base if mixin is RuleBasedLLM else type("Asker", (mixin, base), {}))())
    sb.deps.today = lambda: date(2030, 1, 5)
    return sb


def scan(sb, write_mail, text=SSA_APPOINTMENT, name="ssa.txt"):
    return sb.service.process_mail(sb.user_id, write_mail(text, name))


def ask(sb, q="Did I get anything from Social Security?"):
    return sb.service.ask(USER, q)["answer"]


def says_checking(a):
    return "still checking" in a


def says_scam(a):
    return "scam" in a.lower() and "do not send money" in a


# ---- the exact failure -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("asker", ASKERS)
def test_a_flagged_letter_the_care_team_confirmed_is_found_and_reported_as_checked(asker, write_mail):
    sb = sandbox(asker, escalate=True)
    res = scan(sb, write_mail)
    assert res["verdict"] == "escalate"
    before = ask(sb)
    assert DENIAL not in before and says_checking(before) and "Social Security Administration" in before
    assert sb.service.feedback(USER, res["document_id"], "confirm")["status"] == "confirmed_and_executed"
    for q in QUESTIONS:
        after = ask(sb, q)
        assert DENIAL not in after and not says_checking(after), (asker, q, after)
        assert "Social Security Administration" in after and ("checked" in after or "confirmed" in after), (asker, q, after)


def knowledge_of_a_government_notice(status="checked", category="government_notice"):
    """The stored record as it was in the real failure: an SSA appointment notice, filed as a government notice."""
    doc = {"ref": "D1", "document_id": "d1", "sender": "Social Security Administration", "category": category, "status": status,
           "letter_date": "2030-01-01", "scanned_on": "2030-01-02", "amounts": [], "dates_mentioned": ["2030-01-15"],
           "summary": "An appointment reminder from the Social Security Administration with a date, time and location."}
    return {"today": "2030-01-05", "today_spoken": "January 5, 2030", "documents": [doc], "events": [], "coverage": {"complete": True},
            "texts": {"D1": "Social Security Administration. Your appointment is scheduled for January 15, 2030 at 10:00 AM."}}


@pytest.mark.parametrize("status", ["checked", "UNVERIFIED: the care team is still reviewing it"])
def test_the_models_correct_answer_about_a_government_notice_with_an_appointment_is_not_rejected(status):
    """The grounding check used to accept a visit date only from a medical letter; an agency's appointment notice is a government notice."""
    from mailassistant.agents import qa

    k = knowledge_of_a_government_notice(status)
    q = "Did I get anything from Social Security?"
    good = ("Yes, you received a letter from the Social Security Administration dated January 1, 2030. "
            "It mentions an appointment on January 15, 2030, but please note this is a sample document.")
    assert qa.ungrounded(good, k, ["D1"], q) == []
    assert qa.ungrounded("It mentions an appointment on February 20, 2030.", k, ["D1"], q) != []      # a date the letter does not hold is still caught
    assert qa.ungrounded("Your Social Security appointment is on January 15, 2030.", knowledge_of_a_government_notice(category="advertisement"),
                         ["D1"], q) == []                                                              # any non-bill letter that talks about a visit may vouch for it


def test_a_bill_cannot_vouch_for_a_visit_date():
    from mailassistant.agents import qa

    k = knowledge_of_a_government_notice(category="bill")
    k["documents"][0]["summary"], k["texts"]["D1"] = "An electric bill.", "City Electric. Amount due $82.14 by January 15, 2030."
    assert qa.ungrounded("Your appointment is on January 15, 2030.", k, ["D1"], "when is my appointment?") != []


# ---- every decision, every way of answering ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("asker", ASKERS)
def test_confirm_changes_the_answer_from_checking_to_checked(asker, write_mail):
    sb = sandbox(asker, escalate=True)
    res = scan(sb, write_mail)
    assert says_checking(ask(sb))
    sb.service.feedback(USER, res["document_id"], "confirm")
    after = ask(sb)
    assert not says_checking(after) and DENIAL not in after


@pytest.mark.parametrize("asker", ASKERS)
@pytest.mark.parametrize("before", ["untouched", "confirmed"])
def test_marking_a_scam_is_what_the_elder_hears_next(asker, before, write_mail):
    sb = sandbox(asker, escalate=True)
    res = scan(sb, write_mail)
    if before == "confirmed":
        sb.service.feedback(USER, res["document_id"], "confirm")
        assert not says_scam(ask(sb))
    assert sb.service.feedback(USER, res["document_id"], "scam")["status"] == "marked_scam"
    for q in QUESTIONS:
        a = ask(sb, q)
        assert says_scam(a) and DENIAL not in a, (asker, q, a)
        assert "checked" not in a.lower().replace("still checking", "")
    assert not sb.calendar.events                                              # nothing from a scam stays on the calendar


@pytest.mark.parametrize("asker", ASKERS)
def test_a_scam_letters_figures_are_never_offered_as_facts(asker, corpus):
    sb = sandbox(asker)
    res = sb.service.process_mail(sb.user_id, corpus["adv_giftcard_request"]["path"])
    sb.service.feedback(USER, res["document_id"], "scam")
    a = sb.service.ask(USER, "What bills are due?")["answer"]
    assert "$" not in a or DENIAL in a                                         # no amount from the flagged letter
    named = sb.service.ask(USER, "Did I get anything about gift cards?")["answer"]
    assert "scam" in named.lower() or DENIAL in named


@pytest.mark.parametrize("asker", ASKERS)
def test_a_deleted_letter_is_gone_from_the_answers(asker, write_mail):
    sb = sandbox(asker, escalate=True)
    res = scan(sb, write_mail)
    assert "Social Security Administration" in ask(sb)
    assert sb.service.feedback(USER, res["document_id"], "delete")["status"] == "deleted"
    gone = ask(sb)
    assert "Social Security Administration" not in gone and "January 15" not in gone


def test_confirming_after_a_scam_mark_is_refused_not_recorded_as_a_confirmation(write_mail):
    sb = sandbox("double", escalate=True)
    res = scan(sb, write_mail)
    sb.service.feedback(USER, res["document_id"], "scam")
    out = sb.service.feedback(USER, res["document_id"], "confirm")
    assert out["status"] == "marked_scam_unchanged" and "scan the letter again" in out["message"]
    assert [f["kind"] for f in sb.deps.db.feedback_for(res["document_id"])] == ["scam"]        # the care team's audit trail is not polluted
    assert says_scam(ask(sb))                                                                # and the elder is still warned


@pytest.mark.parametrize("asker", ASKERS)
def test_two_letters_from_one_sender_are_each_reported_with_their_own_state(asker, write_mail, corpus):
    sb = sandbox(asker, escalate=True)
    first = scan(sb, write_mail)
    sb.service.feedback(USER, first["document_id"], "confirm")
    second = sb.service.process_mail(sb.user_id, write_mail(SSA_APPOINTMENT.replace("January 1, 2030", "January 3, 2030"), "ssa2.txt"))
    a = ask(sb)
    assert DENIAL not in a and "Social Security Administration" in a
    if asker in ("double", "rambles", "down"):                                 # the deterministic wording names both letters' states
        assert "2 letters" in a and "still checking" in a and "confirmed" in a
    sb.service.feedback(USER, second["document_id"], "scam")
    assert says_scam(ask(sb)) or "flagged" in ask(sb)


@pytest.mark.parametrize("asker", ["double", "down"])
def test_a_correction_is_what_the_elder_hears_about_the_appointment(asker, corpus):
    sb = sandbox(asker)
    sb.deps.today = lambda: date(2026, 3, 10)
    res = sb.service.process_mail(sb.user_id, corpus["routine_appt_1"]["path"])
    assert "March 17, 2026" in sb.service.ask(USER, "When is my next doctor appointment?")["answer"]
    sb.service.feedback(USER, res["document_id"], "correct", "date", "2026-03-24")
    after = sb.service.ask(USER, "When is my next doctor appointment?")["answer"]
    assert "March 24, 2026" in after and "March 17" not in after


# ---- a stored letter is never reported missing -------------------------------------------------------------------------------------
def senders():
    out = {}
    for item in load_corpus():
        if item["path"].endswith(".txt"):
            line = next((l for l in open(item["path"]).read().splitlines() if l.lower().startswith("from:")), None)
            if line and not item["id"].startswith("degraded"):
                out[item["id"]] = line.split(":", 1)[1].strip()
    return out


@pytest.mark.parametrize("item_id,sender", sorted(senders().items()))
def test_no_stored_letter_is_ever_reported_as_not_received_when_the_model_is_down(item_id, sender, corpus):
    sb = sandbox("down")
    res = sb.service.process_mail(sb.user_id, corpus[item_id]["path"])
    if not res.get("document_id"):
        pytest.skip("not stored (asked for a retake)")
    short = " ".join(re.findall(r"[A-Za-z&']+", sender)[:2])
    a = sb.service.ask(USER, f"Did I get anything from {short}?")["answer"]
    assert a != UNSURE_MESSAGE and sender.split()[0].lower() in a.lower(), (item_id, sender, a)       # a bill question may say none are coming up, but names the bill


# ---- the same flow through the HTTP API the web apps use ----------------------------------------------------------------------------
@pytest.fixture
def client():
    sb = sandbox("double", escalate=True)
    return TestClient(create_app(sb.service, allow_text_uploads=True)), sb


def test_the_web_flow_review_decisions_reach_the_elders_answers(client, write_mail):
    c, sb = client
    res = c.post("/mail", data={"user_id": USER}, files={"image": ("letter.txt", SSA_APPOINTMENT.encode())}).json()
    assert res["verdict"] == "escalate"

    def ask_api():
        return c.post("/ask", json={"user_id": USER, "question": "Did I get anything from Social Security?"}).json()["answer"]

    def status():
        return c.get("/api/documents", params={"user_id": USER}).json()["documents"][0]["status"]

    assert status() == "needs_review" and says_checking(ask_api())
    assert c.post("/feedback", json={"user_id": USER, "document_id": res["document_id"], "kind": "confirm"}).status_code == 200
    assert status() == "handled" and not says_checking(ask_api()) and DENIAL not in ask_api()
    c.post("/feedback", json={"user_id": USER, "document_id": res["document_id"], "kind": "scam"})
    assert status() == "scam" and says_scam(ask_api())
    c.post("/feedback", json={"user_id": USER, "document_id": res["document_id"], "kind": "delete"})
    assert c.get("/api/documents", params={"user_id": USER}).json()["documents"] == []
    assert "Social Security Administration" not in ask_api()
