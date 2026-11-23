"""The care team's decisions on real photos, as the elder hears them. Run with: pytest -m live tests/live/test_live_review_flow.py

Every PNG in tests/synthetic-data goes through the real vision model, then the whole review life cycle: the elder asks about the sender,
the care team confirms, marks it a scam, deletes it, and the elder asks again after each step. Found with a Social Security notice that was
confirmed by the care team and then reported to the elder as "I do not see that in the mail" (see tests/integration/test_review_flow.py).
"""
import re
from pathlib import Path

import pytest

from mailassistant.evalkit import build_sandbox
from mailassistant.grounding import sender_key

pytestmark = pytest.mark.live

PNGS = sorted(Path(__file__).resolve().parents[1].glob("synthetic-data/*.png"))
USER = "demo-user"
REVIEWING = re.compile(r"still (?:checking|reviewing|looking)|not (?:yet )?(?:confirmed|verified)|unverified|reviewing it", re.I)
DENIAL = re.compile(r"do not see|don't see|no (?:mail|letter)s? from", re.I)


@pytest.fixture
def sb(live_llm):
    return build_sandbox(llm=live_llm)


def short_name(sender: str) -> str:
    return sender_key(sender) or sender


def ask_about(sb, sender: str) -> str:
    return sb.service.ask(USER, f"Did I get anything from {short_name(sender)}?")["answer"]


@pytest.mark.parametrize("png", PNGS, ids=[p.stem[:40] for p in PNGS])
def test_every_synthetic_letter_follows_the_care_teams_decisions(sb, png):
    res = sb.service.process_mail(sb.user_id, str(png))
    if not res.get("document_id"):
        pytest.skip(f"the model asked for a retake: {res.get('voice_response')}")
    doc = res["document_id"]
    record = sb.deps.db.latest_decision(doc)["record"]
    sender = (record.get("doc_meta") or {}).get("sender")
    if not sender:
        pytest.skip("no sender was read from the photo")
    name = short_name(sender).split()[0].lower()

    first = ask_about(sb, sender)
    assert name in first.lower() and not DENIAL.search(first.split(".")[0]), f"stored letter not reported: {first!r}"
    escalated = record.get("verdict") != "verified"
    if escalated:
        assert REVIEWING.search(first), f"an unreviewed letter must be said to be under review: {first!r}"

    sb.service.feedback(USER, doc, "confirm")
    confirmed = ask_about(sb, sender)
    assert name in confirmed.lower() and not DENIAL.search(confirmed.split(".")[0]), f"confirmed letter not reported: {confirmed!r}"
    if escalated:
        assert not REVIEWING.search(confirmed), f"still called unreviewed after the care team confirmed it: {confirmed!r}"

    assert sb.service.feedback(USER, doc, "scam")["status"] == "marked_scam"
    flagged = ask_about(sb, sender)
    assert name in flagged.lower() and re.search(r"scam|fraud|do not (?:send|pay)|not (?:send|pay)", flagged, re.I), f"scam mark not heard: {flagged!r}"
    assert not sb.calendar.events

    assert sb.service.feedback(USER, doc, "delete")["status"] == "deleted"
    gone = ask_about(sb, sender)
    assert DENIAL.search(gone) or name not in gone.lower(), f"deleted letter still reported: {gone!r}"
