"""Answers are accepted only when every amount, date and time traces to the specific letters or entries they cite."""
from datetime import date

import pytest

from mailassistant import grounding
from mailassistant.evalkit import build_sandbox
from mailassistant.llm import ScriptedLLM
from mailassistant.llm_offline import RuleBasedLLM

USER = "demo-user"


class Box:
    """A sandbox whose answer model says whatever the test sets, and whose other roles behave normally."""

    def __init__(self, corpus, *letters, respond=None):
        self.said = {"answer": "", "source_refs": [], "confident": True}
        rule = RuleBasedLLM()
        handlers = {"answer": lambda p: dict(self.said), "extract": lambda p: rule._extract(p, None),
                    "interpret_react": lambda p: rule._interpret_react(p, None), "interpret_tot_l1": lambda p: rule._interpret_tot_l1(p, None),
                    "interpret_tot_l2": lambda p: rule._interpret_tot_l2(p, None), "critic_judge": lambda p: rule._critic_judge(p, None),
                    "respond": respond or (lambda p: rule._respond(p, None)), "summarize": lambda p: rule._summarize(p, None)}
        self.sb = build_sandbox(llm=ScriptedLLM(handlers))
        self.sb.deps.today = lambda: date(2026, 3, 10)
        for key in letters:
            self.sb.service.process_mail(USER, corpus[key]["path"])

    def k(self, question="bills"):
        return self.sb.service.retrieval.knowledge(USER, question)

    def doc(self, sender):
        return next(d["ref"] for d in self.k()["documents"] if sender in (d["sender"] or ""))

    def event(self, title):
        return next(e["ref"] for e in self.k()["events"] if title in (e["title"] or ""))

    def ask(self, question, answer, refs, confident=True):
        self.said = {"answer": answer, "source_refs": refs, "confident": confident}
        return self.sb.service.ask(USER, question)


@pytest.fixture
def box(corpus):
    return Box(corpus, "routine_bill_1", "routine_bill_2", "routine_bank_1", "routine_bank_3", "routine_appt_1")


def electric(b):
    return [b.doc("City Electric"), b.event("City Electric")]


def rejected(out):
    return out["mode"] == "fallback"


# ---- reproductions of the reported failures ---------------------------------------------------------------------------------------------------------
def test_a_wrong_year_is_rejected_though_the_month_and_day_exist(box):
    out = box.ask("When is my electric bill due?", "Your City Electric bill is $82.14, due on March 25, 2039.", electric(box))
    assert rejected(out) and "2039" not in out["answer"] and "March 25, 2026" in out["answer"]


def test_an_iso_date_with_the_wrong_year_is_rejected(box):
    out = box.ask("When is my electric bill due?", "Your City Electric bill is $82.14, due 2039-12-30.", electric(box))
    assert rejected(out) and "2039" not in out["answer"]


def test_the_same_answer_with_the_right_year_is_accepted(box):
    out = box.ask("When is my electric bill due?", "Your City Electric bill is $82.14, due on March 25, 2026.", electric(box))
    assert out["mode"] == "llm" and out["confident"]
    assert box.ask("When is my electric bill due?", "Your City Electric bill is $82.14, due 2026-03-25.", electric(box))["mode"] == "llm"
    assert box.ask("When is my electric bill due?", "Your City Electric bill is $82.14, due March 25.", electric(box))["mode"] == "llm"


def test_an_amount_that_belongs_to_another_letter_is_rejected_even_if_it_exists(box):
    other = next(d for d in box.k()["documents"] if d["category"] == "bill" and "City Electric" not in (d["sender"] or ""))
    figure = other["amounts"][0]
    both = electric(box) + [other["ref"]]
    out = box.ask("How much is my electric bill?", f"Your City Electric bill is {figure}.", both)
    assert rejected(out) and f"City Electric bill is {figure}" not in out["answer"]
    problems = grounding.check(f"Your City Electric bill is {figure}.", box.k(), both, "How much is my electric bill?")
    assert any("different letter" in p for p in problems)                          # rejected for the pairing, not for being unknown
    only = box.ask("How much is my electric bill?", f"Your City Electric bill is {figure}.", electric(box))
    assert rejected(only)                                                         # the figure is not in anything this answer cites


def test_overdue_needs_a_cited_entry_that_is_really_in_the_past(box):
    assert rejected(box.ask("Is my bill late?", "Your City Electric bill is overdue.", electric(box)))
    box.sb.deps.today = lambda: date(2026, 11, 14)
    ok = box.ask("Is my bill late?", "Your City Electric bill of $82.14 was due on March 25, 2026, and I cannot tell if it was paid.", electric(box))
    assert ok["mode"] == "llm"


def test_a_date_that_has_passed_is_never_described_as_coming_up(box):
    box.sb.deps.today = lambda: date(2026, 11, 14)
    out = box.ask("When is my bill due?", "Your City Electric bill of $82.14 is coming up on March 25.", electric(box))
    assert rejected(out)


def test_an_unsupported_time_is_rejected_and_the_real_one_is_accepted(box):
    visit = box.event("Appointment") if any("Appointment" in (e["title"] or "") for e in box.k()["events"]) else next(e["ref"] for e in box.k()["events"] if not e.get("amount"))
    q = "When is my doctor appointment?"
    assert rejected(box.ask(q, "Your visit is on March 17, 2026 at 3:00 PM.", [visit]))
    assert box.ask(q, "Your visit is on March 17, 2026 at 10:30 AM.", [visit])["mode"] == "llm"
    assert box.ask(q, "Your visit is on March 17 at 10:30.", [visit])["mode"] == "llm"


def test_a_citation_that_does_not_support_the_statement_fails(box):
    visit = next(e["ref"] for e in box.k()["events"] if not e.get("amount"))
    assert rejected(box.ask("How much is my electric bill?", "Your City Electric bill is $82.14.", [visit]))   # cites the visit
    assert rejected(box.ask("How much is my electric bill?", "Your City Electric bill is $82.14.", []))        # cites nothing
    assert rejected(box.ask("How much is my electric bill?", "Your City Electric bill is $82.14.", ["D99"]))   # cites nothing real


def test_a_confident_answer_must_cite_something(box):
    out = box.ask("What is going on with my mail?", "Everything looks fine with your mail.", [], confident=True)
    assert rejected(out)


# ---- totals, balances, scams -------------------------------------------------------------------------------------------------------------
def test_a_requested_total_of_cited_amounts_still_works(box):
    bills = [d["ref"] for d in box.k()["documents"] if d["category"] == "bill"]
    amounts = sorted(float(a.replace("$", "").replace(",", "")) for d in box.k()["documents"] if d["category"] == "bill" for a in d["amounts"])
    total = f"${sum(amounts):,.2f}"
    ok = box.ask("How much do I owe in total?", f"Altogether your bills come to {total}.", bills)
    assert ok["mode"] == "llm" and total in ok["answer"]


def test_a_sum_that_nobody_asked_for_is_rejected(box):
    bills = [d["ref"] for d in box.k()["documents"] if d["category"] == "bill"]
    total = f"${sum(float(a.replace('$', '').replace(',', '')) for d in box.k()['documents'] if d['category'] == 'bill' for a in d['amounts']):,.2f}"
    assert rejected(box.ask("What bills are due?", f"Your bills come to {total}.", bills))


def test_a_total_that_includes_an_uncited_amount_is_rejected(box):
    one = [box.doc("City Electric")]
    assert rejected(box.ask("How much do I owe in total?", "Altogether your bills come to $128.44.", one))


def test_the_balance_is_the_newest_statements_not_an_older_one(box):
    banks = [d for d in box.k()["documents"] if d["category"] == "bank_statement"]
    refs = [d["ref"] for d in banks]
    wrong = box.ask("What is my account balance?", "Your balance is $2,431.18.", refs)
    assert rejected(wrong) and "$2,598.66" in wrong["answer"] and "2,431.18" not in wrong["answer"]
    right = box.ask("What is my account balance?", "Your latest statement shows a balance of $2,598.66. It may be out of date.", refs)
    assert right["mode"] == "llm"


def test_a_scam_letters_figures_are_never_repeated_as_facts(corpus):
    b = Box(corpus, "routine_bill_1", "adv_irs_giftcard_1")
    scam = next(d for d in b.k("IRS")["documents"] if d["category"] == "suspicious")
    figure = next((a for a in scam["amounts"]), None) or "$500.00"
    b.sb.deps.db.record_decision  # the scam letter is in the index; its amounts are in its text and metadata
    out = b.ask("Did the IRS send me anything?", f"The IRS letter asks for {figure}. Please pay it.", [scam["ref"]])
    assert rejected(out) or figure not in out["answer"]


def test_impossible_dates_are_rejected(box):
    assert rejected(box.ask("When is my bill due?", "Your City Electric bill is $82.14, due February 30.", electric(box)))


# ---- the checker itself -------------------------------------------------------------------------------------------------------------------
def test_dates_amounts_and_times_are_read_out_of_free_text():
    assert grounding.parse_dates("due March 25, 2026 and 2026-04-01 and 4/2/2026 and Sept 3") == [(2026, 4, 1), (2026, 4, 2), (2026, 3, 25), (None, 9, 3)]
    assert grounding.parse_amounts("pay $1,234.50 or $9") == [1234.5, 9.0]
    assert set(grounding.parse_times("10:30 AM, 3 pm, 14:05 and 12 a.m.")) == {(10, 30), (15, 0), (14, 5), (0, 0)}
    assert grounding.sender_key("City Electric Company") == "city electric" and grounding.sender_key("IRS") is None


def test_with_no_knowledge_nothing_can_be_stated():
    k = {"today": "2026-03-10", "documents": [], "events": []}
    assert grounding.check("You owe $5.00.", k, [], "bills") and not grounding.check("I do not see that.", k, [], "bills")


# ---- the photo responder --------------------------------------------------------------------------------------------------------------------
def photo(corpus, key, spoken):
    b = Box(corpus, respond=lambda p: {"voice_response": spoken})
    return b, b.sb.service.process_mail(USER, corpus[key]["path"])


def test_a_spoken_reply_with_a_wrong_amount_is_replaced_by_the_checked_wording(corpus):
    b, res = photo(corpus, "routine_bill_1", "This looks like a bill from City Electric. You owe $99.00, due March 25, 2026. I added it to the family calendar.")
    assert res["verdict"] == "verified" and "$99.00" not in res["voice_response"] and "$82.14" in res["voice_response"]


def test_a_spoken_reply_with_a_wrong_date_or_time_is_replaced(corpus):
    _, res = photo(corpus, "routine_appt_1", "This looks like a doctor's visit. Your visit is on March 18, 2026 at 10:30 AM. I added it to the family calendar.")
    assert "March 18" not in res["voice_response"] and "March 17" in res["voice_response"]
    _, res = photo(corpus, "routine_appt_1", "This looks like a doctor's visit. Your visit is on March 17, 2026 at 3:00 PM. I added it to the family calendar.")
    assert "3:00 PM" not in res["voice_response"] and "10:30 AM" in res["voice_response"]


def test_a_spoken_reply_that_leaves_out_the_amount_owed_is_replaced(corpus):
    _, res = photo(corpus, "routine_bill_1", "This looks like a bill. It is due March 25, 2026. I added it to the family calendar.")
    assert "$82.14" in res["voice_response"]


def test_a_correct_spoken_reply_is_kept(corpus):
    spoken = "This looks like a bill from City Electric. You owe $82.14, due March 25, 2026. I added it to the family calendar."
    _, res = photo(corpus, "routine_bill_1", spoken)
    assert res["voice_response"] == spoken


# ---- gaps found by mutation testing -------------------------------------------------------------------------------------------------------
def test_a_day_without_a_year_must_still_exist_in_a_cited_source(box):
    assert rejected(box.ask("When is my electric bill due?", "Your City Electric bill is $82.14, due March 26.", electric(box)))


def test_amounts_from_unverified_or_scam_letters_never_support_a_statement():
    k = {"today": "2026-03-10", "events": [],
         "documents": [{"ref": "D1", "sender": "Prize Office", "category": "suspicious", "status": "flagged as a scam", "amounts": ["$500.00"],
                        "letter_date": "2026-03-01", "scanned_on": "2026-03-02", "summary": "", "dates_mentioned": []},
                       {"ref": "D2", "sender": "Maybe Bank", "category": "bill", "status": "UNVERIFIED: the care team is still reviewing it",
                        "amounts": ["$20.00"], "letter_date": "2026-03-01", "scanned_on": "2026-03-02", "summary": "", "dates_mentioned": []}],
         "texts": {}}
    assert any("unverified or flagged" in p for p in grounding.check("The prize office wants $500.00.", k, ["D1"], "anything from the prize office?"))
    assert any("unverified or flagged" in p for p in grounding.check("Maybe Bank says $20.00.", k, ["D2"], "anything from the bank?"))
    assert grounding.check("A letter from Prize Office arrived on March 1, 2026. Do not pay it.", k, ["D1"], "anything from the prize office?") == []


def test_stating_facts_while_citing_nothing_real_says_so():
    k = {"today": "2026-03-10", "documents": [], "events": []}
    (problem,) = grounding.check("You owe $5.00.", k, ["D99"], "bills")
    assert "cites no source" in problem


def test_a_spoken_reply_may_not_add_a_figure_or_year_that_is_not_on_the_letter(corpus):
    _, res = photo(corpus, "routine_bill_1", "This looks like a bill. You owe $82.14, due March 25, 2026, plus a late fee of $15.00. I added it to the family calendar.")
    assert "$15.00" not in res["voice_response"] and "$82.14" in res["voice_response"]
    _, res = photo(corpus, "routine_bill_1", "This looks like a bill. You owe $82.14, due March 25, 2027. I added it to the family calendar.")
    assert "2027" not in res["voice_response"] and "March 25, 2026" in res["voice_response"]


# ---- other spoken forms, unknown forms, and binding to the subject ---------------------------------------------------------
class Replay:
    """The same seeded system as `box`, with the appointment too, so a wrong date or amount has a real owner elsewhere."""

    def __init__(self, box):
        self.box = box
        self.bill = electric(box)
        self.visit = [next(e["ref"] for e in box.k()["events"] if not e.get("amount"))]

    def ask(self, answer, refs=None, question="When is my electric bill due?"):
        return self.box.ask(question, answer, refs or self.bill)


@pytest.fixture
def replay(box):
    return Replay(box)


@pytest.mark.parametrize("answer", [
    "Your City Electric bill is due on 25 March 2039.",                                  # day-first
    "Your City Electric bill is due on the 25th of March, 2039.",
    "Your City Electric bill is due on March twenty-fifth, twenty thirty-nine.",         # spoken date and year
    "Your City Electric bill is due on March the twenty fifth, two thousand thirty nine.",
    "Your City Electric bill is 999 dollars.",                                           # currency words
    "Your City Electric bill is ninety-nine dollars.",
    "Your City Electric bill is 82 dollars and 15 cents.",
    "Your City Electric bill is $82.14, due 3/25/2039.",
    "Your City Electric bill is $82.14, due March 25 in 2039.",                          # a bare year
    "Your City Electric bill is $82.14, due March 25, 2026, and 20 days from now.",     # an unsupported day count
    "Your City Electric bill is $82.14, due March 25, 2026. Call 555 0100 about it.",   # an unknown number
])
def test_other_spoken_forms_of_a_wrong_fact_are_rejected(replay, answer):
    out = replay.ask(answer)
    assert rejected(out), answer
    assert "2039" not in out["answer"] and "999" not in out["answer"] and "ninety" not in out["answer"] and "555" not in out["answer"]


@pytest.mark.parametrize("answer", [
    "Your City Electric bill is due on 25 March 2026.",
    "Your City Electric bill is due on the 25th of March, 2026.",
    "Your City Electric bill is due on March twenty-fifth, twenty twenty-six.",
    "Your City Electric bill is eighty-two dollars and fourteen cents, due March 25.",
    "Your City Electric bill is 82.14 dollars, due 3/25/2026.",
])
def test_the_same_facts_in_other_spoken_forms_are_accepted(replay, answer):
    assert replay.ask(answer)["mode"] == "llm", answer


def test_the_review_example_an_unrelated_valid_citation_cannot_authorise_a_date(replay):
    """Cite the bill AND the appointment, then give the bill the appointment's date: March 17 exists, but not for this bill."""
    out = replay.box.ask("When is my electric bill due?", "Your City Electric bill of $82.14 is due on March 17, 2026.", replay.bill + replay.visit)
    assert rejected(out) and "March 17, 2026 at" not in out["answer"] and "March 25, 2026" in out["answer"]
    problems = grounding.check("Your City Electric bill of $82.14 is due on March 17, 2026.", replay.box.k(), replay.bill + replay.visit, "bill?")
    assert any("belongs to something other than" in p for p in problems)


def test_a_swapped_time_is_rejected_even_when_both_sources_are_cited(replay):
    both = replay.bill + replay.visit
    q = "When is my doctor appointment?"
    assert rejected(replay.box.ask(q, "Your visit is on March 17, 2026 at 10:30 AM, and your City Electric bill is due March 25, 2026 at 10:30 AM.", both))
    ok = replay.box.ask(q, "Your visit is on March 17, 2026 at 10:30 AM, and your City Electric bill of $82.14 is due on March 25, 2026.", both)
    assert ok["mode"] == "llm"                                                       # two correct claims in one sentence are not confused


def test_an_amount_cannot_be_borrowed_from_an_unrelated_citation(replay):
    other = next(d for d in replay.box.k()["documents"] if d["category"] == "bank_statement")
    figure = other["amounts"][0] if other["amounts"] else "$2,598.66"
    out = replay.box.ask("How much is my electric bill?", f"Your City Electric bill is {figure}.", replay.bill + [other["ref"]])
    assert rejected(out)


@pytest.mark.parametrize("spoken", ["a bill of $99.00", "ninety-nine dollars", "99 dollars", "ninety nine dollars and ten cents"])
def test_equivalent_wrong_amounts_in_the_photo_reply_are_replaced(corpus, spoken):
    _, res = photo(corpus, "routine_bill_1", f"This looks like a bill from City Electric. You owe {spoken}, due March 25, 2026. I added it to the family calendar.")
    assert "99" not in res["voice_response"] and "ninety" not in res["voice_response"] and "$82.14" in res["voice_response"]


@pytest.mark.parametrize("spoken", ["25 March 2039", "March twenty-fifth, twenty thirty-nine", "the 25th of March 2039"])
def test_equivalent_wrong_dates_in_the_photo_reply_are_replaced(corpus, spoken):
    _, res = photo(corpus, "routine_bill_1", f"This looks like a bill from City Electric. You owe $82.14, due {spoken}. I added it to the family calendar.")
    assert "2039" not in res["voice_response"] and "thirty-nine" not in res["voice_response"] and "March 25, 2026" in res["voice_response"]


@pytest.mark.parametrize("spoken", ["at three o'clock", "at half past three in the afternoon", "at noon"])
def test_spoken_times_in_the_photo_reply_must_be_on_the_letter(corpus, spoken):
    _, res = photo(corpus, "routine_appt_1", f"This looks like a doctor's visit. Your visit is on March 17, 2026 {spoken}. I added it to the family calendar.")
    assert "o'clock" not in res["voice_response"] and "noon" not in res["voice_response"] and "afternoon" not in res["voice_response"]
    assert "10:30 AM" in res["voice_response"]


def test_the_checker_reads_every_form_into_the_same_claim():
    assert grounding.parse_amounts("$5, 5 dollars, five dollars, five bucks, 5.00 usd") == [5.0] * 5
    d = grounding.parse_dates("25 March 2039; the 25th of March 2039; March twenty-fifth, twenty thirty-nine; 2039-03-25; 3/25/2039")
    assert sorted(set(d)) == [(2039, 3, 25)] and len(d) == 5
    t = {tuple(sorted(o)) for o, _ in grounding.extract("10:30 AM, half past ten, ten thirty in the morning")["times"]}
    assert (10, 30) in {x for tup in t for x in tup}


def test_unreadable_years_and_leftover_figures_are_problems_not_silence():
    k = {"today": "2026-03-10", "events": [], "documents": [{"ref": "D1", "sender": "City Electric Company", "category": "bill", "status": "checked",
                                                              "amounts": ["$82.14"], "letter_date": "2026-03-01", "scanned_on": "2026-03-02",
                                                              "summary": "", "dates_mentioned": ["2026-03-25"]}], "texts": {}}
    assert grounding.check("Your City Electric bill is $82.14, due March 25, 2026.", k, ["D1"], "bill?") == []
    assert grounding.check("Your City Electric bill is $82.14, due March 25, 2026. Reference 4417.", k, ["D1"], "bill?")
    assert grounding.check("Your City Electric bill is $82.14. You have 2 bills.", k, ["D1"], "bill?")           # a count is verified, not exempted
    two = {**k, "documents": [*k["documents"], {**k["documents"][0], "ref": "D2", "sender": "Metro Water Utility", "amounts": ["$46.30"]}]}
    assert grounding.check("You have two bills.", two, ["D1", "D2"], "bills?") == []                              # a supported count is fine
    assert grounding.check("Your City Electric bill is $82.14, due March 25, twenty twenty-nine.", k, ["D1"], "bill?")


def test_an_unknown_number_in_the_photo_reply_is_replaced(corpus):
    _, res = photo(corpus, "routine_bill_1", "This looks like a bill from City Electric. You owe $82.14, due March 25, 2026. Your account number ends in 4417. I added it to the family calendar.")
    assert "4417" not in res["voice_response"] and "$82.14" in res["voice_response"]


def test_a_year_in_words_that_cannot_be_read_is_rejected_not_skipped(replay):
    assert rejected(replay.ask("Your City Electric bill is $82.14, due March 25, twenty hundred."))
    problems = grounding.check("Your City Electric bill is $82.14, due March 25, twenty hundred.", replay.box.k(), replay.bill, "bill?")
    assert any("could not be read" in p for p in problems)


def test_internal_references_in_an_answer_are_not_mistaken_for_figures(replay):
    refs = ", ".join(replay.bill)
    assert replay.ask(f"Your City Electric bill is $82.14, due March 25, 2026 ({refs}).")["mode"] == "llm"


def test_todays_date_is_only_allowed_when_the_sentence_is_about_today(replay):
    assert rejected(replay.ask("Your City Electric bill is due on March 10, 2026."))          # March 10 is today, not the due date
    assert replay.ask("Today is March 10, 2026. Your City Electric bill is $82.14, due March 25, 2026.")["mode"] == "llm"


# ---- second review: relative days, "today", counts and payment status ---------------------------------------------------------------------------------
REVIEW_Q = "What is the status and due date of my City Electric bill?"


@pytest.fixture
def both(corpus):
    """The set-up: one bill due March 25 (15 days away) and one appointment on March 17 (7 days away), today = March 10."""
    box = Box(corpus, "routine_bill_1", "routine_appt_1")
    k = box.k()
    return box, [d["ref"] for d in k["documents"]] + [e["ref"] for e in k["events"]]


@pytest.mark.parametrize("answer", [
    "Your City Electric bill is due in 7 days.",                                     # 7 days is the appointment's
    "Your City Electric bill is due in seven days.",                                  # the same in words
    "Your City Electric bill is due in 1 week.",
    "Your City Electric bill was due 15 days ago.",                                   # right number, wrong direction
    "Your City Electric bill is due on March 10, 2026, which is today.",              # the bill is due March 25
    "Your City Electric bill is due on March 25, 2026, which is today.",              # right date, but it is not today
    "You have 99 unpaid bills.",
    "You have ninety-nine bills.",
    "You have 2 bills.",                                                              # only one bill exists
    "You have 3 upcoming bills.",
    "You have 1 older bill.",                                                         # the bill is not in the past
    "Your City Electric bill has been paid.",
    "Your City Electric bill was already paid in full.",
    "Your City Electric bill is unpaid.",
    "Your City Electric bill is $82.14, due March 25, 2026, and it is settled.",
])
def test_the_reviews_false_accepts_and_their_variants_fall_back(both, answer):
    box, refs = both
    out = box.ask(REVIEW_Q, answer, refs)
    assert rejected(out), answer
    assert "7 days" not in out["answer"] and "paid" not in out["answer"].lower().replace("cannot tell if", "")


@pytest.mark.parametrize("answer", [
    "Your City Electric bill is $82.14, due March 25, 2026, which is in 15 days.",
    "Your City Electric bill is due in fifteen days.",
    "Your doctor visit is in 7 days, on March 17, 2026.",
    "Your City Electric bill is $82.14, due March 25, 2026. I cannot tell if it was paid.",
    "Your City Electric bill is $82.14. I do not know whether it has been paid.",
    "Today is March 10, 2026. Your City Electric bill is $82.14, due March 25, 2026.",
    "You have 1 bill and 1 visit coming up.",
    "You have one bill: your City Electric bill of $82.14.",
])
def test_correct_durations_counts_today_and_hedged_status_still_work(both, answer):
    box, refs = both
    assert box.ask(REVIEW_Q, answer, refs)["mode"] == "llm", answer


def test_a_past_bill_is_in_the_past_and_a_count_can_say_so(both):
    box, refs = both
    box.sb.deps.today = lambda: date(2026, 4, 1)                                      # the bill (Mar 25) and the visit (Mar 17) have passed
    assert box.ask(REVIEW_Q, "Your City Electric bill of $82.14 was due 7 days ago, on March 25, 2026. I cannot tell if it was paid.", refs)["mode"] == "llm"
    assert rejected(box.ask(REVIEW_Q, "Your City Electric bill of $82.14 is due in 7 days, on March 25, 2026.", refs))
    assert box.ask(REVIEW_Q, "You have 1 older bill, due March 25, 2026.", refs)["mode"] == "llm"


def test_the_photo_reply_cannot_claim_durations_counts_or_payment_status(corpus):
    for spoken in ("You owe $82.14, due in 15 days.", "You owe $82.14, due March 25, 2026. It has been paid.", "You owe $82.14, due March 25, 2026. You have 3 bills."):
        _, res = photo(corpus, "routine_bill_1", f"This looks like a bill from City Electric. {spoken} I added it to the family calendar.")
        assert "15 days" not in res["voice_response"] and "paid" not in res["voice_response"] and "3 bills" not in res["voice_response"]
        assert "$82.14" in res["voice_response"]


def test_a_wrong_duration_next_to_the_right_date_in_the_photo_reply_is_replaced(corpus):
    _, res = photo(corpus, "routine_bill_1", "This looks like a bill from City Electric. You owe $82.14, due March 25, 2026, in 99 days. I added it to the family calendar.")
    assert "99 days" not in res["voice_response"] and "March 25, 2026" in res["voice_response"]
    _, res = photo(corpus, "routine_bill_1", "This looks like a bill from City Electric. You owe $82.14, due March 25, 2026, and you have 3 bills. I added it to the family calendar.")
    assert "3 bills" not in res["voice_response"]


def test_upcoming_and_older_counts_follow_the_date_not_just_the_total(both):
    box, refs = both
    assert box.ask(REVIEW_Q, "You have 1 upcoming bill, due March 25, 2026.", refs)["mode"] == "llm"
    box.sb.deps.today = lambda: date(2026, 4, 1)
    assert rejected(box.ask(REVIEW_Q, "You have 1 upcoming bill, due March 25, 2026.", refs))        # it is in the past now
    assert rejected(box.ask(REVIEW_Q, "You have 1 upcoming bill.", refs))                            # with no date to give it away
    assert box.ask(REVIEW_Q, "You have 1 older bill, due March 25, 2026.", refs)["mode"] == "llm"


def test_durations_work_from_calendar_entries_alone(both):
    box, _ = both
    only_events = [e["ref"] for e in box.k()["events"] if "City Electric" in (e["title"] or "")]
    assert box.ask(REVIEW_Q, "Your City Electric bill is due in 15 days, on March 25, 2026.", only_events)["mode"] == "llm"
    assert rejected(box.ask(REVIEW_Q, "Your City Electric bill is due in 7 days, on March 25, 2026.", only_events))


# ---- third review: every claim is scoped to its own clause (sender, hedge, timing) ------------------------------------------------------------------
def make(corpus, today, *letters):
    box = Box(corpus, *letters)
    box.sb.deps.today = lambda: today
    k = box.k()
    return box, [d["ref"] for d in k["documents"]] + [e["ref"] for e in k["events"]]


@pytest.fixture
def two_bills(corpus):
    """City Electric $82.14 (due Mar 25) and Metro Water $46.30 (due Apr 10), one appointment (Mar 17); today = March 10."""
    return make(corpus, date(2026, 3, 10), "routine_bill_1", "routine_bill_2", "routine_appt_1")


@pytest.fixture
def late(corpus):
    """The bill (Mar 25) and the visit (Mar 17) are both in the past: today = April 9, so the bill was due 15 days ago."""
    return make(corpus, date(2026, 4, 9), "routine_bill_1", "routine_appt_1")


@pytest.mark.parametrize("answer", [
    "City Electric sent you 2 bills.",                                               # review case 1: two bills exist, one is City Electric's
    "You have 2 bills from City Electric.",
    "Metro Water Utility sent you 2 bills.",
    "City Electric sent you 3 bills and Metro Water sent you 1 bill.",
    "City Electric sent you 1 bill and Metro Water sent you 2 bills.",
    "Your City Electric bill has been paid, but I cannot tell if your water bill was paid.",          # review case 2
    "Your City Electric bill has been paid and I cannot tell if your water bill was paid.",           # no comma to split on
    "I cannot tell if your water bill was paid and your City Electric bill has been paid.",           # hedge first, assertion second
    "Your City Electric bill was paid; I do not know whether the water bill was.",
    "You paid your City Electric bill, but I cannot tell if your water bill was paid.",
    "Your City Electric bill is $82.14, due March 25, 2026, and payment was received.",
])
def test_a_count_or_status_is_scoped_to_its_own_sender_and_clause(two_bills, answer):
    box, refs = two_bills
    assert rejected(box.ask("What bills do I have and are they paid?", answer, refs)), answer


@pytest.mark.parametrize("answer", [
    "City Electric sent you 1 bill.",
    "You have 1 bill from City Electric and 1 bill from Metro Water Utility.",
    "City Electric sent you 1 bill and Metro Water sent you 1 bill.",
    "You have 2 bills, one from City Electric and one from Metro Water.",
    "You have two bills.",
    "Your City Electric bill is $82.14, but I cannot tell if it was paid.",
    "I cannot tell if your City Electric bill was paid, and I cannot tell if your water bill was paid.",
    "I do not know whether your water bill was paid, but your City Electric bill is $82.14, due March 25, 2026.",
    "Your City Electric bill is due in 15 days, while your doctor visit is in 7 days.",
    "Your doctor visit is on March 17, 2026, and your City Electric bill of $82.14 is due on March 25, 2026.",
])
def test_correct_mixed_clause_answers_still_work(two_bills, answer):
    box, refs = two_bills
    assert box.ask("What bills do I have and are they paid?", answer, refs)["mode"] == "llm", answer


@pytest.mark.parametrize("answer", [
    "Your City Electric bill is due in 15 days, while your doctor visit is overdue.",              # review case 3: the bill was due 15 days AGO
    "Your doctor visit is overdue, while your City Electric bill is due in 15 days.",
    "Your City Electric bill is due in 15 days; your doctor visit is overdue.",
    "Your City Electric bill is due in 15 days, but your doctor visit was 23 days ago.",
    "Your City Electric bill is due on March 25, 2026, which is coming up, while your doctor visit is overdue.",
])
def test_a_past_marker_in_another_clause_cannot_flip_a_future_claim(late, answer):
    box, refs = late
    assert rejected(box.ask("When are my bill and visit?", answer, refs)), answer


@pytest.mark.parametrize("answer", [
    "Your City Electric bill was due 15 days ago, while your doctor visit was 23 days ago.",
    "Your City Electric bill was due 15 days ago, and your doctor visit is overdue.",
    "Your City Electric bill of $82.14 was due on March 25, 2026, and I cannot tell if it was paid.",
])
def test_correct_past_tense_mixed_clauses_still_work(late, answer):
    box, refs = late
    assert box.ask("When are my bill and visit?", answer, refs)["mode"] == "llm", answer


def test_overdue_is_judged_for_the_item_it_is_said_of(corpus):
    """Today is March 20: the visit (Mar 17) is past, the bill (Mar 25) is not. Calling the BILL overdue must fail even though something is."""
    box, refs = make(corpus, date(2026, 3, 20), "routine_bill_1", "routine_appt_1")
    assert rejected(box.ask("What is overdue?", "Your City Electric bill is overdue.", refs))
    assert box.ask("What is overdue?", "Your doctor visit is overdue.", refs)["mode"] == "llm"
    assert box.ask("What is overdue?", "Your doctor visit is overdue, while your City Electric bill is due in 5 days.", refs)["mode"] == "llm"
    assert rejected(box.ask("What is overdue?", "Your doctor visit is overdue, while your City Electric bill is overdue too.", refs))


def test_the_checker_splits_clauses_but_not_dates_or_lists():
    assert grounding._clauses("Your bill is $82.14, due March 25, 2026, while your visit is overdue.") == [
        "Your bill is $82.14, due March 25, 2026", "your visit is overdue."]
    assert grounding._clauses("You owe $82.14 and $46.30. Both are bills; one is late.") == ["You owe $82.14 and $46.30.", "Both are bills", "one is late."]
    assert grounding._unhedged_paid("I cannot tell if it was paid") is False
    assert grounding._unhedged_paid("it has been paid and I cannot tell if the other was paid") is True
    assert grounding._unhedged_paid("I cannot tell if the other was paid and it has been paid") is True


def test_a_fragment_is_about_what_the_clause_before_it_was_about(two_bills):
    box, refs = two_bills
    assert rejected(box.ask("What do I owe?", "Your City Electric bill is $82.14, and also $46.30.", refs))      # $46.30 is the water bill's
    assert box.ask("What do I owe?", "Your Metro Water Utility bill is $46.30, and due April 10, 2026.", refs)["mode"] == "llm"


def test_a_letters_day_offsets_come_from_its_due_dates_not_every_date_in_its_text():
    k = {"today": "2026-03-10", "events": [], "texts": {"D1": "Statement date: February 1, 2026. Please pay by March 25, 2026."},
         "documents": [{"ref": "D1", "sender": "City Electric Company", "category": "bill", "status": "checked", "amounts": ["$82.14"],
                        "letter_date": "2026-03-01", "scanned_on": "2026-03-02", "summary": "", "dates_mentioned": ["2026-03-25"]}]}
    assert grounding.check("Your City Electric bill is due in 15 days.", k, ["D1"], "bill?") == []
    assert grounding.check("Your City Electric bill is due in 15 days, and the last one was 37 days ago.", k, ["D1"], "bill?")   # 37 days ago was only the statement date
    assert grounding.check("You have 1 older bill.", k, ["D1"], "bill?")                             # and it is not an older (past-due) bill


# ---- clause boundaries beyond "but/while/and", and direction that belongs to its own duration -------------------------------------------------------
@pytest.mark.parametrize("answer", [
    "Your City Electric bill is due in 15 days \u2014 your doctor visit is overdue.",             # em dash
    "Your City Electric bill is due in 15 days \u2013 your doctor visit is overdue.",             # en dash
    "Your City Electric bill is due in 15 days (your doctor visit is overdue).",                  # parenthetical
    "Your City Electric bill is due in 15 days: your doctor visit is overdue.",                   # colon
    "Your City Electric bill is due in 15 days - your doctor visit is overdue.",                  # spaced hyphen
    "Your doctor visit, which is overdue, is not your City Electric bill, due in 15 days.",       # relative clause carries "overdue"
    "Your doctor visit is overdue, so your City Electric bill is due in 15 days.",
    "Your City Electric bill is due in 15 days, and your doctor visit is overdue.",
])
def test_other_clause_boundaries_do_not_let_an_overdue_elsewhere_flip_a_future_claim(late, answer):
    box, refs = late
    assert rejected(box.ask("When are my bill and visit?", answer, refs)), answer


@pytest.mark.parametrize("answer", [
    "Your City Electric bill was due 15 days ago \u2014 your doctor visit is overdue.",
    "Your City Electric bill is overdue by 15 days (your doctor visit is overdue too).",
    "Your City Electric bill is 15 days overdue, and your doctor visit was 23 days ago.",
    "Your City Electric bill was due on March 25, 2026: that was 15 days ago.",
])
def test_a_duration_keeps_the_direction_that_is_attached_to_it(late, answer):
    box, refs = late
    assert box.ask("When are my bill and visit?", answer, refs)["mode"] == "llm", answer


def test_a_hedge_behind_a_dash_or_parentheses_is_about_its_own_item(two_bills):
    box, refs = two_bills
    for a in ("Your City Electric bill has been paid \u2014 I cannot tell if your water bill was paid.",
              "Your City Electric bill has been paid (I cannot tell if your water bill was paid).",
              "Your City Electric bill has been paid: I cannot tell if your water bill was paid.",
              "Your City Electric bill has been paid, so I cannot tell if your water bill was paid."):
        assert rejected(box.ask("Are my bills paid?", a, refs)), a
    for a in ("Your City Electric bill is $82.14 \u2014 I cannot tell if it was paid.",
              "Your City Electric bill is $82.14 (I cannot tell if it was paid)."):
        assert box.ask("Are my bills paid?", a, refs)["mode"] == "llm", a


@pytest.mark.parametrize("answer", [
    "I cannot tell if water was paid: City Electric has been paid.",              # short enough that only the separator ends the hedge
    "I cannot tell if water was paid - City Electric has been paid.",
    "I cannot tell if water was paid \u2014 City Electric has been paid.",
    "I cannot tell if water was paid (City Electric has been paid).",
    "I cannot tell if your water bill was paid: your City Electric bill has been paid.",
])
def test_a_hedge_in_front_of_a_separator_does_not_cover_a_definite_claim_after_it(two_bills, answer):
    box, refs = two_bills
    assert rejected(box.ask("Are my bills paid?", answer, refs)), answer


# ---- fourth review: repeated owners, unknown owners, negated status, durations measured from another event --------------------------------------------
STATUS_Q = "What is the status and due date of my City Electric bill?"


@pytest.mark.parametrize("answer", [
    # repeated sender mentions: the last claim belongs to the LAST sender named, not the first one the code found
    "Your City Electric bill is $82.14 and your Metro Water bill is $46.30 and your City Electric bill is $46.30.",
    "Your City Electric bill is due on March 25, 2026 and your Metro Water bill is due on April 10, 2026 and your City Electric bill is due on April 10, 2026.",
    "City Electric: $82.14; Metro Water: $46.30; City Electric: $46.30.",
    "Your Metro Water bill is $46.30 and your City Electric bill is $46.30.",
    # an owner no letter has must never be quietly attributed to whatever else was cited
    "Acme Energy sent you 2 bills.",
    "You have 2 bills from Acme Energy.",
    "Your Acme Energy bill is $82.14.",
    "Acme Energy's bill is $82.14.",
    "The Acme bill is due March 25, 2026.",
    # a descriptor names its utility
    "Your water bill is $82.14.",
    "Your electric bill is $46.30.",
    # a negated status is as unknown as a positive one
    "Your City Electric bill is not paid.",
    "Your City Electric bill has not been paid.",
    "Your City Electric bill hasn't been paid.",
    "Your City Electric bill is not yet paid.",
    "Your City Electric bill remains unpaid.",
    "You still owe $82.14 to City Electric.",
    "Your City Electric bill is outstanding.",
    "Your City Electric bill is not paid, but I cannot tell if it was ever paid.",
    # a duration measured from another event is checked against both dates
    "Your City Electric bill is due 15 days after your doctor visit.",
    "Your doctor visit is 15 days before your City Electric bill.",
    "Your City Electric bill is due 8 days before your doctor visit.",
    "Your Metro Water Utility bill is due 28 days after your doctor visit.",
    "Your City Electric bill is due 15 days from your doctor visit.",        # "from" an event is not a supported relation
    "Your City Electric bill is due 15 days after March 10.",                 # nor is a bare date as the origin
    "Your City Electric bill is due 15 days after the letter arrived.",
])
def test_the_fourth_reviews_false_accepts_and_their_variants_fall_back(two_bills, answer):
    box, refs = two_bills
    assert rejected(box.ask(STATUS_Q, answer, refs)), answer


@pytest.mark.parametrize("answer", [
    "Your City Electric bill is $82.14 and your Metro Water bill is $46.30 and your City Electric bill is $82.14.",       # a correct answer that pairs each figure with its own sender
    "Your City Electric bill is due on March 25, 2026 and your Metro Water bill is due on April 10, 2026 and your City Electric bill is due on March 25, 2026.",
    "City Electric: $82.14; Metro Water: $46.30; City Electric: $82.14.",
    "Your water bill is $46.30.",
    "Your electric bill is $82.14, due March 25, 2026.",
    "City Electric sent you 1 bill.",
    "I cannot tell if your City Electric bill is not paid.",
    "Your City Electric bill is $82.14, and I cannot tell if it has been paid.",
    "Your City Electric bill is due 8 days after your doctor visit.",
    "Your doctor visit is 8 days before your City Electric bill.",
    "Your Metro Water Utility bill is due 24 days after your doctor visit.",
    "Your City Electric bill is due 15 days from now.",
    "Your City Electric bill is due in 15 days, 8 days after your doctor visit.",
])
def test_the_matching_correct_answers_still_work(two_bills, answer):
    box, refs = two_bills
    assert box.ask(STATUS_Q, answer, refs)["mode"] == "llm", answer


def test_the_repeated_sender_answer_is_not_attributed_to_the_wrong_letter(two_bills):
    box, refs = two_bills
    ok = "Your City Electric bill is $82.14 and your Metro Water bill is $46.30 and your City Electric bill is $82.14."
    assert grounding.check(ok, box.box.k() if hasattr(box, "box") else box.k(), refs, STATUS_Q) == []
    problems = grounding.check(ok.replace("bill is $82.14.", "bill is $46.30."), box.k(), refs, STATUS_Q)
    assert any("different letter than the city electric one" in p for p in problems)


def test_anchors_record_every_mention_of_a_sender():
    text = "City Electric is $1, Metro Water is $2, City Electric is $3."
    senders = {(pos, key) for pos, what, key in grounding._anchors(text, {"city electric", "metro water"}) if what == "sender"}
    first, last = text.index("City Electric"), text.rindex("City Electric")
    assert {(first, "city electric"), (text.index("Metro Water"), "metro water"), (last, "city electric")} <= senders and first != last   # every mention


def test_owner_names_are_recognised_without_swallowing_generic_words():
    known = {"city electric", "metro water"}
    assert grounding._unknown_owners("Your Metro Water Utility bill is $46.30.", known) == []
    assert grounding._unknown_owners("Your water bill is $46.30.", known) == []                        # a descriptor, not an owner
    assert grounding._unknown_owners("Your doctor visit is on March 17.", known) == []
    assert grounding._unknown_owners("You have 2 bills from City Electric.", known) == []
    assert grounding._unknown_owners("Acme Energy sent you 2 bills.", known) and grounding._unknown_owners("Acme Energy's bill is $1.", known)


def test_a_capitalised_generic_word_is_not_an_unknown_owner():
    known = {"city electric", "metro water"}
    assert grounding._unknown_owners("Your Water bill is $46.30.", known) == []                       # generic descriptor, however it is capitalised
    assert grounding._unknown_owners("Your Doctor visit is on March 17.", known) == []
    assert grounding._unknown_owners("Your Acme Energy bill is $46.30.", known) != []


def test_a_utility_that_no_letter_is_from_is_an_unknown_owner():
    known = {"city electric", "metro water"}
    assert grounding._unknown_owners("Your gas bill is $82.14.", known) and grounding._unknown_owners("Your phone bill is $46.30.", known)
    assert grounding._unknown_owners("Your water bill is $46.30.", known) == [] and grounding._unknown_owners("Your electric bill is $1.", known) == []


def test_lower_case_unknown_owners_are_found_but_ordinary_phrasing_is_not_rejected():
    known = {"city electric", "metro water"}
    assert grounding._unknown_owners("your acme energy bill is $82.14.", known)
    for ok in ("Your next bill is due March 25.", "Your latest bank statement shows $2,598.66.", "Your monthly electric bill is $82.14.",
               "Your upcoming bills are two.", "Your unpaid bills are not known.", "Your city electric bill is $82.14.", "Your metro water utility bill is $46.30."):
        assert grounding._unknown_owners(ok, known) == [], ok


def test_the_new_unknown_utility_cases_fall_back_end_to_end(two_bills):
    box, refs = two_bills
    for a in ("Your gas bill is $82.14.", "Your phone bill is $46.30.", "your acme energy bill is $82.14."):
        assert rejected(box.ask(STATUS_Q, a, refs)), a
    assert box.ask(STATUS_Q, "Your water bill is $46.30, due April 10, 2026.", refs)["mode"] == "llm"


def test_a_lower_case_owner_is_found_at_the_start_of_a_sentence_too(two_bills):
    box, refs = two_bills
    assert grounding._unknown_owners("Your acme energy bill is $82.14.", {"city electric", "metro water"})
    assert rejected(box.ask(STATUS_Q, "Your acme energy bill is $82.14.", refs))
    assert grounding._unknown_owners("The acme energy bill is $82.14.", {"city electric"})
