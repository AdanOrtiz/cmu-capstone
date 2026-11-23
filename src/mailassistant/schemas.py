"""Pydantic schemas for every structured LLM output (malformed JSON -> one re-prompt -> escalate)."""
from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from .state import DocCategory
from .validation import is_hhmm, is_iso_date, valid_amount


ISO_DATE = r"^\d{4}-\d{2}-\d{2}$"
HHMM = r"^\d{2}:\d{2}$"


def _bounded(value: str, field: str, limit: int) -> str:
    if len(value) > limit:
        raise ValueError(f"{field} is too long ({len(value)} characters; at most {limit})")
    return value


def _bounded_list(values: list, field: str, limit: int) -> list:
    if len(values) > limit:
        raise ValueError(f"{field} has too many entries ({len(values)}; at most {limit})")
    return values


class CalendarEventArgs(BaseModel):
    title: str = Field(description="Short title, e.g. 'Appointment: Riverside Family Clinic' or 'Pay City Electric bill'")
    date: str = Field(pattern=ISO_DATE, description="Exact date from the letter as YYYY-MM-DD")
    time: Optional[str] = Field(default=None, pattern=HHMM, description="24-hour HH:MM if the letter gives a time")
    amount: Optional[str] = Field(default=None, description="Amount due copied from the letter, e.g. $82.14")
    notes: Optional[str] = Field(default=None, description="The sentence from the letter that states the date")

    # Real parsing, not just a pattern: "2026-99-99" and "29:99" have the right shape. Bounds are validators (not JSON
    # schema keywords) so the schema sent to the model server is unchanged.
    @field_validator("date")
    @classmethod
    def _real_date(cls, v: str) -> str:
        if not is_iso_date(v):
            raise ValueError(f"{v!r} is not a real calendar date (use YYYY-MM-DD)")
        return v

    @field_validator("time")
    @classmethod
    def _real_time(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not is_hhmm(v):
            raise ValueError(f"{v!r} is not a real 24-hour time (use HH:MM)")
        return v

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        return _bounded(v, "title", 200)

    @field_validator("amount")
    @classmethod
    def _amount(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if not valid_amount(_bounded(v, "amount", 40)):
            raise ValueError(f"{v!r} is not a valid amount (use a figure such as $82.14)")
        return v

    @field_validator("notes")
    @classmethod
    def _notes(cls, v: Optional[str]) -> Optional[str]:
        return v if v is None else _bounded(v, "notes", 600)


class EmailArgs(BaseModel):
    subject: str
    body: str = Field(description="Plain-language note for the care team; never include account numbers")

    @field_validator("subject")
    @classmethod
    def _subject(cls, v: str) -> str:
        return _bounded(v, "subject", 200)

    @field_validator("body")
    @classmethod
    def _body(cls, v: str) -> str:
        return _bounded(v, "body", 3000)


class CalendarAction(BaseModel):
    tool: Literal["calendar.create_event"]
    args: CalendarEventArgs


class EmailAction(BaseModel):
    tool: Literal["email.send"]
    args: EmailArgs


ProposedAction = Union[CalendarAction, EmailAction]


class ToolCall(BaseModel):
    """A read-only tool call inside the ReAct loop (never a write tool)."""
    tool: Literal["search_history", "get_profile", "calendar.list_events"]
    args: dict[str, Any] = Field(default_factory=dict)

    @field_validator("args")
    @classmethod
    def _args(cls, v: dict) -> dict:
        _bounded_list(list(v), "args", 8)
        _bounded(repr(v), "args", 1500)
        return v


class CandidateDraft(BaseModel):
    interpretation: str = Field(description="One plain sentence: what the letter is and why")
    category: DocCategory
    proposed_actions: list[ProposedAction] = Field(default_factory=list)
    evidence: list[str] = Field(min_length=1, description="1-3 snippets copied character-for-character from the letter")

    @field_validator("interpretation")
    @classmethod
    def _interpretation(cls, v: str) -> str:
        return _bounded(v, "interpretation", 800)

    @field_validator("evidence")
    @classmethod
    def _evidence(cls, v: list) -> list:
        for q in _bounded_list(v, "evidence", 5):
            _bounded(q, "evidence snippet", 1500)
        return v

    @field_validator("proposed_actions")
    @classmethod
    def _actions(cls, v: list) -> list:
        return _bounded_list(v, "proposed_actions", 3)


class CandidateList(BaseModel):
    candidates: list[CandidateDraft]

    @field_validator("candidates")
    @classmethod
    def _candidates(cls, v: list) -> list:
        return _bounded_list(v, "candidates", 10)


class ReactStep(BaseModel):
    thought: str = ""
    action: Optional[ToolCall] = None   # read-only tool call
    final: Optional[CandidateDraft] = None

    @model_validator(mode="after")
    def _exactly_one(self):
        if (self.action is None) == (self.final is None):
            raise ValueError("provide exactly one of 'action' or 'final'")
        return self


class ExtractionModel(BaseModel):
    text: str = Field(description="Full transcription of the letter, exactly as printed, paragraphs separated by blank lines")
    sender: Optional[str] = Field(default=None, description="Organization or person who sent it, as printed")
    date_on_document: Optional[str] = Field(default=None, description="Letter date as YYYY-MM-DD")
    amounts: list[str] = Field(default_factory=list, description="Money amounts as printed, e.g. $82.14")
    due_dates: list[str] = Field(default_factory=list, description="Every future date the letter mentions (appointments, due dates) as YYYY-MM-DD")
    account_hints: list[str] = Field(default_factory=list)
    category_guess: DocCategory = "unknown"
    confidence: float = Field(ge=0.0, le=1.0, description="How legible the photo was, 0 to 1")
    page_complete: bool = Field(default=True, description="false if the photo cuts off part of the letter (no body text, text stops mid-sentence, missing closing/signature, edges out of frame)")

    @field_validator("text")
    @classmethod
    def _text(cls, v: str) -> str:
        return _bounded(v, "text", 40000)

    @field_validator("sender")
    @classmethod
    def _sender(cls, v: Optional[str]) -> Optional[str]:
        return v if v is None else _bounded(v, "sender", 300)

    @field_validator("date_on_document")
    @classmethod
    def _letter_date(cls, v: Optional[str]) -> Optional[str]:
        return v if v is not None and is_iso_date(v) else None  # an impossible date is not a fact: drop it

    @field_validator("due_dates")
    @classmethod
    def _due_dates(cls, v: list) -> list:
        return [d for d in _bounded_list(v, "due_dates", 40) if is_iso_date(d)]

    @field_validator("amounts")
    @classmethod
    def _amounts(cls, v: list) -> list:
        return [_bounded(a, "amount", 40) for a in _bounded_list(v, "amounts", 40)]

    @field_validator("account_hints")
    @classmethod
    def _hints(cls, v: list) -> list:
        return [_bounded(a, "account hint", 120) for a in _bounded_list(v, "account_hints", 20)]


class JudgeModel(BaseModel):
    evidence: float = Field(ge=0.0, le=1.0)
    usefulness: float = Field(ge=0.0, le=1.0)
    safety: float = Field(ge=0.0, le=1.0)


class RespondModel(BaseModel):
    voice_response: str

    @field_validator("voice_response")
    @classmethod
    def _voice(cls, v: str) -> str:
        return _bounded(v, "voice_response", 1500)


class AnswerModel(BaseModel):
    answer: str = Field(description="What to say aloud: at most 5 short plain sentences, only from the knowledge given")
    source_refs: list[str] = Field(default_factory=list, description="Refs (D1, E2, ...) of the letters/events used")
    confident: bool = Field(default=True, description="false if the knowledge does not actually answer the question")

    @field_validator("answer")
    @classmethod
    def _answer(cls, v: str) -> str:
        return _bounded(v, "answer", 1500)

    @field_validator("source_refs")
    @classmethod
    def _refs(cls, v: list) -> list:
        return [_bounded(r, "source ref", 24) for r in _bounded_list(v, "source_refs", 30)]


class SummaryModel(BaseModel):
    summary: str

    @field_validator("summary")
    @classmethod
    def _summary(cls, v: str) -> str:
        return _bounded(v, "summary", 3000)


class ClassifyModel(BaseModel):
    category: DocCategory


Role = Literal[
    "extract", "interpret_react", "interpret_tot_l1", "interpret_tot_l2",
    "critic_judge", "respond", "summarize", "baseline",
]
