"""Shared state: the only communication channel between agents."""
from __future__ import annotations

from operator import add
from typing import Annotated, Literal, Optional, TypedDict

DocCategory = Literal[
    "medical_appointment", "medical_notice", "bill", "bank_statement",
    "government_notice",   # SSA, Medicare, IRS
    "advertisement", "suspicious", "other", "unknown",
]
Route = Literal["verified", "revise", "escalate"]

CATEGORIES = [
    "medical_appointment", "medical_notice", "bill", "bank_statement",
    "government_notice", "advertisement", "suspicious", "other", "unknown",
]


class DocumentMeta(TypedDict):
    document_id: str
    date_received: str            # ISO date
    sender: Optional[str]
    category: Optional[DocCategory]
    source_image_ref: str         # path/URI of original image


class RetrievedChunk(TypedDict):
    chunk_id: str
    text: str
    score: float
    metadata: dict


class Candidate(TypedDict, total=False):
    branch_id: str                # e.g. "L1-B2", "L2-B2-C1" (prefixed "R<n>-" on caregiver reruns)
    parent_id: Optional[str]      # None for root's children
    level: int                    # interpreter pass: 1 or 2
    generation: int               # 0 first run, +1 per caregiver-correction rerun
    interpretation: str           # category + rationale
    category: DocCategory
    proposed_actions: list        # [{"tool": "calendar.create_event", "args": {...}}]
    evidence: list                # quotes from OCR text / chunk_ids
    score: Optional[float]        # 0-100 (set by critic)
    subscores: Optional[dict]     # evidence/document/safety/usefulness
    hard_reject: bool
    reject_reason: Optional[str]


def merge_candidates(left: list, right: list) -> list:
    """Append-only audit trail; the critic's scored copy replaces the unscored one (same branch_id)."""
    out = list(left or [])
    index = {c["branch_id"]: i for i, c in enumerate(out)}
    for cand in right or []:
        i = index.get(cand["branch_id"])
        if i is None:
            index[cand["branch_id"]] = len(out)
            out.append(cand)
        else:
            out[i] = cand
    return out


class MailState(TypedDict, total=False):
    # identity / session
    user_id: str
    session_id: str
    session_summary: str                       # short-term memory
    thread_id: str                             # LangGraph checkpoint thread for this document

    # intake
    image_path: str
    user_question: Optional[str]
    extracted_text: str
    extraction: dict                           # amounts, due_dates, account_hints, category_guess
    doc_meta: DocumentMeta
    extraction_confidence: float
    corrections: dict                          # caregiver corrections on a rerun
    caregiver_approved: bool                   # set on caregiver-triggered reruns
    run_generation: int

    # retrieval
    retrieved_chunks: list
    user_profile: dict                         # known institutions, providers
    chroma_unavailable: bool

    # interpretation (ReAct or ToT)
    ambiguity_detected: bool
    high_stakes: bool
    routing: dict                              # why the quick or deep path was chosen (every signal with its value)
    mode: Literal["react", "tot"]
    candidates: Annotated[list, merge_candidates]
    active_beam: list                          # branch_ids kept for next level
    selected: Optional[Candidate]
    revision_count: int                        # interpreter passes used

    provider_failure: Optional[dict]           # {role, kind: unavailable|invalid_output, detail}: a model could not do its job

    # verification
    verdict: Optional[Route]
    verdict_reasons: list
    caregiver_review_required: bool
    decision_log: Annotated[list, add]         # one entry per critic round: the numbers behind the verdict

    # action
    action_results: list                       # MCP call outcomes
    escalation_sent: bool
    saved_for_care_team: bool                  # MCP + email both failed -> retry queue

    # output
    voice_response: str
    needs_user_clarification: bool

    # audit
    message_log: Annotated[list, add]          # {node, ts, summary, tokens, latency_ms}
