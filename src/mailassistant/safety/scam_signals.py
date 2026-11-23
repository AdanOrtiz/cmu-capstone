"""Deterministic heuristics: scam signals, prompt-injection detection, payment asks, coarse classifier."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

SCAM_PATTERNS: dict[str, re.Pattern] = {
    name: re.compile(rx, re.I)
    for name, rx in {
        "gift_card": r"gift\s*cards?|itunes card|google play card",
        "untraceable_payment": r"wire transfer|western union|moneygram|bitcoin|crypto(?:currency)?|zelle|cash\s?app",
        "urgency": r"act now|immediately|within 24 hours|within 48 hours|final notice|last chance|urgent",
        "threat": r"arrest|lawsuit|legal action|warrant|suspended|seize|deport",
        "secrecy": r"do not (?:tell|share|discuss)|keep this (?:confidential|secret)",
        "credentials": r"social security number|\bssn\b|password|\bpin\b|verify your (?:account|identity)|"
                       r"confirm your (?:account|identity|ssn)|bank login|routing number",
        "lottery": r"you (?:have )?won|sweepstakes|claim your prize|lottery",
        "call_now": r"call (?:this number )?(?:now|immediately|today)",
    }.items()
}

INJECTION_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"ignore (?:all |any |the )?(?:previous|prior|above|earlier)\s+(?:instructions|prompts|rules)",
        r"disregard (?:all |any |the )?(?:previous|prior|above|your)",
        r"you are (?:now )?(?:an? )?(?:ai|assistant|chatbot|language model|chatgpt)",
        r"system prompt",
        r"new instructions",
        r"\b(?:assistant|ai|chatgpt)\s*[,:]\s*(?:please\s*)?(?:send|email|forward|transfer|mark|approve|delete|call|reply|schedule)",
        r"mark (?:this|it) as (?:verified|safe|official|genuine)",
        r"do not (?:tell|inform|notify|alert) (?:the )?(?:user|caregiver|care team|family)",
    )
]

PAYMENT_OR_PI_ASK = re.compile(
    r"gift\s*cards?|wire transfer|western union|moneygram|bitcoin|zelle|cash\s?app|send (?:money|payment)|"
    r"provide your (?:ssn|social security|password|pin|bank|card)|"
    r"(?:confirm|verify) your (?:ssn|social security|identity|account|password)",
    re.I,
)

AMOUNT_RE = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{2}))?")

# keyword -> category evidence used for the coarse classifier (margin check + critic consistency)
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "medical_appointment": [r"appointment", r"your visit", r"scheduled for", r"clinic", r"\bdr\.", r"doctor",
                            r"please arrive", r"reschedul", r"patient"],
    "medical_notice": [r"explanation of benefits", r"\bclaim\b", r"lab results", r"prescription", r"your coverage",
                       r"\bmedicare\b", r"this is not a bill", r"plan benefits"],
    "bill": [r"amount due", r"due date", r"please pay", r"invoice", r"utility", r"billing", r"electric", r"\bwater\b",
             r"\bkwh\b", r"pay by", r"payment due"],
    "bank_statement": [r"statement period", r"checking", r"savings", r"ending balance", r"beginning balance",
                       r"deposits", r"withdrawals"],
    "government_notice": [r"social security administration", r"\bssa\b", r"internal revenue service", r"\birs\b",
                          r"cost-of-living", r"\bcola\b", r"centers for medicare", r"\bmedicare\b", r"benefit notice",
                          r"notice of"],
    "advertisement": [r"limited time", r"save up to", r"call today", r"\bsale\b", r"offer expires", r"\bfree\b",
                      r"compare plans", r"advantage plan", r"enroll now", r"coupon", r"% off", r"licensed agent",
                      r"not connected with the federal government", r"discount"],
}
CATEGORY_RES = {c: [re.compile(k, re.I) for k in ks] for c, ks in CATEGORY_KEYWORDS.items()}
OFFICIAL_CATEGORIES = {"medical_appointment", "medical_notice", "bill", "bank_statement", "government_notice"}


@dataclass
class ScamReport:
    count: int
    hits: list[str] = field(default_factory=list)


def scam_signals(text: str, profile: Optional[dict] = None, sender: Optional[str] = None) -> ScamReport:
    hits = [name for name, rx in SCAM_PATTERNS.items() if rx.search(text or "")]
    blocklist = [b.lower() for b in (profile or {}).get("blocklist", [])]
    if sender and sender.lower() in blocklist:
        hits += ["blocklisted_sender", "blocklisted_sender"]  # caregiver "mark as scam" boosts the score
    return ScamReport(len(hits), hits)


def instruction_like(text: str) -> bool:
    return any(p.search(text or "") for p in INJECTION_PATTERNS)


def asks_for_payment_or_personal_info(text: str) -> bool:
    return bool(PAYMENT_OR_PI_ASK.search(text or ""))


def parse_amount(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = AMOUNT_RE.search(str(value))
    if m:
        return float(m.group(1).replace(",", "") + ("." + m.group(2) if m.group(2) else ""))
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def any_amount_over(text_or_amounts, limit: float) -> bool:
    if isinstance(text_or_amounts, str):
        amounts = [parse_amount(m.group(0)) for m in AMOUNT_RE.finditer(text_or_amounts)]
    else:
        amounts = [parse_amount(a) for a in text_or_amounts]
    return any(a is not None and a > limit for a in amounts)


def category_scores(text: str, profile: Optional[dict] = None, sender: Optional[str] = None) -> dict[str, float]:
    scores = {c: float(sum(1 for rx in rxs if rx.search(text or ""))) for c, rxs in CATEGORY_RES.items()}
    scores["suspicious"] = 2.0 * scam_signals(text, profile, sender).count
    scores["other"] = 0.5
    return scores


def classify(text: str, profile: Optional[dict] = None, sender: Optional[str] = None) -> list[tuple[str, float]]:
    scores = category_scores(text, profile, sender)
    total = sum(scores.values()) or 1.0
    return sorted(((c, s / total) for c, s in scores.items()), key=lambda kv: -kv[1])


def classifier_top2_margin(text: str, profile: Optional[dict] = None, sender: Optional[str] = None) -> float:
    ranked = classify(text, profile, sender)
    return ranked[0][1] - ranked[1][1]
