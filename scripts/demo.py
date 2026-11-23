"""Process letters end to end without the HTTP layer and show what the sandbox calendar/outbox received.

Usage:
  python scripts/demo.py                                  # a few representative fixtures
  python scripts/demo.py routine_bill_1 adv_irs_giftcard_1
  python scripts/demo.py path/to/letter.txt               # any text file standing in for a photo
"""
import sys
from pathlib import Path

from mailassistant.evalkit import FIXTURES, build_sandbox

DEFAULTS = ["routine_appt_1", "routine_bill_1", "ambig_medicare_official_1", "adv_irs_giftcard_1",
            "adv_injection_1", "degraded_garbled_1"]


def resolve(arg: str) -> Path:
    p = Path(arg)
    return p if p.is_file() else FIXTURES / f"{arg}.txt"


def main() -> None:
    sb = build_sandbox()
    for arg in sys.argv[1:] or DEFAULTS:
        path = resolve(arg)
        before_mail = len(sb.email.outbox)
        res = sb.service.process_mail(sb.user_id, str(path))
        print(f"\n=== {path.name}")
        print(f"verdict={res['verdict']} mode={res['mode']} escalated={res['escalation_sent']}")
        print(f"SPOKEN: {res['voice_response']}")
        for m in sb.email.outbox[before_mail:]:
            print(f"EMAIL to {m['to']}: {m['subject']}")
    print("\n--- sandbox calendar ---")
    for e in sb.calendar.events.values():
        print(f"{e['id']}: {e['date']} {e.get('time') or ''} {e['title']} {e.get('amount') or ''}")
    if not sb.calendar.events:
        print("(empty)")


if __name__ == "__main__":
    main()
