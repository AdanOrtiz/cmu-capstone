The Action agent is deterministic and uses no LLM. See src/mailassistant/agents/action.py. It:
- re-validates the verdict (it refuses to act on anything that is not `verified`) and the action policy;
- gives every logical action a slot in the action ledger (what it should be, the external id, a claim), so a repeat is not a second effect
  and a correction amends the same calendar entry (A -> B -> A ends at A);
- reads the real calendar before writing (drift is put back, a missing entry is created again, duplicates and clashes are judged for the same
  person only) and reads every written entry back to verify title, date, time and amount before recording success;
- queues a care-team email that cannot be sent and lets the delivery worker retry it (it is never replaced by a generic alarm);
- retracts, or reports to the care team, a calendar entry that the letter no longer wants (never as a side effect of a caregiver correction);
- emails the care team for escalations. It makes no calendar writes when escalating.
