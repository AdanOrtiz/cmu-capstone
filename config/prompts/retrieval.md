The Retrieval agent is deterministic: it builds a query from the letter summary and the user's question,
runs a top-3 Chroma query with optional metadata filters, then ingests the new letter (one paragraph per chunk).
No LLM prompt is used. This file documents the policy the code implements:
- Filters: sender, category, date_received >= N days for questions such as "SSA notices in the past year".
- Down-rank/skip `advertisement` and `suspicious` documents when the question is about official notices.
- No relevant match => empty list. Downstream wording: "no matching notice found among documents processed so far".
- For questions about earlier mail the whole archive is searched BEFORE it is cut to the prompt budget: letters named by sender, semantic
  hits (older ones are resolved from the full index), the letters behind calendar entries and every letter in the question's topic.
  Upcoming calendar entries come first (the recent past first when the question is about the past). The bundle carries `coverage`
  (what was left out) so an answer never sounds exhaustive when it was not.
