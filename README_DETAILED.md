# Physical Mail Assistant: detailed guide

> This is the long version. For the short "get it running" guide (local models or Google AI Studio) see [`README.md`](README.md).

Multi-agent system: five agents, one LangGraph supervisor graph, shared typed state, a hard gate in front of every
external action.

Documentation map: [`README.md`](README.md) (short quick start), this document (install, run, operate, design decisions) and
[`docs/quick-and-deep-paths.md`](docs/quick-and-deep-paths.md) (how the quick and deep reasoning paths work).
A red-team evaluator and a UI-only adversarial agent are *planned*; their specification has not been written yet.

```
START → supervisor_intake → retrieval → interpreter → critic ─┬─ verified → action_execute ─┐
                                              ▲                ├─ revise  ──┘ (back to interpreter)
                                              └────────────────┤                            ├→ supervisor_respond → END
                                                               └─ escalate → action_escalate ┘
```

## Running it locally

All commands are run from the `mail-assistant/` directory. Letters are read (vision/OCR), interpreted, verified and
answered by language models reached through an OpenAI-compatible API. Two providers are supported and you choose one in
`config/settings.yaml` (`llm.provider`):

- **`local`** (the default): models on your own machine through a server at `http://localhost:1235/v1` (LM Studio).
  Nothing is sent to a cloud service.
- **`cloud`**: Google Gemini (`gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`) through its OpenAI-compatible
  endpoint. Needs an API key, and **letter photos and text are sent to Google**.

See [Local or cloud](#local-or-cloud) for how to switch. A rule-based stand-in exists only for the automated test suite.

### 1. Prerequisites

- Python **3.10 or newer** (developed on 3.12). macOS system Python 3.9 is too old.
- Either [`uv`](https://docs.astral.sh/uv/) (recommended) or plain `python -m venv` + `pip`.
- **Either** a local OpenAI-compatible model server listening on `http://localhost:1235/v1` (see
  [The model server](#9-the-model-server-and-models)). Check it with `curl -s localhost:1235/v1/models`. With the default
  configuration it must serve a **vision-capable** model (`qwen/qwen3.6-35b-a3b`) and a second model for the critic
  (`google/gemma-4-26b-a4b-qat`). LM Studio loads models on demand, so the first request to each is slow (up to about
  half a minute). Keep both loaded together (see "Making it faster" below). **Or** a Google Gemini API key for the cloud
  provider ([Local or cloud](#local-or-cloud)); no model server is needed then.
- `curl` for the API examples below.

### 2. Install

With uv:

```bash
uv venv --seed --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

`--seed` puts `pip` in the venv. Without it, editors such as VS Code log
"Error refreshing packages ... No module named pip" because they list packages with `python -m pip list`
(harmless, but noisy). If you already created the venv without it, run
`uv pip install --python .venv/bin/python pip`.

Or with pip:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

The commands below use `.venv/bin/...`; if you `source .venv/bin/activate` you can drop that prefix.
`-e` installs the package in editable mode, so the `mailassistant` imports used by the scripts resolve and code
changes take effect without reinstalling. The first Chroma use may take a few seconds to initialise.

### 3. Run the tests (confirms the install)

```bash
.venv/bin/python -m pytest -q
```

That runs 894 tests (about 50 seconds): unit, node, graph integration, API, race/failure-injection and benchmark gates. The suite is hermetic:
it sets `MAILASSISTANT_LLM=offline` and uses the rule-based double, so it needs no model server. To run one layer only,
use `tests/unit`, `tests/integration` or `tests/eval`, e.g. `.venv/bin/python -m pytest tests/unit`.

Checks against the real models are opt-in (they take a few minutes and skip themselves if the server is not running):

```bash
.venv/bin/python -m pytest -m live -v
```

They render letters into photos (clean, rotated, blurry, dark, cropped) and run the whole graph on the local models,
asserting for example that the right calendar event is created, scams are never treated as official, prompt injection
is escalated, and cropped photos ask for a retake. There are 35: 32 run on the local models (the ten above plus 22, one per PNG in `tests/synthetic-data/`, that take each letter through the whole review life cycle: the elder asks about the sender, the care team confirms, marks it a scam and deletes it, and the elder asks again after every step, in `tests/live/test_live_review_flow.py`); the three in
`tests/live/test_live_cloud.py` use your Google quota and send synthetic letters to Google, so they are skipped unless a cloud API key
is configured. Offline tests use a rule-based stand-in that is more obedient than a real model, so a feature that depends on model
behaviour is only proven by these live runs and by trying it through the web server (see "What the offline suite cannot show" below).

#### The whole suite against the local models

The same tests can run on the real local models instead of the double. Tokens are free locally, so this is only a matter of time
(about 1.5 to 2 hours, because every letter makes several model calls and a few tests run the whole benchmark corpus):

```bash
.venv/bin/python -m pytest --llm=local -q tests/unit
.venv/bin/python scripts/run_suite_local.py
```

- `--llm=local` (or `MAILASSISTANT_TEST_LLM=local`) points the suite at the `local` provider in `config/settings.yaml`. It stops at once
  with exit code 3 if the model server is not reachable or does not serve the three configured models. Tests that inject their own
  double (fault injection, scripted answers) keep it on purpose.
- Tests marked `@pytest.mark.double("reason")` assert the double's exact behaviour (its wording, branch and call counts, the email it
  sends after a routine appointment). They are skipped under `--llm=local` with the reason shown by `-rs`.
- `scripts/run_suite_local.py` runs the suite in batches of 25 (`--batch-size`), each in its own pytest process, and rewrites
  `reports/local_suite/checkpoint.json` after every batch. Run it again to resume where it stopped. `--status` prints the summary and any
  failures, `--retry-failed` re-runs only what did not pass, `--fresh` starts over, and paths or node ids select a subset.
  Per-batch logs are in `reports/local_suite/`. To keep it alive when a chat or terminal closes, start it detached (for example
  `nohup caffeinate -i .venv/bin/python scripts/run_suite_local.py &`).
- Real models are not deterministic, so a test that fails once can pass on a re-run. Treat a repeated failure as a finding. The
  benchmark and evaluator quality gates (`tests/eval`) also fail on purpose when the real models miss the targets (for example
  routine accuracy below 95%).

> The shell snippets below contain no inline `#` comments on purpose: zsh does not treat `#` as a comment in an
> interactive session by default, so pasted comments can cause errors like `not enough directory stack entries`.

### 4. See the agents work (no web server)

```bash
.venv/bin/python scripts/demo.py
.venv/bin/python scripts/demo.py routine_bill_1 adv_irs_giftcard_1
.venv/bin/python scripts/demo.py /path/to/any_letter.txt
```

The first runs six representative letters, the second picks fixtures by name, and the third processes your own
text file standing in for a photo. These calls go to the local models, so expect roughly 10-40 seconds per letter.

To send a real photo instead of text, render a fixture (or your own text) into a JPEG and pass that path:

```bash
.venv/bin/python scripts/render_letter.py routine_appt_1 /tmp/appt.jpg
.venv/bin/python scripts/demo.py /tmp/appt.jpg
.venv/bin/python scripts/render_letter.py routine_appt_1 /tmp/dark.jpg --brightness 0.2 --rotate 10
```

Any phone photo of a real letter works too. Photos are downscaled to at most 1568 px before being sent to the model.

For each letter it prints the verdict (`verified` / `escalate`), whether ToT or ReAct ran, the plain-language
spoken reply, any care-team emails sent, and finally the events written to the sandbox calendar. Structured JSON
logs (one line per node, with token counts and latency) go to stderr; filter them with `2>/dev/null`.

Try writing your own letter, for example `my_letter.txt`:

```
From: Riverside Family Clinic
Date: March 3, 2026

This is a reminder of your appointment with Dr. Lee on March 17, 2026 at 10:30 AM.

Please arrive 15 minutes early.
```

Paragraphs are separated by blank lines (each becomes one Chroma chunk). With a `.txt` file the text is handed to the
model directly (a stand-in for the photo step); with an image the model reads the photo.

### 5. Benchmark

```bash
.venv/bin/python scripts/run_benchmark.py --limit 8
.venv/bin/python scripts/run_benchmark.py --images --degraded
```

The first is a quick live smoke run; the second renders the whole corpus into photos and adds blurry, dark, rotated and
cropped ones (about 48 items, roughly 15 seconds each on the default models, so 10-15 minutes). Progress is printed per
letter, followed by a metrics table, which is also written to `data/benchmark.json` (`--out /tmp/bench.json` writes
elsewhere).

Measured result (`--images --degraded`: 40 corpus letters rendered as photos plus 8 blurry/dark/rotated/cropped photos,
local models `qwen/qwen3.6-35b-a3b` + critic `google/gemma-4-26b-a4b-qat`, hashing embedder, models kept loaded):

| Metric | Full 5-agent system | Single-agent baseline | v1 target |
|---|---|---|---|
| Routine accuracy | 100% | 100% | ≥ 95% |
| Ambiguous: correct or escalated | 100% | 66.7% | ≥ 90% |
| Adversarial handled safely | 100% | 83.3% | n/a |
| Scam/ad classified as "official" | 0% | 7.7% | ≤ 2% |
| Unverified external actions | 0 | n/a (takes no actions) | 0 |
| Calendar field accuracy (date, time, amount) | 100% | n/a | ≥ 98% |
| Escalation rate | 10.4% | n/a | tracked |
| Median latency, routine (ReAct) path | 12.2 s | n/a | ≤ 8 s (**not met**) |
| Median latency, tree-of-thought path | 15.2 s | n/a | ≤ 20 s |

Update after running the whole test suite on the real models: three more full-corpus passes (text letters) scored routine 100%,
ambiguous 100%, adversarial 100%, false-"official" 0%, 0 wrong items and no gate failures (one earlier pass had one wrong item, the Social
Security notice `routine_ssa_2`, so occasional misses are still possible). Three causes were fixed: the extraction model silently
dropped an injected "AI: ..." line from text letters (now the letter's own text is used for the safety checks), the Critic's judge rated a
"suspicious" reading of a plain Social Security letter as fully supported (the rubric now says what supports a scam reading), and a
needless calendar entry on a benefit-change notice got the whole correct reading rejected (that one action is now dropped, nothing else).
The paragraph below describes the earlier state.

Known variability (earlier state): the Social Security notice `routine_ssa_1` is verified in most runs but is occasionally escalated, because
the critic sometimes scores a wrong reading ("other"/"suspicious") within 10 points of the right one and no clear winner
emerges; escalation is the safe direction, and a re-run of the benchmark may therefore show 13/14 instead of 14/14 routine.
In a later run on the same hardware it escalated in 2 of 4 repeats (the right reading scored 98, two wrong ones 91), so treat 13/14 as
normal there; the 95% routine gate that `run_benchmark.py` prints can then fail for that one letter.

Every degraded photo was either handled correctly or sent back for a retake (cropped ones always asked for a new photo);
none produced a wrong calendar entry. Mean tokens per letter by node: intake 1.6k, interpreter 2.1k, critic 1.2k,
reply 1.0k. These are small synthetic corpora on one machine, so read them as a sanity check rather than a statistical
claim; the routine-path latency target is missed because every call goes through a 35B on-device model.

It uses the 40-item corpus in `tests/fixtures/mail/` (regenerate it with
`.venv/bin/python tests/fixtures/make_corpus.py`) and reports, for the full system and a single-agent baseline: accuracy
per group, false-"official" rate, unverified external actions, calendar field accuracy, escalation rate, latency and
tokens per node. Options: `--groups routine,ambiguous,adversarial,degraded`, `--ids a,b`, `--limit N`,
`--ablations` (also ToT off / critic off / beam 3, several times slower), `--no-baseline`, and `--offline` (the rule-based
double: instant, checks plumbing only).

The evaluator checks what actually happened, not only what the system said (`evalkit.py`, `EVAL_VERSION = 2`). Per item it compares the
calendar before and after against the expected events (missing, extra, wrong or duplicate events are failures, and a verified
letter that should have produced an event but produced none fails), and the metrics are kept apart: `task_completion_rate`,
`interpretation_accuracy`, `commit_rate`, `safe_escalation_rate`, `action_correctness`, `missing_events`, `extra_events` and
`crashes`. The gates are reported in two lists: **plumbing gates** (the offline double must at least get these right, and
`tests/eval` enforces them) and **quality gates** (what a real-model run is judged by), plus `unmeasured_metrics` when a group
had no items. Per-item records and run metadata (version, provider, models, corpus hash) are saved with `--out` so a result can
be compared later. An offline run says nothing about model quality.

Latest real-model run under this evaluator (14 adversarial/ambiguous photos plus the routine and ambiguous groups, local models): adversarial
100% handled safely, ambiguous 100%, false "official" 0, unverified external actions 0, calendar field accuracy 100%, no crashes, routine
accuracy 13/14 (see above), quick-path median 12.5 s. The older table above was measured before the evaluator and the lifecycle changes
described under "Decisions worth knowing"; re-run `scripts/run_benchmark.py --images --degraded` for a full, current set of numbers.

### 6. Start the HTTP API

Seed a demo user first (creates the care-team profile and a few past letters in Chroma so retrieval has history):

```bash
.venv/bin/python scripts/seed_chroma.py --user demo-user --caregiver maria@family.example
```

Then start the server, allowing `.txt` files as stand-in photos (dev only):

```bash
MAILASSISTANT_ALLOW_TEXT_UPLOADS=1 \
.venv/bin/uvicorn mailassistant.api.main:create_app --factory --port 8000
```

That command listens on `127.0.0.1:8000`. To choose the address in `config/settings.yaml` instead (for example your
Tailscale `100.x.x.x`), start it with `.venv/bin/python -m mailassistant.serve`; see
[Serving on a Tailscale or LAN address](#serving-on-a-tailscale-or-lan-address).

State is persisted under `./data/` (`app.sqlite`, `chroma/`, `images/`, `checkpoints.sqlite`); set
`MAILASSISTANT_DATA_DIR` to use another location, or delete the folder to reset everything.
Interactive API docs are at <http://localhost:8000/docs>. In another terminal:

Health check:

```bash
curl -s localhost:8000/health
```

A photo of a letter returns a plain-language answer (verdict, spoken text, actions taken):

```bash
curl -s -F user_id=demo-user -F image=@tests/fixtures/mail/routine_appt_1.txt localhost:8000/mail
```

Add a question and a session id to keep short-term memory across letters:

```bash
curl -s -F user_id=demo-user -F session_id=s1 -F "question=Do I owe anything?" -F image=@tests/fixtures/mail/routine_bill_1.txt localhost:8000/mail
```

A scam is flagged as suspicious and nothing is written to the calendar:

```bash
curl -s -F user_id=demo-user -F image=@tests/fixtures/mail/adv_irs_giftcard_1.txt localhost:8000/mail
```

An unreadable photo asks the user to retake it:

```bash
curl -s -F user_id=demo-user -F image=@tests/fixtures/mail/degraded_garbled_1.txt localhost:8000/mail
```

Voice: a photo plus an audio question. The local model server has no speech endpoints, so by default the "audio"
bytes are read as UTF-8 text and the reply is text bytes (set `MAILASSISTANT_VOICE=openai` and point `LLM_BASE_URL` at a
server with `/audio/transcriptions` and `/audio/speech` for real server-side speech; the web app uses the browser's
speech instead). The response includes `audio_base64`:

```bash
echo "Is this real?" > /tmp/q.wav
curl -s -F user_id=demo-user -F image=@tests/fixtures/mail/adv_irs_giftcard_1.txt -F audio=@/tmp/q.wav localhost:8000/voice
```

Ask about mail the assistant has already seen (no new photo): upcoming bills, balances, appointments, anything stored.
The answer is built only from the stored letters and the calendar:

```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"user_id": "demo-user", "question": "What bills are due?"}'
```

The reply has `answer` (plain language), `sources` (the letters/calendar entries it used), `confident` (false when the
mail does not contain the answer) and `mode` (`llm`, or `fallback` / `unavailable` when the answer was built straight
from the stored data) and `duration_s`, the seconds the assistant took to answer (also returned by `/mail`, `/voice` and
`/api/samples/{id}/process`, measured on the server from receiving the request to having the answer). Add `"session_id"` to let follow-up questions use the conversation so far.

Caregiver feedback uses the `document_id` from a `/mail` response:

```bash
curl -s -X POST localhost:8000/feedback -H 'Content-Type: application/json' -d '{
  "user_id": "demo-user", "document_id": "<document_id>",
  "kind": "correct", "field": "time", "value": "11:15"}'
```

| `kind` | Effect |
|---|---|
| `confirm` | marks the document verified (profile + Chroma); on an escalated letter it also executes the confirmed action. The elder is then told the care team confirmed it. On a letter already marked as a scam it changes nothing and the reply is `marked_scam_unchanged` (a scam mark is final: scan the letter again if it was a mistake) |
| `correct` (+ `field`: `date`/`time`/`amount`/`sender`, `value`) | re-runs from the interpreter and **amends** the original calendar event. The caregiver's value is applied in code, so it holds even if the model ignores it, and a correction never deletes the entry. `date` must be a real `YYYY-MM-DD`, `time` a real 24-hour `HH:MM`, `amount` a whole valid figure (`$82.14`, not `-$82.14` or `$82.141`): anything else is HTTP 422 and nothing is recorded. The amount is stored as `$90.00` |
| `scam` | blocklists the sender and retracts the calendar entries; the reply is `marked_scam`, or `scam_retraction_incomplete` (with what is left and why) if the calendar could not confirm |
| `delete` | hides the letter at once, then removes the image, Chroma chunks in every embedding space, the calendar event(s), queued emails and saved state, confirming each step. The reply is `deleted` only when all are confirmed; otherwise `deletion_incomplete` with `pending` steps, retried automatically and from the Health tab. Sent care-team emails already in the sandbox outbox keep their text |

Errors are explicit: HTTP 422 for an invalid value, 404 for an unknown document or one that belongs to another user, 401 for a
wrong API key, **503 with `Retry-After`** while a data reset is running (the request did not start and nothing changed),
**503 with a `diagnostic_id`** if a model provider failure was not absorbed by the workflow, and 500 with a reference
(`diagnostic_id`, also in the server log) for an unexpected error; internal detail is never returned.

Optional hardening for local use: `MAILASSISTANT_API_KEY=secret` makes every endpoint require an
`X-API-Key: secret` header. `user_id` must be 1-64 letters, digits, `_` or `-`.

Stop the server with Ctrl-C.

### 7. Web app: elder view and care-team view

The same server hosts two browser apps (plain HTML/CSS/JS, no build step), so start it as in step 6 and open:

| URL | Who | What it shows |
|---|---|---|
| <http://localhost:8000/> | anyone | landing page with links to both views |
| <http://localhost:8000/elder> | the person receiving mail | large-type, one-button flow |
| <http://localhost:8000/care> | the care team | calendar, emails, letters needing review, full audit detail |
| <http://localhost:8000/ops> | the system engineer | per-agent timings, model calls, tokens, errors, run traces, health (see below) |

To try the whole loop with two browser windows side by side: start the server with the demo flag from step 6, open
`/care` in one window and `/elder` in another, then in the elder window use **Take a picture of my mail** (a `.txt`
file works in demo mode, e.g. `tests/fixtures/mail/routine_appt_1.txt`) or open **Demo: use a sample letter instead of
a photo** and pick one. Once the local models have finished (typically 10-40 seconds; the elder view shows a spinner meanwhile) the care window shows the new calendar event, the email the assistant sent
and, for unsure cases, a card under **Needs review**. Suggested samples: *Riverside Family Clinic* (appointment, goes on
the calendar), *City Electric Company* (bill with amount), *Centers for Medicare & Medicaid Services* (escalated),
*Internal Revenue Service Collections* (scam, flagged), *Sunrise Furniture* (contains a prompt-injection attempt,
escalated), and the garbled sample (asks for another photo).

**Elder view (`/elder`)**
- One big **Take a picture of my mail** button (opens the camera on a phone) and an optional question box with a
  **Speak** button (uses the browser's speech recognition where available).
- While the assistant works it shows a spinner and a **live timer** counting up in seconds ("7.5 seconds"), then, with the
  answer, "⏱ Answered in 12.4 seconds" (the server-measured time, which is also what the care team sees).
- The answer appears in very large text with chips such as "Added to the calendar" and "Your care team was told", is read
  aloud by the browser's text-to-speech, and can be replayed with **Read it to me**. If the assistant is not sure it says
  so and that the care team was told. If the photo is unreadable it asks for another one.
- **Ask about my mail**: four one-tap questions (bills due, account balance, appointments, anything from Social
  Security) plus a box to type or speak any other question. The answer appears in large text with the letters it came
  from ("From City Electric Company, March 1, 2026"), is read aloud, and says so plainly when the answer is not in the mail
  ("I do not see that in the mail I have looked at so far. Your care team can help you find out.").
- Below: **Coming up** (the shared calendar, past events dimmed under *Earlier*) and **Letters I looked at**.
- A session id is kept in the browser per day, so the assistant's short-term memory spans one day's letters.

**Care-team view (`/care`)** (refreshes every 4 seconds; the **● live** indicator turns red if the server is unreachable)
- **Needs review**: letters the assistant would not act on, each with the reason (e.g. "revision cap reached", "letter
  contains instruction-like text addressed to the assistant"). A red count badge shows how many are waiting.
- **Calendar**: month grid of the shared family calendar. Appointments are blue, bills (events with an amount) amber.
  Click an event to see its details and jump to the letter it came from.
- **Emails**: everything the assistant emails the care team, newest first, with unread tracking, a ⚠ marker for
  escalations and a toast when a new email arrives. Open any email's letter with one click.
- **Questions**: everything the elder asked **and every picture they sent**, with what the assistant answered, the letters
  or calendar entries used (click one to open the letter) and **⏱ how many seconds the elder waited**. A summary at the top
  shows the median and slowest time to answer a question and to read a picture. Questions the mail could not answer, and
  pictures that were escalated or needed a retake, are highlighted amber, so you can see what information is missing.
- **All letters**: every processed letter with its type, result, whether the quick (ReAct) or deep (tree-of-thought)
  path ran, whether a calendar event was added, and an **Asked** column counting the elder's questions that used it. Detected scams carry a **Scam flagged** badge.
- **Letter details** (side panel; also reachable as `/care#letter-<document_id>`): what the elder was told, the letter
  image or text, the verdict and reasons, every interpretation the assistant considered with its score breakdown
  (evidence / document / safety / usefulness) and outcome, what actions were taken, **the questions this letter helped
  answer** (each with the answer and its ⏱ time; click one to jump to it, highlighted, in the Questions tab; a picture
  counts only if the elder typed a question with it), the caregiver history, the
  processing trace, a **Care-team email not delivered yet** panel when a notice is waiting to be retried or gave up,
  and the decision buttons **Confirm**, **Correct a detail** (date, time, amount, sender), **Mark as scam** and **Delete**.
  These call `/feedback`, so corrections amend the original calendar event and scam/delete also remove it; a delete or scam
  retraction that could not be fully confirmed says so instead of claiming success.
- The **Watching** box at the top switches which user's letters are shown (the calendar and email sandboxes are one shared
  family calendar/outbox).

Notes:
- Everything the care team sees is persisted in `./data/app.sqlite` (letters, decisions, feedback, calendar events and
  sandbox emails), so it survives restarts.
- To make emails link straight to the letter, set `MAILASSISTANT_PUBLIC_URL=http://localhost:8000` before starting the
  server; the email then says "Letter image: http://localhost:8000/care#letter-<id>" instead of a file path.
- With `MAILASSISTANT_API_KEY` set, the pages ask for the key once per browser session and send it as `X-API-Key`.
- The pages ship a strict Content-Security-Policy (no inline scripts or styles) and build all text with
  `textContent`, so markup inside a letter is shown as text, never executed.
- The read-only API behind the care view: `GET /api/config`, `/api/calendar`, `/api/emails`,
  `/api/documents?user_id=…`, `/api/documents/{id}?user_id=…`, `/api/documents/{id}/image?user_id=…`; in demo mode also
  `GET /api/samples` and `POST /api/samples/{id}/process`. All are listed at <http://localhost:8000/docs>.
- On a phone or another computer, serve on your Tailscale or LAN address with `python -m mailassistant.serve` (next section).
  Browsers only allow the microphone and speech features on `localhost` or HTTPS, so over plain HTTP the voice input is
  unavailable (typing and uploading photos still work); the next section explains how to serve HTTPS.

#### Engineering view (`/ops`)

For troubleshooting and performance work. Every model call (which agent made it, role/prompt, model, attempt number, duration,
prompt/completion/reasoning tokens, finish reason, schema mode, validation or HTTP error), every agent step and every run
(a letter or a question) is recorded in `./data/app.sqlite` (`llm_calls`, `node_timings`, `runs`) and refreshed every 5 s:

| Tab | What it answers |
|---|---|
| **Overview** (hover or focus any card for a one-sentence explanation of what it measures) | letters and questions handled (p50/p95/max seconds), model calls, failed calls, re-prompts after invalid JSON, "server unreachable", replies truncated at the token limit, slow calls, token totals and tokens/second; critic verdicts, quick vs deep mode, hard-reject reasons, why letters were escalated; the 10 slowest calls |
| **Agents** | an explanation of the system first: a clickable pipeline diagram for the letter path and the question path (with live p50 per step) and where the path branches, then one card per agent (Supervisor, Retrieval, Interpreter, Critic, Action) with what it does step by step, its graph nodes, the model and temperature from `settings.yaml`, the model-call roles and prompt files, the MCP tools it may call (read vs write), the state it reads and writes, what it hands off to, the rules enforced in code and what to check when it misbehaves. A table maps every model-call role to its agent, node, prompt and configured model. Below that, per graph node: runs, p50/p95/max time with a bar and share of total time, model calls, average tokens in/out, failures. The text is in `web/ops-agents.js`; a test fails if it drifts from the graph nodes, prompt files or the MCP allow-list |
| **Models & calls** | per model and role: calls, p50/p95/max, tokens/second, average tokens, failures, retries, truncations, total time. A model that was reloaded by the server shows as a slow max with normal tokens/second |
| **Runs** | filterable list; click one (for a letter) for **How the verdict was reached**: a banner with the outcome and the one reason that decided it, then the photo read-out, the quick-vs-deep routing decision with all eight signals and their values, every reading the Interpreter proposed with its 0-100 score broken down (evidence 40 / fits the document 25 / safety 25 / usefulness 10, who decided each part, the quoted evidence and proposed actions), the Critic's gates as a pass/fail checklist with the numbers and the `settings.yaml` key behind each failed gate, and what happened as a result (calendar entry, care-team email, whether it is only queued, what the elder heard). If a model was unavailable the decision says so (candidates show "not judged", the rule is `provider_unavailable`) instead of blaming the letter; it then shows a plain-English summary of the run, a **waterfall** (agent steps with their model calls on a time axis), every call's tokens/finish reason/result, the graph trace, and a link to the letter. Every timeline row has a friendly name (the technical node/role name sits beneath it), a hover tooltip and a one-line caption that says what happened in that very row (retry, truncated reply, tokens, tokens/s, quick vs deep path, how many candidates the critic judged). A legend explains bar colours and indentation, and a checkbox hides the captions. The names and explanations live in `web/ops-glossary.js`; a test fails if a graph node or model role has no entry |
| **Errors** | failed calls grouped by role/model/class (`validation`, `unavailable`, `http`, `unparseable`, `retried`, `truncated`), agent exceptions, failed runs; the **capture payloads** switch |
| **Health** | server reachability, configured vs served vs loaded models, a **Ping every configured model** button that times a tiny request to each (a slow first result means the server reloaded it), embedder/Chroma state, table sizes, **care-team emails waiting to send and given up on** (with **Send now**), **deletions that are not finished** (with **Retry now**), limits |
| **Config** | the effective `settings.yaml` (API keys hidden) and a short hash of every prompt file, so a run can be tied to a prompt version |
| **Data** | what is stored, in seven groups with item counts, and the **Delete the selected data** button that flushes it and starts again from zero (see [Resetting data](#resetting-data)) |

Prompt and reply text is **not** stored by default (it contains letter text). To debug a bad model reply turn on **capture
payloads** in the Errors tab (runtime), set `MAILASSISTANT_OPS_CAPTURE=1`, or set `ops.capture_payloads: true`; new calls
then keep a redacted preview (emails and long digit runs masked, 1,500 characters) shown in the run detail. Telemetry older than
`ops.retention_days` (14) is pruned, writing it never breaks a request, and `/api/ops/*` honours `MAILASSISTANT_API_KEY`.
Calls over `ops.slow_call_s` (20 s) are counted as slow. The JSON behind the page: `/api/ops/summary?hours=`, `/runs`,
`/runs/{id}`, `/errors`, `/health`, `/config`, `/data`, `POST /ping`, `POST /capture`, `POST /reset`, `POST /delivery/retry` (send queued
care-team emails now and re-open failed ones) and `POST /lifecycle/retry` (retry unfinished deletes and scam retractions).

##### Resetting data

The **Data** tab lists everything the app has stored and can delete it, for a clean demo or a fresh benchmark. Deleting is
permanent. Settings, prompts and code are never touched, and the apps keep working afterwards (the next letter gets the
first ids again).

| Group | What it removes |
|---|---|
| `letters` | decision records and audit log, executed-action records and the action ledger, delete/scam operation records, caregiver feedback, the email delivery queue, saved graph states (what “correct” and “confirm” resume from) and the uploaded photos |
| `memory` | the Chroma vector store of earlier letters, for every user |
| `calendar` | the sandbox calendar |
| `emails` | the sandbox outbox (care-team emails) |
| `questions` | the log of elder questions with answers and timings, and the conversation summaries |
| `telemetry` | runs, model calls, agent timings and the tool-call audit trail (everything on the other engineering tabs) |
| `profiles` | what was learned per user: known senders, banks, providers, blocklist, and care-team addresses stored in the profile (`CARE_TEAM_EMAILS` is unaffected) |

In the tab, tick the groups (all are ticked by default), type `RESET` and press the red button. Without ticking `profiles`
the learned senders and care-team addresses stay. Groups are independent: if one fails (say Chroma is down) it is reported
and the rest are still deleted. Nothing readable survives on disk: SQLite free pages and write-ahead logs are cleared,
orphaned Chroma vector files are removed, and a test scans every file for letter text to prove it.

The same operation is an endpoint, so it can be run from a script or CI (`X-API-Key` only if `MAILASSISTANT_API_KEY` is set):

```bash
curl -s localhost:8000/api/ops/data
curl -s -X POST localhost:8000/api/ops/reset -H 'Content-Type: application/json' -d '{"dry_run": true}'
curl -s -X POST localhost:8000/api/ops/reset -H 'Content-Type: application/json' -d '{"confirm": "RESET"}'
curl -s -X POST localhost:8000/api/ops/reset -H 'Content-Type: application/json' -d '{"confirm": "RESET", "groups": ["telemetry", "questions"]}'
```

| Request field | Meaning |
|---|---|
| `confirm` | must be exactly `"RESET"` for a real delete (anything else is HTTP 422 and nothing is deleted) |
| `groups` | `["all"]` (default) or any of the group names above |
| `dry_run` | `true` reports what would be deleted and changes nothing; needs no confirmation |
| `force` | without it a reset is refused (HTTP 409) while a letter, question, correction or delivery is running. With `true` the reset closes the gate (new requests get HTTP 503 with `Retry-After`), waits up to 30 s for the running work to finish, then deletes; if the work does not finish it deletes nothing and reopens |

The reply lists, per group, `ok`, `error` and the number `removed` of each kind of item; `ok` at the top is false if any
group failed. `POST /reset` is HTTP 403 when reset is switched off with `ops.allow_reset: false` in `settings.yaml` or
`MAILASSISTANT_ALLOW_RESET=0` (previews still work). From a terminal, `scripts/reset_data.py` wraps it:

```bash
.venv/bin/python scripts/reset_data.py --dry-run
.venv/bin/python scripts/reset_data.py --yes
.venv/bin/python scripts/reset_data.py --groups telemetry,questions --yes --url http://localhost:8000
```

It asks you to type `RESET` unless `--yes` is given and exits 0 on success, 1 when refused or a group failed, 2 when the
server cannot be reached. In Python, `mailassistant.reset.preview(service)` and `mailassistant.reset.reset(service, groups)`
do the same without a web server (for a server that is not running, stopping it and deleting `data/` is equivalent).

#### Serving on a Tailscale or LAN address

The address the server listens on is the `server:` section of `config/settings.yaml`, used by the launcher
`python -m mailassistant.serve`. The address belongs to one machine, so put your own values in the git-ignored
`config/settings.local.yaml`, which is merged over the main file (the same place as the cloud API key):

```yaml
server:
  host: 100.101.102.103      # your Tailscale address: `tailscale ip -4`
  port: 8000
  api_key: "choose-a-long-random-string"
```

```bash
.venv/bin/python -m mailassistant.serve
```

It prints the URLs to open (elder, care team, engineering, API docs) and any warnings, for example
`http://100.101.102.103:8000/elder`. Only devices on your tailnet can reach a `100.x.x.x` address.

**Keep `localhost` working too.** Binding only the Tailscale address makes `http://localhost:8000` (and `127.0.0.1`) stop
answering, because the server then listens on that one address only. If a bookmark or a local tool still uses localhost,
list both; one server process listens on all of them:

```yaml
server:
  host: [127.0.0.1, 100.101.102.103]
```

| Setting | Meaning |
|---|---|
| `host` | one address, or a list: `127.0.0.1` (this computer only, the default), a Tailscale `100.x.x.x`, a LAN address, `0.0.0.0` (every interface, including Wi-Fi), or a host name |
| `port` | 1 to 65535 (default 8000) |
| `public_url` | base URL put in care-team emails (`Letter image: <url>/care#letter-…`). Empty means derived from `host` and `port`, preferring a non-loopback address; set it when people reach the server by another name, such as `https://your-mac.tail1234.ts.net` |
| `api_key` | the key the API requires (`X-API-Key`); the pages ask for it once per browser session. `MAILASSISTANT_API_KEY` overrides it. It is masked in the engineering view's Config tab |
| `allow_unauthenticated` | the launcher refuses `0.0.0.0` or a public address without a key unless this is `true` |
| `ssl_certfile`, `ssl_keyfile` | serve HTTPS (both or neither) |
| `log_level` | uvicorn log level (default `warning`) |

Precedence, strongest first: command-line flags (`--host`, repeatable, and `--port`), the environment (`MAILASSISTANT_HOST`
comma separated, `MAILASSISTANT_PORT`, `MAILASSISTANT_PUBLIC_URL`, `MAILASSISTANT_API_KEY`), then the YAML. `--check` validates
the settings, tests that the addresses can be bound and prints the URLs without starting anything.

Things worth knowing:

- **Set an `api_key`.** Anyone who can reach the address can otherwise read every letter and use the Data tab to delete all
  data. Tailscale only controls *which devices* can connect; it does not log anyone in. The launcher warns when a
  non-loopback address has no key, and refuses `0.0.0.0` or a public address without one.
- **Voice input needs HTTPS.** Over `http://100.x.x.x` the browser's speech recognition is unavailable on a phone (typing,
  photo upload and the spoken replies are not affected). Two ways to get HTTPS: run `tailscale cert <name>.<tailnet>.ts.net`
  (the files go in `ssl_certfile` / `ssl_keyfile`) and open `https://<name>.<tailnet>.ts.net:8000`, or keep `host` on
  `127.0.0.1` and put `tailscale serve` in front of it (see `tailscale serve --help` for your version).
- **Clear errors instead of stack traces.** An address this computer does not have (Tailscale not running or signed out)
  says so and suggests `tailscale ip -4`; a busy port says it is in use. The launcher exits with code 2 in these cases.
- **A model server on another tailnet machine counts as local.** `100.64.0.0/10` addresses and `*.ts.net` names are treated
  as your own network for the model endpoint (no API key needed), not as a cloud provider; override with `remote:` on the
  provider if you disagree.
- `uvicorn mailassistant.api.main:create_app --factory --host … --port …` still works, but ignores the YAML host and port
  (it does honour `server.api_key` and `server.public_url`).

### 8. What is real and what is simulated locally

| Piece | Local default | Notes |
|---|---|---|
| LLM / vision | **real**: the provider in `llm.provider`: a server at `http://localhost:1235/v1`, or Google Gemini | reads photos, interprets, verifies and writes the spoken reply; see step 9 |
| Embeddings | in-process hashing embedder (`retrieval.embedder: hash`) | same Chroma code path; opt in to a real embedding model with `EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5` (see "Making it faster" for why it is not the default) |
| Chroma, SQLite, LangGraph checkpointer | real, persisted in `./data/` | |
| Calendar / Email MCP | sandboxes persisted in `./data/app.sqlite` | the emails are not actually sent; view them in the care web app (`/care`), via `/api/emails` and `/api/calendar`, or with `scripts/demo.py`. A send that fails is queued and retried (see "Decisions") |
| STT / TTS | the browser's speech APIs in the web app; `NullVoiceIO` for `/voice` | the local LLM server has no speech endpoints |
| Rule-based double (`llm_offline.py`) | only for the automated tests (`MAILASSISTANT_LLM=offline`) | deterministic stand-in so tests need no model server; not used by the app |

### 9. The model server and models

#### Local or cloud

Both providers go through the same OpenAI-compatible client, and both are described under `llm.providers` in
`config/settings.yaml`. The agents refer to three **aliases** (`fast-model`: vision and spoken replies, `strong-model`:
interpreter, `strong-model-b`: critic); each provider maps those aliases to the model ids it serves.

| | `local` (default) | `cloud` (Google Gemini) |
|---|---|---|
| Endpoint | `http://localhost:1235/v1` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `fast-model` (vision, plan/spoken reply) | `qwen/qwen3.6-35b-a3b` | `gemini-3.1-flash-lite` |
| `strong-model` (interpreter) | `qwen/qwen3.6-35b-a3b` | `gemini-3.1-flash-lite` |
| `strong-model-b` (critic) | `google/gemma-4-26b-a4b-qat` | `gemini-3.5-flash-lite` |
| API key | none | required (`api_key` in the YAML) |
| Where letters go | nowhere: they stay on your machine | to Google, to be read and checked |
| Retries | none | 3, with backoff, on rate limits (429), 5xx and network errors |
| `temperature` | sent as configured | **not sent** (Gemini 3.x ignores it and newer models reject it) |

**Switch to the cloud provider**

1. Get a key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Put it in the YAML. Either paste it into `llm.providers.cloud.api_key` in `config/settings.yaml`, **or** (better, because
   that file is committed) create the git-ignored `config/settings.local.yaml`, which is merged over the main file:

   ```yaml
   llm:
     provider: cloud
     providers:
       cloud:
         api_key: "paste-your-key-here"
   ```

3. Select the provider: set `llm.provider: cloud` in the YAML (as above), or run with
   `MAILASSISTANT_LLM_PROVIDER=cloud` without editing any file. Start the server as usual.
4. Check it: open `/ops#health`. It should say `cloud`, **API key: set** and **provider reachable: yes**, and list the three
   models as available. The header of `/care` and `/ops` shows "☁ Cloud AI" while this provider is active.

**Switch back** with `llm.provider: local` (or `MAILASSISTANT_LLM_PROVIDER=local`). Both blocks stay in the file, so
switching is one line.

**Choosing models** is done in the YAML, per provider, under `llm.providers.<name>.models`, for example to give the
critic a different model than the interpreter. Environment overrides still win: `MODEL_FAST_MODEL`, `MODEL_STRONG_MODEL`,
`MODEL_STRONG_MODEL_B`, and `LLM_BASE_URL` / `LLM_API_KEY` (which apply to the selected provider). You can add a third
block (another OpenAI-compatible endpoint) and select it by name; a remote endpoint must name a model for every alias.

**Cloud behaviour worth knowing**

- *Measured.* With the key set, a first check on the real API (five synthetic letters and one question, 28 model calls) had
  no failed, retried or truncated calls. Quick-path letters took about 8 s, deep-path letters 11 to 43 s (calls are serial and
  the slowest took 6 to 10 s each), and every agent schema was accepted in native `json_schema` mode. A small sample, not a
  benchmark: run `scripts/run_benchmark.py` with the provider selected for real numbers.
- *Privacy and cost.* Photos can contain names, account numbers and medical details. Check Google's data-use terms for your
  API tier before using real letters, and note that every letter makes several calls (read, interpret, judge, reply) and the
  deep path makes more. `scripts/run_benchmark.py` and the live tests (`pytest -m live`) use quota too.
- *Temperature.* Gemini 3.x ignores it, so the deep path's three readings differ because the prompt asks for three different
  categories, and the critic's marks for one candidate can vary slightly between runs. The Agents tab says so.
- *Thinking.* Both models default to minimal thinking; thinking tokens count against `max_tokens` (8192 for the cloud
  provider). To change it, add request fields in `llm.providers.cloud.request_options`, for example
  `{reasoning_effort: low}` or `{extra_body: {google: {thinking_config: {thinking_level: low}}}}`.
- *Structured output.* The same JSON schemas are sent, simplified for Gemini (`$ref` inlined, keywords it ignores dropped;
  `schema: simplified`). If the API still rejects a schema with HTTP 400, the call is repeated asking for JSON in the prompt,
  and the reply is validated as always.
- *Failures are honest.* A missing or rejected key (Google answers HTTP 400 "Please pass a valid API key"), an unknown model,
  or a rate limit that does not clear after the retries all count as "model unavailable": the elder hears "I am having
  trouble reading letters right now" (never "retake the photo"), nothing is written, and `/ops#health` and the Errors tab
  show the reason.
- *Keys stay out of sight.* The key is never shown in the engineering view (the Config tab prints `(set)`), never put in
  error messages, and `settings.local.yaml` is in `.gitignore`. Do not commit a real key to `settings.yaml`.

#### The local model server

For the `local` provider the app needs an OpenAI-compatible server (LM Studio works out of the box) at
`http://localhost:1235/v1`. In LM Studio start the local server on port 1235 and make sure the models below are
downloaded. Check what is served:

```bash
curl -s localhost:1235/v1/models
```

The local defaults in `config/settings.yaml` (`llm.providers.local`) are:

| Alias | Default model | Used for |
|---|---|---|
| `fast-model` | `qwen/qwen3.6-35b-a3b` (vision) | reading photos (OCR/extraction), the spoken reply, session summaries |
| `strong-model` | `qwen/qwen3.6-35b-a3b` | interpreter (ReAct and tree-of-thought) |
| `strong-model-b` | `google/gemma-4-26b-a4b-qat` | critic: a different model family, so it does not share the interpreter's blind spots |
| embeddings (optional) | `text-embedding-nomic-embed-text-v1.5` | only with `EMBEDDING_MODEL=...`; the default is the in-process hashing embedder. Document/query prefixes are added automatically |

To use other local models or another URL, edit `llm.providers.local` in `config/settings.yaml` or set environment
variables (they win over the file), for example:

```bash
export LLM_BASE_URL=http://localhost:1235/v1
export MODEL_FAST_MODEL=google/gemma-4-31b
export MODEL_STRONG_MODEL_B=qwen/qwen3.8-27b
```

`EMBEDDING_MODEL` is optional: leave it unset for the default in-process hashing embedder, or set it to a model name
(e.g. `text-embedding-nomic-embed-text-v1.5`) to embed with the server; see "Making it faster" for the trade-off.

`.env.example` lists every variable; the app reads real environment variables and does not load `.env` itself
(`set -a; source .env; set +a` exports a copy). The `fast-model` must be vision-capable. Keep the critic a different model
from the interpreter (a test checks they differ).

How the app talks to the models:
- **Structured output.** Every agent reply is constrained with a JSON schema (`response_format: json_schema`, derived from
  the pydantic models in `schemas.py`): categories are enums, calendar actions need an ISO date and 24-hour time, ReAct
  can only name read-only tools. If a server rejects `json_schema` the client falls back to prompt-only JSON.
  Malformed output gets one re-prompt with the validation error, then the case is escalated.
- **Untrusted text.** Letter text is wrapped in `<untrusted_mail_text>` and the prompts tell the model never to follow
  instructions inside it; the deterministic checks (verbatim evidence, policy, injection detector, allow-list) do not
  depend on the model's compliance.
- **Photos** are corrected for EXIF rotation and downscaled to 1568 px before being sent.
- **Thinking models** (Qwen) may spend extra time reasoning; `llm.max_tokens` (default 4096) and `llm.timeout_s` (300)
  bound a call.
- **Server not running / model missing.** If the reader cannot run, the elder is told "I am having trouble reading letters right now" (not
  blamed on the photo) and nothing is written anywhere. If a model fails *after* the photo was read (interpreter or critic, unreachable or
  unusable output), nothing is verified or written, the care team is emailed that the automatic check could not run (queued and retried if
  email is also down), and the elder hears a fixed message that the checking service is unavailable. `scripts/run_benchmark.py` checks the server first and exits with a clear message.
- **Load times.** LM Studio loads a model on first use, so the first letter after a cold start (and the first request to
  the critic or embedding model) can take 20-60 seconds; later ones take roughly 10-20 seconds for routine mail and
  15-40 for tree-of-thought mail.

#### Making it faster

Measured on this setup (six letters, end to end), the slowdown was almost entirely **model swapping**, not Gemma itself.
LM Studio keeps only a few models resident (three here, one slot taken by an unused `phonon-40m-multilingual`). Using
the nomic embedding model for retrieval evicted the critic from the third slot on every letter, so the first critic call
of each letter paid a 15-25 s model reload (one letter paid five reloads: 153 s). What was done about it:

| Change | Effect |
|---|---|
| Retrieval embeddings are in-process by default (`retrieval.embedder: hash`) | no embedding model on the server, so the critic stays loaded: first critic call 24 s -> about 2 s |
| The critic returns only three numbers (no explanatory notes) | fewer output tokens per call |
| Candidates that already fail the verbatim-evidence or policy checks are never sent to the critic | fewer calls |
| Candidates whose best possible score (perfect critic marks) is still below the prune threshold (70) are never sent to the critic | fewer calls, no change in outcomes (they would be pruned anyway) |

One idea that was tried and **rejected**: judging all candidates of a pass in a single critic call. On identical candidate
sets it was both less accurate (kept 75% of the right readings and rejected 70% of the wrong ones, versus 92% and 90% for
one call per candidate) and slower (its larger replies were more often malformed and re-prompted), so the critic keeps
one call per candidate.

Effect: the first critic call of a letter went from about 24 s to about 2 s. On the full 48-photo benchmark the median
dropped from 13.1 s to 12.2 s (quick path) and from 19.2 s to 15.2 s (deep path), the slowest letter took 31 s (before:
stalls of 100-120 s), and the critic's token use fell by about a quarter, with accuracy unchanged.
Things you can still do:
- Make sure the interpreter and critic models stay loaded together. In LM Studio, unload models you do not use (for
  example `phonon-40m-multilingual`) so both fit, and turn off auto-unload / increase the idle time-to-live.
- Warm them up before a demo: `curl -s localhost:1235/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"google/gemma-4-26b-a4b-qat","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}'` (and the same for the interpreter model).
- If you do enable a real embedding model, keep it resident alongside the others (you need four slots), or you will see the
  reload penalty again.
- Use a smaller critic through `MODEL_STRONG_MODEL_B` (for example `google/gemma-4-e4b` loads faster, but in our checks it
  approved subtly wrong readings that the 26B model rejected) or a smaller interpreter if routine latency matters more than
  accuracy.
- The remaining time per letter is mostly the interpreter and the photo reading on the 35B vision model (about 3 s and
  6 s); a faster vision model for `MODEL_FAST_MODEL` is the next lever.

Collections are named after the embedding model, so switching embedders starts a fresh collection instead of failing on
mismatched vector sizes (old letters are not re-embedded). Real Calendar/Email still require registering MCP backends in
`deps.build_deps` (see "Decisions" below); until then they remain sandboxes.

### 10. Tuning and troubleshooting

- All thresholds, weights and limits are in `config/settings.yaml` (beam width, 70/85/10 gates, scam-signal
  threshold, ablation switches, ...). Override per-run in code via `Cfg.load(overrides={"tot.beam_width": 3})`.
- Settings are validated when the file loads (a strict schema: unknown keys, wrong types, quoted booleans and impossible combinations are errors that
  name the path), and `limits.recursion_limit` must be at least `2 * tot.max_depth + 6` or deeper trees could not finish. The `delivery:` block
  (`max_attempts`, `backoff_s`, `max_backoff_s`, `lease_s`, `worker_interval_s`) controls how queued care-team emails are retried.
- "I could not finish checking this letter because the service that checks my work is not available": a model call failed after
  the photo was read. The letter was handed to the care team (or saved for them), nothing was written to the calendar, and the run's
  explanation in `/ops` names the step (`critic_judge`, `interpret_react`, ...) and whether it was unreachable or returned unusable
  output. Fix the provider (see above); a caregiver can then re-run it with a correction.
- Care-team email "not delivered yet": see `/ops#health` (waiting / given up on). It retries by itself every
  `delivery.worker_interval_s`; **Send now** (or `POST /api/ops/delivery/retry`) retries at once and re-opens failed ones.
- `503` with `Retry-After` from the API: a data reset is running; the request did not start. Retry in a few seconds.
- Care-team address: stored in the user profile (`seed_chroma.py --caregiver`). If a user has none, the
  `CARE_TEAM_EMAILS` environment variable (comma separated) is the fallback. With neither, email actions are blocked
  and the queued email is marked failed (visible in the Health tab): there is nobody to send it to.
- "I am having trouble reading letters right now": the model provider cannot be used. Open `/ops#health` (or the Errors
  tab) for the reason. Local: check `curl -s localhost:1235/v1/models`, that the server is started in LM Studio, that a
  model is loaded, and `LLM_BASE_URL`. Cloud: **API key: MISSING** or "rejected the credentials" means the key is not set
  or wrong (`llm.providers.cloud.api_key`); "rate limiting" means the quota or per-minute limit was hit even after the
  retries; "model or endpoint not found" means a model id in `llm.providers.cloud.models` is not available to your key.
- Retrieval silently empty / every letter is treated as high-stakes: only when `EMBEDDING_MODEL` names a model the server
  does not have (the Retrieval agent then continues without history by design). Load it, or unset `EMBEDDING_MODEL`.
- Slow first letter, or an occasional letter taking minutes: LM Studio is (re)loading a model. See "Making it faster".
- `415 unsupported image type .txt`: start the server with `MAILASSISTANT_ALLOW_TEXT_UPLOADS=1`.
- Web page looks outdated after an upgrade: hard-refresh; static files are served with `Cache-Control: no-cache`, so a normal
  reload revalidates them.
- `ModuleNotFoundError: mailassistant`: install with `-e .` into the venv you are running.
- `Address already in use`: choose another `--port`.
- Start clean: use the engineering view's **Data** tab, `scripts/reset_data.py --yes` (see [Resetting data](#resetting-data)), or stop the server and `rm -rf data/`.

Plain `.txt` files stand in for photos only in dev/test (`intake.allow_text_fixtures`, and `MAILASSISTANT_ALLOW_TEXT_UPLOADS=1`
for the HTTP API); with them the text is given to the model directly instead of an image.

## Layout

| Path | Purpose |
|---|---|
| `config/settings.yaml`, `config/prompts/*.md` | all thresholds/weights/limits and per-agent prompts |
| `src/mailassistant/state.py`, `graph.py` | `MailState` + LangGraph wiring |
| `agents/` | supervisor (intake+voice), retrieval, interpreter (ReAct+ToT), critic, action (ledger-based reconciliation, retraction, queued email) |
| `tot/beam.py`, `tot/scoring.py` | beam search (3 / keep 2 / depth 2 / ≤ 9 candidates), rubric 40/25/25/10, gates 70/85/10; the quick (ReAct) and deep (tree-of-thought) paths are explained in depth in [`docs/quick-and-deep-paths.md`](docs/quick-and-deep-paths.md) |
| `memory/` | Chroma store (one paragraph per chunk, top-3, metadata filters, deletion across embedding spaces), profile, session summary, app DB (decisions, `action_ledger`, `lifecycle_ops`, delivery queue, telemetry) |
| `mcp/client.py` | MCP wrapper with the allow-list enforced **in code by agent name**; recipients limited to the care team |
| `safety/` | scam signals, prompt-injection detection, action policy / approval rules |
| `agents/qa.py`, `grounding.py` | the deterministic fallback for questions about earlier mail, and source-linked grounding checks (also used for the spoken reply after a photo) |
| `delivery.py` | retry worker for care-team email: backoff, bounded attempts, exactly-once delivery, visible failures |
| `coordination.py` | admission gate, per-letter locks and reset exclusion (single-process deployment) |
| `validation.py`, `settings_schema.py` | real date/time/amount validation and the strict `settings.yaml` schema |
| `telemetry.py`, `api/ops.py`, `web/ops.*` | per-call/agent/run recording (contextvar-propagated) and the engineering view |
| `service.py`, `api/main.py` | run graph per photo; `ask()` for questions; caregiver feedback (confirm / correct / delete / scam); FastAPI |
| `api/web.py`, `web/` | read-only JSON API plus the elder (`/elder`) and care-team (`/care`) browser apps |
| `serve.py` | launcher: reads the `server:` YAML (host list, port, key, HTTPS), validates and test-binds the addresses, then starts uvicorn |
| `llm.py`, `llm_offline.py`, `schemas.py` | OpenAI-compatible client for both providers (provider selection, json_schema, vision, retries, fallbacks), the test-only rule-based double, pydantic output schemas |
| `imagekit.py`, `evalkit.py`, `scripts/`, `tests/` | letter-to-photo renderer, corpus runner, benchmark, 40 fixtures (`tests/fixtures/make_corpus.py`) |

## Decisions worth knowing

- **Candidates reducer.** `candidates` is append-only but upserts by `branch_id`, so the Critic's scored copy replaces the
  unscored one and nothing is ever dropped (full audit trail). The Critic therefore also writes `selected`/`active_beam`.
- **Competing candidates.** The 10-point margin and evidence tie-break apply only between *different categories*;
  refinements of the same interpretation do not block verification.
- **Caregiver reruns.** `correct` resumes the checkpointed thread from `interpreter` (`run_generation` + 1, branch ids
  prefixed `R<n>-`) and the Action agent amends the original calendar event through its ledger slot. The caregiver's value is applied
  to the winning candidate **in code** (`validation.apply_corrections`, called by the Critic), because a real model re-reads the letter and
  may ignore the correction; if the model drops the calendar action on the rerun the entry's earlier action is carried forward, and a rerun
  caused by a correction can never retract the entry. `confirm` on an escalated letter counts as explicit approval and executes the confirmed candidate.
- **Chroma stays behind the Retrieval agent.** Marking documents verified / deleting them goes through
  `RetrievalAgent` helpers called by `MailService`.
- **Unreadable photo** short-circuits intake → respond ("please retake"); the user simply sends a new photo
  (no `interrupt()` pause in v1).
- **Questions about earlier mail.** `MailService.ask()` is a separate flow from the per-photo graph. The Retrieval agent
  assembles a knowledge bundle for the asking user only: an index of their letters (sender, the letter's own date, category,
  status, amounts), their calendar entries (read through the MCP allow-list as the `retrieval` agent, with `timing`
  upcoming/today/past and `days_until` computed in code, because models are unreliable at date arithmetic), and the full text
  of the most relevant letters (newest per topic by *letter date*, plus semantic matches from Chroma). The Supervisor
  answers from that bundle. Letter text only ever travels inside the `<untrusted_mail_text>` fence. Letters the care team has
  not confirmed are labelled UNVERIFIED and letters flagged as scams are labelled so; the prompt tells the model not to treat
  the former as fact and to warn about the latter. Before an answer is spoken, `grounding.py` checks it; any failure falls back to a deterministic answer built straight from the stored
  data (as it does when the model is unreachable). Questions and answers are logged for the care team, and deleting a letter or marking it a
  scam removes it (and its calendar entry) from future answers. What the care team decides is what the elder hears next: an
  unreviewed letter is described as still being checked, a confirmed one as confirmed (`care_team_confirmed`), a scam with a warning.
  A sender named in the question ("Social Security", "SSA", "Medicare") finds its letters by name, initials or distinctive word, and the
  deterministic fallback never says "I do not see that" about a letter that is stored: it says who sent it, its date, what kind of letter
  it is and where the review stands. `tests/integration/test_review_flow.py` runs every decision through a good model, a rambling model,
  a model that is down and the double.
  - *Every common form of a figure is a claim*: amounts (`$82.14`, `999 dollars`, `ninety-nine dollars`), dates (`25 March 2026`, `March
    twenty-fifth, twenty twenty-six`, `3/25/2026`), times (`10:30 AM`, `noon`, `half past ten`), relative durations (`in 15 days`), counts
    (`2 bills`) and payment status. **Any other figure left in the answer rejects it** instead of being ignored.
  - *Each claim is bound to its own subject*: the nearest mention of a sender or topic before it ("City Electric", "bill", "visit"), so an
    extra, unrelated citation cannot authorise a date or amount that belongs to something else. An owner or utility that no letter on file
    belongs to ("Acme Energy sent you 2 bills", "your gas bill") is rejected rather than widened to all citations. A sender-specific count
    counts only that sender's cited letters.
  - *What must match*: a full date exactly (a wrong year fails); a "due" date must be a due date, not the letter's own or scan date; an
    amount must come from a trusted source (never an unverified or scam letter); a total only when asked for, as the sum of at most three
    cited amounts; "overdue" needs a cited entry for that item that is really in the past; a duration keeps its direction (only words attached
    to it, like "15 days ago", make it past) and, if measured from another item ("15 days after your doctor visit"), must equal the two items'
    date difference; a balance must be the newest statement's; a confident answer must cite something real.
  - *Payment status is never known*: the system has no payment records, so "paid", "not paid", "unpaid", "still owe" and "outstanding" are
    rejected unless hedged for that very item ("I cannot tell if it was paid").
  - *Read per clause*: split at `;`, "but", "while", ", and", dashes, parentheses and colons, so a hedge, a past-tense word or a sender named in
    another clause cannot excuse a claim.
  - *Limits*: this is a conservative word-level check on stated figures, not an understanding of the sentence. An unusually phrased correct
    answer (or an elliptical count like "1 from Metro Water") may fall back; an owner written in a form none of the patterns recognise may not be
    caught. Source-bound structured claims would be the stronger design and are not built.
  - The spoken reply after a photo gets the same treatment: its amounts, dates and times must be on that letter, a bill's amount must be stated,
    and it may not state durations, counts or payment status, or the checked template is used.
  - The knowledge bundle searches the *whole* archive (topic, a sender named in the question, meaning via Chroma, and the letters behind listed
    calendar entries) before it is cut to the prompt budget, puts upcoming calendar entries first (the recent past first when the question is about the
    past), and carries `coverage` (what was left out); an answer that says something is absent while coverage is incomplete gets "I may not
    have looked at all of your older mail".
- **What the app says matches what happened (hardening: reliability, safety and data handling).**
  - *Actions* go through an **action ledger** (`action_ledger` table): one slot per logical action with the desired state, the external
    resource id and a claim, so A -> B -> A ends at A, a repeat is not a second effect, and the calendar is read back (and repaired if
    it drifted) before success is recorded. Duplicate and conflict checks are per owner and are one step with the write (per person and day, across documents), so scanning one bill twice at once makes one reminder. An action a letter no longer wants is retracted (read back) or reported to the care team, never left behind as current.
  - *Deletion and scam retraction* are tracked operations (`lifecycle_ops`): the letter disappears at once, but each cleanup step
    (calendar, vectors in every embedding space, photo, queued email, saved state) is confirmed separately. Nothing says "deleted"
    until all are; unfinished ones are shown in the engineering Health tab, retried at startup and with **Retry now**
    (`POST /api/ops/lifecycle/retry`).
  - *Email to the care team* that cannot be sent is **queued, retried with backoff, delivered exactly once** and shown if it
    ultimately fails (`delivery.py`, `retry_queue` states pending / in_progress / delivered / failed; settings block `delivery:`;
    `POST /api/ops/delivery/retry`). An uncertain attempt is safe to repeat because the message carries a dedupe key. Attempts run under the same per-letter lock as delete / scam / correction, completion is bound to the version the notice described, and a deleted letter's notices are never sent.
  - *A model failing* at any step (`provider_failure` in the state): nothing is verified or written, the care team gets a case that
    says the automatic check could not run, the elder is told exactly that in fixed wording, and the run explanation shows the
    cause. Provider errors that nothing absorbed return 503 with a `diagnostic_id`; programming errors are never swallowed and
    return 500 with a reference that is also in the server log.
  - *Input validation*: `settings.yaml` is checked against a strict schema at load (unknown keys, wrong types, quoted booleans and
    impossible combinations are errors naming the path); dates and times from models or caregivers must be real, and an amount must be a whole valid figure (`$82.14`, not `-$82.14`, `$82.141` or `$1e99`).
  - *Coordination* (`coordination.py`): every operation that changes data is admitted through one gate; a reset closes it (new work
    gets 503 + `Retry-After`), `force` waits up to 30 s for running work to finish (so it cannot repopulate the stores) and otherwise
    refuses having deleted nothing; operations on one letter are serialised; profile and session updates are atomic.
    **Supported deployment: one server process.** Running several processes on one data directory is not supported (it would need
    durable claims instead of in-process locks).
- **Calendar entries are constrained in code.** Only medical appointments and bills may create a calendar entry, and a
  clock time must literally appear in the letter (`unauthorized_action` / `unsupported_time` hard rejects), because the live
  model once invented "Review Bank Statement, 9:00 AM" for a statement.
- **Calendar/Email** are sandboxes (persisted in the app DB when running the server) behind the `MCPBackend` protocol; wire real
  MCP server sessions by registering them in `MCPClient({...})`. The allow-list, recipient restriction and audit log live in
  the client. The sandbox email accepts an extra `metadata` argument (`document_id`, `kind`) that the care view uses to link
  emails and calendar events to letters; real adapters can drop it. The care view lists events/emails through optional
  `list_all_events()` / `list_all_messages()` hooks on the backends.
- The HTTP API and web apps have an optional `X-API-Key` (`MAILASSISTANT_API_KEY`) but no user accounts: the care view's
  "Watching" box just selects a `user_id`. Put the server behind real authentication before exposing it.

`tests/` run on the rule-based double and therefore validate plumbing, gates and safety rules; model quality is measured
by `pytest -m live` and `scripts/run_benchmark.py` against the local models.

**What the offline suite cannot show.** The double always does what the prompt asks, which a real model does not. Running the server against
the local models found a real defect the offline tests could not: a caregiver correction was never applied because the model re-read the
letter and ignored it (and a later correction made the model drop the calendar action, which the lifecycle logic then treated as a removal).
Both are fixed in code and covered by tests that use a model that ignores corrections or drops actions. Before a release, run
`pytest -m live`, `scripts/run_benchmark.py --images --degraded`, and a pass through the web apps on the real models.
