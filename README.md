# Physical Mail Assistant

A multi-agent assistant that helps an older adult with paper mail. They photograph a letter; five cooperating agents
(LangGraph) read it, interpret it, double-check it, and then either act (add a bill or appointment to a calendar, tell the
care team) or hand it to a person when they are not sure. There are three browser apps: `/elder` (large-type, one button),
`/care` (the care team's calendar, emails and review queue) and `/ops` (engineering view).

The language models are reached through an OpenAI-compatible API. Pick **one**:

| | Local LLMs (LM Studio) | Google AI Studio (Gemini) |
|---|---|---|
| Where letters go | nowhere, they stay on your machine | **to Google** |
| Needs | a machine that can run a ~35B model, LM Studio | a free API key |
| Speed per letter | about 10-40 s | about 8-40 s |

This is the short guide. Design, every setting, the benchmark and the engineering notes are in
[`README_DETAILED.md`](README_DETAILED.md); how the quick and deep reasoning paths work is in
[`docs/quick-and-deep-paths.md`](docs/quick-and-deep-paths.md).

## 1. Install

You need Python **3.10 or newer** (developed on 3.12). Run everything from this directory.

```bash
uv venv --seed --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

No `uv`? Use `python3.12 -m venv .venv` then `.venv/bin/pip install -e ".[dev]"`.

## 2. Choose where the models run

### Option A: local LLMs (LM Studio, the default)

1. In [LM Studio](https://lmstudio.ai) download these two models: `qwen/qwen3.6-35b-a3b` (reads photos, so it must be
   vision-capable) and `google/gemma-4-26b-a4b-qat` (the independent checker).
2. Load both, start the local server on **port 1235**, and check it:

   ```bash
   curl -s localhost:1235/v1/models
   ```

   You should see both model names. The first request to each model is slow while LM Studio loads it.

That is all: `config/settings.yaml` already points at `http://localhost:1235/v1`. To use other models or another address
set `MODEL_FAST_MODEL`, `MODEL_STRONG_MODEL`, `MODEL_STRONG_MODEL_B` or `LLM_BASE_URL` (see `.env.example`).

### Option B: Google AI Studio (Gemini)

1. Create a key at <https://aistudio.google.com/apikey>.
2. Put it in the git-ignored file `config/settings.local.yaml` (create it; it is merged over `settings.yaml`):

   ```yaml
   llm:
     provider: cloud
     providers:
       cloud:
         api_key: "paste-your-key-here"
   ```

   Or skip the file and use environment variables for one run:
   `export MAILASSISTANT_LLM_PROVIDER=cloud LLM_API_KEY=paste-your-key-here`.

Never commit a key. Photos and text of letters are sent to Google in this mode, so use sample letters.
To go back to local models, set `provider: local` (or `MAILASSISTANT_LLM_PROVIDER=local`).

## 3. Run it

```bash
.venv/bin/python scripts/seed_chroma.py --user demo-user --caregiver maria@family.example
MAILASSISTANT_ALLOW_TEXT_UPLOADS=1 .venv/bin/python -m mailassistant.serve
```

The first line creates a demo user and some past letters (state is kept in `./data/`; delete that folder to start over).
The second starts the server on <http://127.0.0.1:8000>. Open:

| URL | Who |
|---|---|
| <http://localhost:8000/elder> | the person receiving mail |
| <http://localhost:8000/care> | the care team |
| <http://localhost:8000/ops> | engineering view; **Health** tab shows which provider is active and whether it is reachable |

**Try it** with two browser windows, `/care` and `/elder`. In `/elder` press **Take a picture of my mail** and choose a
photo from [`tests/synthetic-data/`](tests/synthetic-data) (22 sample letters: bills, Medicare and Social Security notices),
or use **Demo: use a sample letter** and pick one. After the models finish, `/care` shows the calendar entry, the email sent
to the care team and, for uncertain letters, a card under **Needs review** where you can **Confirm**, **Correct a detail**,
**Mark as scam** or **Delete**. Then ask the elder app a question such as "Did I get anything from Social Security?";
the answer reflects what the care team decided.

No browser? Check the server and send a letter from the command line:

```bash
curl -s localhost:8000/health
curl -s -F user_id=demo-user -F image=@"tests/synthetic-data/bill_2_electric_dec10.png" localhost:8000/mail
```

`.venv/bin/python scripts/demo.py` runs six sample letters through the agents without the web server.

## 4. Run the tests

```bash
.venv/bin/python -m pytest -q                                  # 894 tests, about a minute, no model needed
.venv/bin/python -m pytest -q --llm=local tests/unit           # the same tests on the local models (slow)
.venv/bin/python -m pytest -m live -v                          # real-model checks (needs LM Studio; cloud ones need a key)
.venv/bin/python scripts/run_suite_local.py                    # the whole suite on the local models, 25 tests per batch, resumable
```

The default run uses a built-in rule-based stand-in for the models, so it works offline. Details in
[`README_DETAILED.md`](README_DETAILED.md#3-run-the-tests-confirms-the-install).

## Troubleshooting

- **"I am having trouble reading letters right now"**: the model server is not reachable. Local: is LM Studio serving on port
  1235 with both models loaded (`curl -s localhost:1235/v1/models`)? Cloud: is the key set (`/ops` → Health)?
- **A `.txt` upload is refused**: start the server with `MAILASSISTANT_ALLOW_TEXT_UPLOADS=1` as above (PNG and JPEG photos need no flag).
- **Care-team emails fail**: run the seed command (it sets the care-team address), or set `CARE_TEAM_EMAILS=you@example.com`. Email is simulated
  locally; it appears in `/care` under **Emails**.
- **Port 8000 is busy**: set `MAILASSISTANT_PORT=8001`.
- **Slow first letter** with local models: LM Studio is loading them; later letters are faster.
- **Editor says "No module named pip"**: you created the venv without `--seed`; run `uv pip install --python .venv/bin/python pip`.
