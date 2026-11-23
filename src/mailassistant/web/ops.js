"use strict";
(() => {
  const { h, clear, json, postJson } = MA;
  const view = document.getElementById("view");
  const tabsEl = document.getElementById("tabs");
  const drawer = document.getElementById("drawer");
  const toasts = document.getElementById("toasts");
  const liveEl = document.getElementById("live");
  const windowEl = document.getElementById("window");

  const TABS = [["overview", "Overview"], ["agents", "Agents"], ["models", "Models & calls"], ["runs", "Runs"], ["errors", "Errors"], ["health", "Health"], ["config", "Config"], ["data", "Data"]];
  const S = { tab: TABS.some((t) => "#" + t[0] === location.hash) ? location.hash.slice(1) : "overview", hours: 24, data: {}, stamp: {}, runFilter: { kind: "", outcome: "" }, openRun: null, ping: null, wfCompact: false };

  // ---- formatting ---------------------------------------------------------------------------------------------------
  const ms = (v) => (v === null || v === undefined ? "—" : v >= 10000 ? (v / 1000).toFixed(1) + " s" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : Math.round(v) + " ms");
  const sec = (v) => (v === null || v === undefined ? "—" : v.toFixed(1) + " s");
  const num = (v) => (v === null || v === undefined ? "—" : Number(v).toLocaleString());
  const rate = (a, b) => (b ? (100 * a / b).toFixed(1) + "%" : "—");
  const toast = (text) => { const t = h("button", { type: "button", class: "toast", onclick: () => t.remove() }, text); toasts.append(t); setTimeout(() => t.remove(), 7000); };

  function bar(value, max, cls) {
    const fill = h("div", { class: "bar " + (cls || "") });
    fill.style.width = (max ? Math.max(1, Math.min(100, (100 * value) / max)) : 0) + "%";
    return h("div", { class: "bar-track" }, fill);
  }
  // A card that explains itself: the sentence shows on hover/keyboard focus and is also read by screen readers.
  function tip(el, text) {
    el.classList.add("tip");
    el.setAttribute("tabindex", "0");
    el.setAttribute("data-tip", text);
    el.append(h("span", { class: "visually-hidden" }, " — " + text));
    return el;
  }
  function kpi(label, value, sub, tone, tipText) {
    const card = h("div", { class: "kpi " + (tone || "") }, h("strong", {}, value), h("span", {}, label), sub ? h("small", {}, sub) : null);
    return tipText ? tip(card, tipText) : card;
  }
  function table(headers, rows, onRow) {
    return h("table", { class: "table compact ops-table" }, h("thead", {}, h("tr", {}, headers.map((t) => h("th", {}, t)))),
      h("tbody", {}, rows.map((cells, i) => h("tr", onRow ? { class: "click", tabindex: "0", onclick: () => onRow(i), onkeydown: (e) => { if (e.key === "Enter") onRow(i); } } : {}, cells.map((c) => h("td", {}, c))))));
  }
  const badge = (text, kind) => h("span", { class: "badge " + (kind || "") }, text);
  const empty = (t) => h("p", { class: "empty" }, t);

  // ---- tabs ---------------------------------------------------------------------------------------------------------
  function renderTabs() {
    clear(tabsEl);
    for (const [id, label] of TABS) {
      const n = id === "errors" && S.data.summary ? S.data.summary.calls.failed + S.data.summary.calls.truncated : 0;
      tabsEl.append(h("button", { type: "button", role: "tab", class: "tab" + (S.tab === id ? " active" : ""), "aria-selected": String(S.tab === id),
        onclick: () => { S.tab = id; location.hash = id; load(true); } }, label, n ? h("span", { class: "count alert" }, n) : null));
    }
  }

  // ---- overview -----------------------------------------------------------------------------------------------------
  function renderOverview() {
    const s = S.data.summary;
    if (!s) return view.append(empty("Loading…"));
    const c = s.calls, r = s.runs;
    const outcomeRows = r.outcomes.map((o) => [o.kind, o.outcome, num(o.n)]);
    const q = s.quality;
    const dist = (obj) => Object.entries(obj).sort((a, b) => b[1] - a[1]);
    const maxV = Math.max(1, ...Object.values(q.verdicts), ...Object.values(q.modes), ...Object.values(q.hard_rejects));
    const distBlock = (title, obj, cls, tipText) => tip(h("div", { class: "panel" }, h("h3", {}, title),
      Object.keys(obj).length ? dist(obj).map(([k, v]) => h("div", { class: "dist-row" }, h("span", {}, k), bar(v, maxV, cls), h("strong", {}, v))) : empty("none")), tipText);
    view.append(
      h("div", { class: "kpis" },
        kpi("letters", num(r.outcomes.filter((o) => o.kind === "letter").reduce((a, o) => a + o.n, 0)), "p50 " + sec(r.letter_s.p50) + " · p95 " + sec(r.letter_s.p95) + " · max " + sec(r.letter_s.max), "",
          "Pictures of letters processed in this window; the times are seconds from upload to the spoken answer (p50 = typical, p95 = nearly the slowest, max = slowest)."),
        kpi("questions", num(r.outcomes.filter((o) => o.kind === "question").reduce((a, o) => a + o.n, 0)), "p50 " + sec(r.question_s.p50) + " · p95 " + sec(r.question_s.p95), "",
          "Questions the elder asked about earlier mail, with the seconds taken to answer each one (typical and nearly the slowest)."),
        kpi("model calls", num(c.total), "p50 " + ms(c.latency_ms.p50) + " · p95 " + ms(c.latency_ms.p95), "",
          "Every request any agent sent to a language model (a failed attempt and its retry count separately); p50 and p95 are the typical and nearly-worst time of a single call."),
        kpi("failed calls", num(c.failed), rate(c.failed, c.total) + " of calls", c.failed ? "bad" : "good",
          "Call attempts that did not give a usable answer (server error, unreachable server, or invalid JSON); a retry may still have succeeded, so this is not the same as a failed letter."),
        kpi("retries (re-prompts)", num(c.retries), num(c.validation_failures) + " schema failures", c.retries ? "warn" : "good",
          "Second attempts: the first reply was invalid, so the model was asked again with the error message; the line below counts how many failures were invalid-JSON/schema problems."),
        kpi("server unreachable", num(c.unavailable), "", c.unavailable ? "bad" : "good",
          "Calls that could not reach the model server at all, usually because it is stopped, still starting, or the URL is wrong; these are not retried."),
        kpi("truncated replies", num(c.truncated), "finish_reason = length", c.truncated ? "bad" : "good",
          "Replies cut off because they hit the token limit, which usually breaks the JSON; raise llm.max_tokens or shorten the prompt if this is not zero."),
        kpi("slow calls", num(c.slow), "over the slow threshold", c.slow ? "warn" : "good",
          "Calls slower than the slow-call threshold (ops.slow_call_s), often a sign that the model server was reloading or swapping a model."),
        kpi("prompt tokens", num(c.prompt_tokens), "", "",
          "Total tokens sent to the models (instructions, letter text and context); bigger prompts mean slower calls."),
        kpi("completion tokens", num(c.completion_tokens), num(c.reasoning_tokens) + " reasoning", "",
          "Total tokens the models wrote back, including any hidden “reasoning” tokens counted underneath."),
        kpi("tokens / second (p50)", c.tokens_per_second_p50 === null ? "—" : c.tokens_per_second_p50.toFixed(1), "", "",
          "Typical generation speed (median completion tokens per second of call time); a drop usually means the server is overloaded or swapping models."),
        kpi("failed runs", num(r.failed), "", r.failed ? "bad" : "good",
          "Whole letters or questions that crashed with an exception instead of finishing with an answer; open them in the Runs tab.")),
      h("div", { class: "grid2" },
        tip(h("div", { class: "panel" }, h("h3", {}, "Run outcomes"), outcomeRows.length ? table(["kind", "outcome", "runs"], outcomeRows) : empty("No runs in this window.")),
          "How each letter or question ended: verified (acted on), escalated (sent to the care team), retake (asked for a new photo), answered or unanswered."),
        distBlock("Critic verdicts", q.verdicts, "good", "The independent critic's decision for each processed letter: verified, revise (try again) or escalate to the care team."),
        distBlock("Interpreter mode", q.modes, "", "How letters were read: react is the quick single-reading path for routine mail, tot is the slower tree-of-thought path used for ambiguous or high-stakes mail."),
        distBlock("Hard rejects (evidence / policy)", q.hard_rejects, "bad", "Candidate readings thrown out by fixed code checks, not by the model: a quote not found in the letter, a forbidden action, or a calendar time that is not printed in the letter."),
        tip(h("div", { class: "panel" }, h("h3", {}, "Why letters were escalated"),
          q.escalation_reasons.length ? h("ul", { class: "plain-list" }, q.escalation_reasons.map(([t, n]) => h("li", {}, n + "× " + t))) : empty("Nothing escalated.")),
          "The final reason the critic gave when a letter was sent to the care team, most common first; use it to see whether prompts, thresholds or the model need attention.")),
      tip(h("div", { class: "panel" }, h("h3", {}, "Slowest model calls"),
        s.slowest.length ? table(["when", "agent", "role", "model", "attempt", "duration", "tokens out", ""],
          s.slowest.map((x) => [MA.ago(x.ts), x.node || "—", x.role, x.model, x.attempt, sec(x.duration_s), num(x.completion_tokens), x.ok ? "" : badge("failed", "bad")]),
          (i) => openRun(s.slowest[i].run_id)) : empty("No calls yet.")),
        "The ten longest single model calls in this window; click a row to open its whole run and see what else was happening at the time."));
  }

  // ---- agents -------------------------------------------------------------------------------------------------------
  const AD = AGENT_DOCS;
  const agentOfNode = (node) => (AD.AGENTS.find((a) => a.nodes.includes(node)) || {}).name || "";
  const dl = (rows) => h("dl", { class: "ag-dl" }, rows.filter(Boolean).map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]).flat());
  const chips = (items, cls) => items.length ? items.map((t) => h("code", { class: "chip " + (cls || "") }, t)) : h("span", { class: "muted" }, "none");

  function flow(title, steps, byNode, statsFor) {
    const row = h("div", { class: "ag-flow" });
    steps.forEach(([node, label], i) => {
      const ag = AD.AGENTS.find((a) => a.nodes.includes(node));
      const st = statsFor(node);
      if (i) row.append(h("span", { class: "ag-arrow", "aria-hidden": "true" }, "→"));
      row.append(h("button", { type: "button", class: "ag-step ag-" + ag.color, onclick: () => { const t = document.getElementById("agent-" + ag.id); if (t) t.scrollIntoView({ block: "start" }); } },
        h("strong", {}, label), h("small", {}, ag.name + " · " + node), h("small", {}, st ? "p50 " + ms(st.latency_ms.p50) : "no runs yet")));
    });
    return h("div", {}, h("h4", {}, title), row);
  }

  function agentCard(a, s, cfg) {
    const nodeStats = s.by_node.filter((n) => a.nodes.includes(n.node));
    const runs = nodeStats.reduce((x, n) => x + n.runs, 0), calls = nodeStats.reduce((x, n) => x + n.llm_calls, 0), failed = nodeStats.reduce((x, n) => x + n.failed, 0);
    const worst = Math.max(0, ...nodeStats.map((n) => n.latency_ms.p95 || 0));
    const llmCfg = cfg && a.llm ? cfg.settings.llm : null;
    const block = llmCfg ? llmCfg[a.llm.key] : null;
    const act = cfg ? cfg.llm_active : null;
    const model = block ? (act && act.models ? act.models[block.model] : null) || block.model : null;
    const temp = block ? (act && act.send_temperature === false ? " · temperature is not sent to " + act.provider + " (the model's default is used)" : " temperature " + block.temperature + (block.temperature_l2 !== undefined ? " (" + block.temperature_l2 + " for refinements)" : "")) : "";
    const seen = s.by_model.filter((m) => a.roles.includes(m.role)).map((m) => m.model).filter((m, i, all) => all.indexOf(m) === i);
    return h("section", { class: "panel ag-card ag-" + a.color, id: "agent-" + a.id },
      h("div", { class: "ag-head" }, h("h3", {}, a.name), a.llm ? badge("uses a language model", "") : badge("plain code, no model", "good"),
        h("span", { class: "ag-stats" }, num(runs) + " steps · " + num(calls) + " model calls · slowest p95 " + (runs ? ms(worst) : "—") + " · ", failed ? badge(failed + " failed", "bad") : "0 failed")),
      h("p", { class: "ag-job" }, a.job),
      h("h4", {}, "What it does, in order"), h("ol", { class: "ag-steps" }, a.steps.map((t) => h("li", {}, t))),
      h("h4", {}, "How it is mapped"),
      dl([
        ["Graph nodes", chips(a.nodes)],
        ["Model", a.llm ? h("span", {}, model ? [h("code", { class: "chip" }, block.model + " → " + model), temp, " — " + (act && act.send_temperature === false ? a.llm.noteNoTemp : a.llm.note),
          seen.length && seen.some((m) => m !== model) ? h("span", { class: "muted" }, " · calls in this window used: " + seen.join(", ") + " (an environment override or a different configured alias)") : null] : "loading…") : "none — this agent never calls a model",
        ],
        ["Model-call roles", chips(a.roles)],
        ["Prompt files", a.prompts.length ? a.prompts.map((t) => h("div", {}, h("code", { class: "chip" }, t))) : h("span", { class: "muted" }, "none")],
        ["Tools it may call", a.tools.read.length || a.tools.write.length ? h("div", {}, a.tools.read.length ? h("div", {}, h("span", { class: "muted" }, "read only: "), chips(a.tools.read, "read")) : null, a.tools.write.length ? h("div", {}, h("span", { class: "muted" }, "can change things: "), chips(a.tools.write, "write")) : null, h("small", { class: "muted" }, "allow-list enforced in mcp/client.py by agent name")) : h("span", { class: "muted" }, "none")],
        ["Reads from state", chips(a.reads)],
        ["Writes to state", chips(a.writes)],
        ["Hands off to", a.next],
        ["Rules enforced in code", h("ul", {}, a.rules.map((t) => h("li", {}, t)))],
        ["If it looks wrong", a.watch],
      ]));
  }

  function renderAgents() {
    const s = S.data.summary, cfg = S.data.config;
    if (!s) return view.append(empty("Loading…"));
    const byNode = Object.fromEntries(s.by_node.map((n) => [n.node, n]));
    const statsFor = (node) => byNode[node];
    view.append(h("h2", {}, "How the agents work"), h("p", { class: "muted ag-intro" }, AD.INTRO),
      h("div", { class: "panel" }, h("h3", {}, "The pipeline"),
        flow("When the elder uploads a picture", AD.LETTER_PATH, byNode, statsFor),
        flow("When the elder asks a question", AD.QUESTION_PATH, byNode, statsFor),
        h("h4", {}, "Where the path can branch"), h("ul", { class: "ag-branches" }, AD.BRANCHES.map((t) => h("li", {}, t))),
        h("p", { class: "muted" }, "Colours: ", ...AD.AGENTS.map((a) => h("span", { class: "ag-key ag-" + a.color }, a.name)), " Click a step to jump to its agent. Times are the median for the selected window.")),
      ...AD.AGENTS.map((a) => agentCard(a, s, cfg)));

    const roleRows = Object.keys(AD.ROLE_KEYS).map((role) => {
      const key = AD.ROLE_KEYS[role], block = cfg ? cfg.settings.llm[key] : null;
      const m = s.by_model.filter((x) => x.role === role);
      return [h("code", {}, role), (GLOSSARY.ROLES[role] || [role])[0], AD.AGENTS.find((a) => a.id === AD.ROLE_AGENT[role]).name, AD.ROLE_NODE[role], AD.ROLE_PROMPT[role],
        block ? block.model + " → " + ((cfg.llm_active && cfg.llm_active.models[block.model]) || block.model) : "…", num(m.reduce((x, y) => x + y.calls, 0)), m.length ? ms(Math.max(...m.map((y) => y.latency_ms.p50 || 0))) : "—"];
    });
    view.append(h("div", { class: "panel" }, h("h3", {}, "Model-call roles: who makes them, with what"),
      h("p", { class: "muted" }, "Every model call is tagged with a role. This maps each role to the agent and graph node that makes it, the prompt file it sends, and the model alias from config/settings.yaml (alias → model id, from the active provider) it runs on. Change a model in the settings file (llm.providers.<name>.models), not in the prompt."),
      table(["role", "what it is", "agent", "graph node", "prompt", "config alias → model", "calls", "p50"], roleRows)));

    const maxP95 = Math.max(1, ...s.by_node.map((n) => n.latency_ms.p95 || 0));
    const total = s.by_node.reduce((a, n) => a + (n.latency_ms.mean || 0), 0) || 1;
    view.append(h("h2", {}, "Per-agent performance"),
      h("p", { class: "muted" }, "Each row is one graph node (agent step). Time includes its model calls. Bars: p95 latency relative to the slowest agent. “Share” is the agent's mean time as a fraction of all agents' mean time."),
      s.by_node.length ? h("table", { class: "table compact ops-table" },
        h("thead", {}, h("tr", {}, ["agent", "runs", "p50", "p95", "max", "latency (p95)", "share", "model calls", "avg tokens in", "avg tokens out", "failed"].map((t) => h("th", {}, t)))),
        h("tbody", {}, s.by_node.map((n) => h("tr", {},
          h("td", {}, h("strong", {}, (GLOSSARY.NODES[n.node] || [n.node])[0]), h("br"), h("small", { class: "muted" }, agentOfNode(n.node) + " · " + n.node)), h("td", {}, num(n.runs)), h("td", {}, ms(n.latency_ms.p50)), h("td", {}, ms(n.latency_ms.p95)), h("td", {}, ms(n.latency_ms.max)),
          h("td", { class: "wide-cell" }, bar(n.latency_ms.p95 || 0, maxP95, n.latency_ms.p95 > 15000 ? "bad" : n.latency_ms.p95 > 5000 ? "warn" : "good")),
          h("td", {}, Math.round((100 * (n.latency_ms.mean || 0)) / total) + "%"), h("td", {}, num(n.llm_calls)),
          h("td", {}, num(n.prompt_tokens_avg)), h("td", {}, num(n.completion_tokens_avg)), h("td", {}, n.failed ? badge(n.failed, "bad") : "0"))))) : empty("No data in this window."));
  }

  // ---- models & calls ------------------------------------------------------------------------------------------------
  function renderModels() {
    const s = S.data.summary;
    if (!s) return view.append(empty("Loading…"));
    view.append(h("h2", {}, "Models and prompts"),
      h("p", { class: "muted" }, "One row per model and call role (the prompt/task). Tokens/s is completion tokens divided by wall time (median), so a model that is being reloaded by the server shows up as a slow p95/max with normal tokens/s elsewhere."),
      s.by_model.length ? table(["model", "role", "calls", "p50", "p95", "max", "tok/s", "avg in", "avg out", "failed", "retries", "truncated", "total time"],
        s.by_model.map((m) => [m.model, m.role, num(m.calls), ms(m.latency_ms.p50), ms(m.latency_ms.p95), ms(m.latency_ms.max),
          m.tokens_per_second === null ? "—" : m.tokens_per_second.toFixed(1), num(m.prompt_tokens_avg), num(m.completion_tokens_avg),
          m.failed ? badge(m.failed, "bad") : "0", m.retries ? badge(m.retries, "warn") : "0", m.truncated ? badge(m.truncated, "bad") : "0", sec(m.total_s)])) : empty("No model calls in this window."));
  }

  // ---- runs ---------------------------------------------------------------------------------------------------------
  function renderRuns() {
    const runs = S.data.runs;
    const sel = (key, opts) => h("select", { "aria-label": key, onchange: (e) => { S.runFilter[key] = e.target.value; load(true); } },
      opts.map(([v, l]) => h("option", { value: v, selected: S.runFilter[key] === v }, l)));
    view.append(h("h2", {}, "Runs"),
      h("div", { class: "filters" }, "Kind ", sel("kind", [["", "all"], ["letter", "letters"], ["question", "questions"]]),
        " Outcome ", sel("outcome", [["", "all"], ["verified", "verified"], ["escalated", "escalated"], ["retake", "retake"], ["answered", "answered"], ["unanswered", "unanswered"], ["error", "error"]])),
      runs ? (runs.length ? table(["when", "kind", "what", "outcome", "mode", "time", "calls", "tokens in/out", "model time", "failed calls", ""],
        runs.map((r) => [MA.ago(r.ts), r.kind, r.summary || "", r.outcome || "—", r.mode || "—", sec(r.duration_s), num(r.calls), num(r.prompt_tokens) + " / " + num(r.completion_tokens),
          sec(r.llm_s), r.failed_calls ? badge(r.failed_calls, "bad") : "0", r.ok ? "" : badge("error", "bad")]), (i) => openRun(runs[i].run_id)) : empty("No runs match.")) : empty("Loading…"));
  }

  async function openRun(runId) {
    S.openRun = runId;
    let d;
    try { d = await json("/api/ops/runs/" + encodeURIComponent(runId)); } catch (e) { toast("Could not load run: " + e.message); return; }
    const total = Math.max(1, d.run.duration_s * 1000, ...d.nodes.map((n) => n.offset_ms + n.duration_ms), ...d.calls.map((c) => c.offset_ms + c.duration_ms));
    const nodeInfo = (name) => GLOSSARY.NODES[name] || [name, "No description is available for this step."];
    const roleInfo = (r) => GLOSSARY.ROLES[r] || [r, "No description is available for this model call."];
    const tokensText = (c) => (c.prompt_tokens || 0).toLocaleString() + " tokens in → " + (c.completion_tokens || 0).toLocaleString() + " out" + (c.reasoning_tokens ? " (" + c.reasoning_tokens + " of them reasoning)" : "");

    function nodeNote(n) {
      const calls = d.calls.filter((c) => c.node === n.node);
      const bits = [nodeInfo(n.node)[1]];
      if (n.node === "interpreter" && calls.length) {
        bits.push(calls.some((c) => c.role.startsWith("interpret_tot")) ? "This run used the deep path (" + calls.length + " model call" + (calls.length === 1 ? "" : "s") + ")." : "This run used the quick path.");
      }
      if (n.node === "critic" && calls.length) bits.push("Judged " + calls.length + " candidate" + (calls.length === 1 ? "" : "s") + " with the model" + (calls.some((c) => !c.ok) ? " (" + calls.filter((c) => !c.ok).length + " attempt(s) failed)." : "."));
      bits.push(n.llm_calls ? "Took " + ms(n.duration_ms) + " including " + n.llm_calls + " model call" + (n.llm_calls === 1 ? "" : "s") + " (" + n.prompt_tokens.toLocaleString() + " tokens in, " + n.completion_tokens.toLocaleString() + " out)." : "Took " + ms(n.duration_ms) + "; no model call.");
      if (!n.ok) bits.push("This step raised an error: " + (n.error || "unknown") + ".");
      return bits.join(" ");
    }
    function callNote(c) {
      const bits = [roleInfo(c.role)[1]];
      if (c.attempt > 1) bits.push(GLOSSARY.RETRY);
      if (!c.ok) bits.push(GLOSSARY.FAILED + " " + (c.error ? "Reason: " + c.error.slice(0, 160) : ""));
      if (c.finish_reason === "length") bits.push(GLOSSARY.TRUNCATED);
      bits.push(c.model + " took " + ms(c.duration_ms) + " (" + tokensText(c) + (c.completion_tokens && c.duration_ms > 200 ? ", " + (c.completion_tokens / (c.duration_ms / 1000)).toFixed(0) + " tokens/s" : "") + ").");
      return bits.join(" ");
    }

    // one timeline row: friendly name + technical name, bar on the time axis, caption underneath, hover tooltip
    const lane = (friendly, technical, start, dur, cls, text, note, indent) => {
      const bar = h("div", { class: "wf-bar " + cls }, text || "");
      bar.style.left = (100 * start) / total + "%";
      bar.style.width = Math.max(0.6, (100 * dur) / total) + "%";
      const row = h("div", { class: "wf-row" + (indent ? " sub" : "") },
        h("div", { class: "wf-label" }, h("strong", {}, (indent ? "↳ " : "") + friendly), h("small", {}, technical)), h("div", { class: "wf-track" }, bar));
      tip(row, note);
      return h("div", { class: "wf-group" }, row, h("div", { class: "wf-note" + (indent ? " sub" : "") }, note));
    };
    const rows = [];
    for (const n of d.nodes) {
      rows.push(lane(nodeInfo(n.node)[0] + (n.ok ? "" : " ✗"), n.node, n.offset_ms, n.duration_ms, "node" + (n.ok ? "" : " bad"), ms(n.duration_ms) + " · " + n.llm_calls + " calls", nodeNote(n), false));
      for (const c of d.calls.filter((x) => x.node === n.node)) {
        rows.push(lane(roleInfo(c.role)[0] + (c.attempt > 1 ? " (retry)" : ""), c.role, c.offset_ms, c.duration_ms, "call" + (c.ok ? "" : " bad") + (c.finish_reason === "length" ? " warn" : ""),
          ms(c.duration_ms) + (c.completion_tokens ? " · " + c.completion_tokens + " tok" : ""), callNote(c), true));
      }
    }
    for (const c of d.calls.filter((x) => !d.nodes.some((n) => n.node === x.node))) rows.push(lane(roleInfo(c.role)[0], c.role, c.offset_ms, c.duration_ms, "call" + (c.ok ? "" : " bad"), ms(c.duration_ms), callNote(c), false));

    // one paragraph: what happened and where the time went
    function runStory() {
      const r = d.run, modelMs = d.calls.reduce((a, c) => a + c.duration_ms, 0), totalMs = Math.max(1, r.duration_s * 1000);
      const path = { react: "quick (ReAct) path", tot: "deep (tree-of-thought) path", llm: "model-written answer", fallback: "answer built from stored data (the model's answer failed the checks)", unavailable: "answer built from stored data (model unavailable)", empty: "no stored letters yet" }[r.mode] || (r.mode ? r.mode : "");
      const slow = d.nodes.slice().sort((a, b) => b.duration_ms - a.duration_ms)[0];
      const inTok = d.calls.reduce((a, c) => a + (c.prompt_tokens || 0), 0), outTok = d.calls.reduce((a, c) => a + (c.completion_tokens || 0), 0);
      const parts = [(r.kind === "letter" ? "This letter" : "This question") + " ended “" + (r.outcome || "unknown") + "” after " + sec(r.duration_s) + (path ? " on the " + path : "") + "."];
      parts.push(d.calls.length ? d.calls.length + " model call" + (d.calls.length === 1 ? "" : "s") + " used " + inTok.toLocaleString() + " tokens in and " + outTok.toLocaleString() + " out; the models were busy for " + sec(modelMs / 1000) + " (" + Math.round((100 * modelMs) / totalMs) + "% of the run)." : "No model was called.");
      if (slow) parts.push("The slowest step was “" + nodeInfo(slow.node)[0] + "” at " + ms(slow.duration_ms) + " (" + Math.round((100 * slow.duration_ms) / totalMs) + "% of the run).");
      const retries = d.calls.filter((c) => c.attempt > 1).length, failed = d.calls.filter((c) => !c.ok).length;
      if (retries || failed) parts.push(failed + " call attempt" + (failed === 1 ? "" : "s") + " failed" + (retries ? " and " + retries + " retried" : "") + " — see the red bars.");
      return parts.join(" ");
    }
    const explain = h("input", { type: "checkbox", id: "wf-explain", checked: !S.wfCompact });
    const waterfall = h("div", { class: "waterfall" + (S.wfCompact ? " compact" : "") }, rows.length ? rows : empty("No timing rows were recorded for this run."));
    explain.addEventListener("change", () => { S.wfCompact = !explain.checked; waterfall.classList.toggle("compact", S.wfCompact); });
    const timeline = h("section", { class: "panel" }, h("h3", {}, "Timeline (total " + ms(total) + ")"),
      h("p", { class: "story" }, runStory()),
      h("p", { class: "muted legend" }, "How to read it: dark bars are agent steps; lighter bars are the model calls made inside them. A bar's position and width show when it started and how long it took. ", h("span", { class: "key bad" }, "red"), " = a failed attempt, ", h("span", { class: "key warn" }, "amber"), " = a reply cut off at the token limit. Hover a row for what it does."),
      h("label", { class: "wf-toggle", for: "wf-explain" }, explain, " Show a one-line explanation under every row"),
      waterfall);

    clear(drawer);
    drawer.append(
      h("div", { class: "drawer-head" }, h("h2", {}, (d.run.kind === "letter" ? "Letter run" : "Question run") + " · " + sec(d.run.duration_s)), h("button", { type: "button", class: "btn", onclick: () => { drawer.classList.add("hidden"); S.openRun = null; }, "aria-label": "Close" }, "✕")),
      h("p", { class: "muted" }, d.run.ts + " · outcome " + (d.run.outcome || "—") + " · mode " + (d.run.mode || "—") + " · user " + (d.run.user_id || "—") + " · " + d.run.run_id),
      d.run.summary ? h("blockquote", {}, d.run.summary) : null,
      d.run.error ? h("p", { class: "note bad-note" }, "Run failed: " + d.run.error) : null,
      d.run.document_id ? h("p", {}, h("a", { href: "/care#letter-" + d.run.document_id, target: "_blank", rel: "noopener" }, "Open the letter in the care view")) : null,
      d.run.kind === "letter" ? OpsVerdict.render(d.verdict) : null,
      timeline,
      h("section", { class: "panel" }, h("h3", {}, "Model calls (" + d.calls.length + ")"),
        d.calls.length ? table(["agent", "role", "model", "try", "time", "in", "out", "reasoning", "finish", "schema", "result"],
          d.calls.map((c) => [c.node ? nodeInfo(c.node)[0] : "—", roleInfo(c.role)[0] + " (" + c.role + ")", c.model, c.attempt, ms(c.duration_ms), num(c.prompt_tokens), num(c.completion_tokens), num(c.reasoning_tokens), c.finish_reason || "—", c.schema_mode || "—",
            c.ok ? badge("ok", "handled") : badge(c.error_class || "failed", "bad")])) : empty("No model calls (no LLM involved or telemetry was off).")),
      ...d.calls.filter((c) => !c.ok || c.request_preview || c.response_preview).map((c) => h("details", { class: "panel" },
        h("summary", {}, c.role + " try " + c.attempt + (c.ok ? " (ok)" : " — " + (c.error_class || "failed"))),
        c.error ? h("pre", { class: "mail-body" }, c.error) : null,
        c.request_preview ? [h("h4", {}, "Request (redacted preview)"), h("pre", { class: "mail-body" }, c.request_preview)] : null,
        c.response_preview ? [h("h4", {}, "Reply (redacted preview)"), h("pre", { class: "mail-body" }, c.response_preview)] : null)),
      !d.capture_payloads ? h("p", { class: "muted" }, "Prompt/reply previews are off. Turn on “capture payloads” in the Errors tab to store redacted previews for new runs (it keeps letter text in the database).") : null,
      d.trace.length ? h("section", { class: "panel" }, h("h3", {}, "Graph trace (message log)"),
        table(["node", "time", "tokens", "summary"], d.trace.map((t) => [t.node, ms(t.latency_ms), num(t.tokens), t.summary]))) : null);
    drawer.classList.remove("hidden");
    drawer.scrollTop = 0;
  }

  // ---- errors -------------------------------------------------------------------------------------------------------
  function renderErrors() {
    const e = S.data.errors;
    if (!e) return view.append(empty("Loading…"));
    const toggle = h("button", { type: "button", class: "btn " + (e.capture_payloads ? "bad" : ""), onclick: async () => {
      const res = await postJson("/api/ops/capture", { enabled: !e.capture_payloads });
      toast("Payload capture " + (res.capture_payloads ? "ON: new runs store redacted prompt/reply previews" : "OFF")); load(true);
    } }, e.capture_payloads ? "Capture payloads: ON (click to turn off)" : "Capture payloads: off (click to turn on)");
    view.append(h("h2", {}, "Errors, retries and truncations"),
      h("p", { class: "muted" }, "Failed model calls, re-prompts after invalid JSON, unreachable server, and replies cut off at the token limit. Click a row to see the whole run."),
      h("div", { class: "filters" }, toggle),
      e.groups.length ? h("div", { class: "panel" }, h("h3", {}, "By type"), table(["role", "model", "class", "count"], e.groups.map((g) => [g.role, g.model, badge(g.class, g.class === "retried" ? "warn" : "bad"), num(g.n)]))) : h("p", { class: "note" }, "No errors in this window. 🎉"),
      e.failed_nodes.length ? h("div", { class: "panel" }, h("h3", {}, "Agent steps that raised an exception"), table(["when", "agent", "error"], e.failed_nodes.map((n) => [MA.ago(n.ts), n.node, n.error]), (i) => openRun(e.failed_nodes[i].run_id))) : null,
      e.failed_runs.length ? h("div", { class: "panel" }, h("h3", {}, "Failed runs"), table(["when", "kind", "error"], e.failed_runs.map((r) => [MA.ago(r.ts), r.kind, r.error]), (i) => openRun(e.failed_runs[i].run_id))) : null,
      e.calls.length ? h("div", { class: "panel" }, h("h3", {}, "Recent problem calls"),
        table(["when", "agent", "role", "model", "try", "time", "class", "detail"], e.calls.map((c) => [MA.ago(c.ts), c.node || "—", c.role, c.model, c.attempt, ms(c.duration_ms),
          badge(c.error_class || (c.finish_reason === "length" ? "truncated" : "retried"), "bad"), (c.error || c.finish_reason || "").slice(0, 160)]), (i) => openRun(e.calls[i].run_id))) : null);
  }

  // ---- health -------------------------------------------------------------------------------------------------------
  function renderHealth() {
    const hl = S.data.health;
    if (!hl) return view.append(empty("Loading…"));
    const l = hl.llm;
    const pingOut = h("div", { id: "ping-out" });
    const showPing = () => {
      clear(pingOut);
      if (!S.ping) return;
      if (S.ping.error) pingOut.append(h("p", { class: "note bad-note" }, S.ping.error));
      else pingOut.append(S.ping.results.length ? table(["alias", "model", "result", "seconds"], S.ping.results.map((r) => [r.alias, r.model, r.ok ? badge("ok", "handled") : badge(r.error || "failed", "bad"), r.seconds.toFixed(2)])) : empty(S.ping.note),
        h("p", { class: "muted" }, (S.ping.results.length ? S.ping.note : "") + " (" + S.ping.at + ")"));
    };
    const pingBtn = h("button", { type: "button", class: "btn primary", onclick: async () => {
      pingBtn.disabled = true; pingBtn.textContent = "Pinging…";
      try { const res = await postJson("/api/ops/ping", {}); S.ping = { ...res, at: new Date().toLocaleTimeString() }; }
      catch (e) { S.ping = { error: e.message, at: new Date().toLocaleTimeString() }; }
      pingBtn.disabled = false; pingBtn.textContent = "Ping every configured model"; showPing();
    } }, "Ping every configured model");
    showPing();
    view.append(h("h2", {}, "Health"),
      h("div", { class: "kpis" },
        kpi("model provider", l.provider === "offline" ? "offline (test)" : l.provider, (l.remote ? "cloud · " : "on-device · ") + (l.base_url || ""), l.remote ? "warn" : ""),
        l.remote ? kpi("API key", l.api_key_set ? "set" : "MISSING", l.api_key_set ? "from llm.providers." + l.provider + ".api_key" : "set llm.providers." + l.provider + ".api_key in settings.yaml", l.api_key_set ? "good" : "bad") : null,
        kpi(l.remote ? "provider reachable" : "server reachable", l.reachable === null ? "n/a" : l.reachable ? "yes" : "NO", l.latency_ms ? "/models in " + l.latency_ms + " ms" : (l.error || ""), l.reachable === false ? "bad" : "good"),
        kpi("embedder", hl.embedder, hl.chroma_available ? "Chroma available" : "Chroma unavailable", hl.chroma_available ? "" : "bad"),
        kpi("emails waiting to send", num(hl.deliveries.waiting), "retried automatically", hl.deliveries.waiting ? "warn" : "good"),
        kpi("emails given up on", num(hl.deliveries.failed.length), hl.deliveries.failed.length ? "see below" : "", hl.deliveries.failed.length ? "bad" : "good"),
        kpi("unfinished deletions", num((hl.unfinished_cleanups || []).length), (hl.unfinished_cleanups || []).length ? "see below" : "", (hl.unfinished_cleanups || []).length ? "bad" : "good"),
        kpi("uptime", Math.floor(hl.uptime_s / 60) + " min"), kpi("payload capture", hl.ops.capture_payloads ? "ON" : "off", "retention " + hl.ops.retention_days + " d", hl.ops.capture_payloads ? "warn" : "")),
      h("div", { class: "panel" }, h("h3", {}, "Configured models"),
        table(l.remote ? ["alias", "model", "available from the provider"] : ["alias", "model", "served by the server", "loaded in memory"], hl.models.map((m) => [m.alias, m.model,
          m.served === null ? "n/a" : m.served ? badge("yes", "handled") : badge("MISSING", "bad")].concat(l.remote ? [] : [m.loaded === null ? "n/a" : m.loaded ? badge("loaded", "handled") : badge("not loaded", "warn")]))),
        h("p", { class: "muted" }, l.remote ? "Hosted models are always ready; slow calls here are network latency or provider load, and rate limits (HTTP 429) are retried automatically with backoff. Letters are sent to this provider."
          : "Servers that keep only a few models resident evict one to load another; “not loaded” models cost a reload on their next call (see Models & calls → max latency).")),
      ...(l.remote ? [] : [h("div", { class: "panel" }, h("h3", {}, "Model server load state"),
        l.loaded ? table(["model", "state", "type", "context"], l.loaded.map((m) => [m.id, m.state === "loaded" ? badge("loaded", "handled") : m.state, m.type || "—", m.context || "—"])) : empty("The server does not report load state (or the backend is offline)."))]),
      hl.deliveries.waiting || hl.deliveries.failed.length ? h("div", { class: "panel" + (hl.deliveries.failed.length ? " danger-zone" : "") }, h("h3", {}, "Care-team emails that are not delivered"),
        h("p", { class: "muted" }, "An email that cannot be sent is kept, retried with growing delays, and shown here if every attempt fails. Retrying is safe: a message the mail system already accepted is never sent twice."),
        hl.deliveries.failed.length ? table(["letter", "subject", "tries", "last problem"], hl.deliveries.failed.map((x) => [x.document_id + "…", x.subject, x.attempts, x.last_error || "—"])) : empty(hl.deliveries.waiting + " waiting for their next attempt."),
        h("button", { type: "button", class: "btn primary", onclick: async () => {
          try { const r = await postJson("/api/ops/delivery/retry", {}); toast(r.delivered + " delivered, " + (r.waiting + r.failed) + " still not delivered"); } catch (e) { toast("Retry failed: " + e.message); }
          load(true);
        } }, "Send now")) : null,
      (hl.unfinished_cleanups || []).length ? h("div", { class: "panel danger-zone" }, h("h3", {}, "Deletions that are not finished"),
        h("p", { class: "muted" }, "A letter was deleted or marked as a scam, but a store could not confirm the cleanup (calendar or vector store down, for example). The letter is already hidden; nothing is reported deleted until every step is confirmed. They retry on startup, and you can retry now."),
        table(["letter", "what", "still to do", "tries", "last problem"], hl.unfinished_cleanups.map((x) => [x.document_id + "…", x.kind === "delete" ? "delete" : "scam retraction", x.pending.join(", "), x.attempts, x.last_error || "—"])),
        h("button", { type: "button", class: "btn primary", onclick: async () => {
          try { const r = await postJson("/api/ops/lifecycle/retry", {}); toast(r.unfinished ? r.unfinished + " still not finished" : "All cleanups finished"); } catch (e) { toast("Retry failed: " + e.message); }
          load(true);
        } }, "Retry now")) : null,
      h("div", { class: "panel" }, h("h3", {}, "Active check"), h("p", { class: "muted" }, l.remote ? "Sends a tiny request to each model and times it (this uses a little of your provider quota)." : "Sends a tiny request to each model and times it. A slow first result means the server reloaded that model."), pingBtn, pingOut),
      h("div", { class: "grid2" },
        h("div", { class: "panel" }, h("h3", {}, "Database rows"), table(["table", "rows"], Object.entries(hl.db).map(([k, v]) => [k, num(v)]))),
        h("div", { class: "panel" }, h("h3", {}, "Limits"), table(["setting", "value"], [["LLM timeout", hl.limits.llm_timeout_s + " s"], ["max tokens per call", hl.limits.max_tokens], ["graph recursion limit", hl.limits.recursion_limit], ["slow-call threshold", hl.ops.slow_call_s + " s"]]))));
  }

  // ---- config -------------------------------------------------------------------------------------------------------
  function renderConfig() {
    const c = S.data.config;
    if (!c) return view.append(empty("Loading…"));
    view.append(h("h2", {}, "Effective configuration"),
      h("p", { class: "muted" }, "Loaded from " + c.config_dir + " (API keys are hidden). The prompt hashes change whenever a prompt file changes, so you can tell which prompt version produced a run."),
      c.llm_active ? h("div", { class: "panel" }, h("h3", {}, "Active model provider"),
        h("p", { class: "muted" }, "Chosen by llm.provider in settings.yaml (or MAILASSISTANT_LLM_PROVIDER). " + (c.llm_active.remote ? "Letter photos and text are sent to this provider." : "Everything stays on your own machines.")),
        table(["setting", "value"], [["provider", c.llm_active.provider + " — " + (c.llm_active.remote ? "cloud: letters leave this machine" : "on-device: nothing leaves your network")], ["endpoint", c.llm_active.base_url || "—"],
          ["API key", c.llm_active.api_key_set ? "set (hidden)" : (c.llm_active.requires_key ? "NOT SET — required" : "not set (not needed)")],
          ["models (alias → id)", Object.entries(c.llm_active.models || {}).map(([k, v]) => k + " → " + v).join("\n")],
          ["temperature sent", c.llm_active.send_temperature ? "yes" : "no (the provider's default is used)"], ["schema style", c.llm_active.schema || "—"],
          ["timeout / max tokens / retries", c.llm_active.timeout_s + " s / " + c.llm_active.max_tokens + " / " + (c.llm_active.retries || 0)]])) : null,
      h("div", { class: "panel" }, h("h3", {}, "Prompts"), table(["file", "sha", "chars"], Object.entries(c.prompts).map(([k, v]) => [k, h("code", {}, v.sha), num(v.chars)]))),
      h("div", { class: "panel" }, h("h3", {}, "settings.yaml (effective)"), h("pre", { class: "mail-body" }, JSON.stringify(c.settings, null, 2))));
  }

  // ---- data: see what is stored and flush it ---------------------------------------------------------------------------
  const RESET = { sel: null, typed: "", busy: false, focus: false, failed: [] };
  const pretty = (k) => k.replace(/_/g, " ");

  function renderData() {
    const d = S.data.data;
    if (!d) return view.append(empty("Loading…"));
    const names = Object.keys(d.groups);
    if (!RESET.sel) RESET.sel = new Set(names);
    const chosen = () => names.filter((g) => RESET.sel.has(g));
    const itemsSelected = () => chosen().reduce((a, g) => a + d.groups[g].total, 0);
    const word = d.confirm_word || "RESET";
    const busyNow = d.active_runs > 0;
    const why = !d.allow_reset ? "Reset is switched off (ops.allow_reset in settings.yaml, or MAILASSISTANT_ALLOW_RESET)."
      : busyNow ? d.active_runs + " letter(s) or question(s) are being processed right now. Wait for them to finish." : "";

    const boxes = {};
    const summary = h("p", { class: "reset-summary" });
    const input = h("input", { type: "text", class: "reset-input", value: RESET.typed, placeholder: word, autocomplete: "off", spellcheck: "false", "aria-label": "Type " + word + " to confirm" });
    const go = h("button", { type: "button", class: "btn bad" }, "Delete the selected data");
    function refresh() {
      const n = chosen().length;
      summary.textContent = n ? "This will permanently delete " + itemsSelected().toLocaleString() + " item" + (itemsSelected() === 1 ? "" : "s") + " in " + n + " group" + (n === 1 ? "" : "s") + ": " + chosen().map((g) => d.groups[g].label).join(", ") + "."
        : "Select at least one group.";
      go.disabled = RESET.busy || !n || input.value !== word || !!why;
    }
    input.addEventListener("input", () => { RESET.typed = input.value; refresh(); });
    input.addEventListener("focus", () => { RESET.focus = true; });
    input.addEventListener("blur", () => { RESET.focus = false; });
    go.addEventListener("click", async () => {
      if (go.disabled) return;
      RESET.busy = true; go.textContent = "Deleting…"; refresh();
      try {
        const res = await postJson("/api/ops/reset", { confirm: input.value, groups: chosen() });
        const removed = Object.values(res.groups).reduce((a, g) => a + Object.values(g.removed).reduce((x, y) => x + y, 0), 0);
        RESET.failed = Object.entries(res.groups).filter(([, g]) => !g.ok).map(([k, g]) => d.groups[k].label + ": " + g.error);
        toast(res.ok ? "Deleted " + removed.toLocaleString() + " items. The system is empty." : "Deleted " + removed.toLocaleString() + " items; " + RESET.failed.length + " group(s) failed (see below).");
        RESET.typed = ""; S.openRun = null; drawer.classList.add("hidden"); S.stamp = {};
      } catch (e) { toast("Not deleted: " + e.message); }
      RESET.busy = false; load(true);
    });

    const rows = names.map((g) => {
      const info = d.groups[g];
      const cb = h("input", { type: "checkbox", id: "reset-" + g, checked: RESET.sel.has(g) });
      cb.addEventListener("change", () => { cb.checked ? RESET.sel.add(g) : RESET.sel.delete(g); refresh(); });
      boxes[g] = cb;
      return h("tr", {}, h("td", {}, cb),
        h("td", {}, h("label", { for: "reset-" + g }, h("strong", {}, info.label)), h("div", { class: "muted reset-what" }, info.what)),
        h("td", {}, info.error ? badge("could not count", "bad") : Object.entries(info.counts).map(([k, v]) => h("div", {}, h("b", {}, num(v)), " " + pretty(k)))),
        h("td", { class: "reset-total" }, num(info.total)));
    });
    const setAll = (on) => { names.forEach((g) => { on ? RESET.sel.add(g) : RESET.sel.delete(g); boxes[g].checked = on; }); refresh(); };
    const origin = location.origin;
    const curl = (body) => "curl -s -X POST " + origin + "/api/ops/reset -H 'Content-Type: application/json' -H 'X-API-Key: $MAILASSISTANT_API_KEY' -d '" + body + "'";

    view.append(h("h2", {}, "Data and reset"),
      h("p", { class: "muted" }, "Everything the assistant has stored lives in these groups. Resetting deletes it for good and starts again from zero; settings, prompts and code are never touched. The apps keep working afterwards, and the next letter gets the first ids again."),
      h("div", { class: "panel" }, h("h3", {}, "What is stored now"),
        h("table", { class: "table compact ops-table reset-table" }, h("thead", {}, h("tr", {}, ["delete", "group", "contents", "items"].map((t) => h("th", {}, t)))), h("tbody", {}, rows)),
        h("div", { class: "filters" }, h("button", { type: "button", class: "btn", onclick: () => setAll(true) }, "Select everything"), h("button", { type: "button", class: "btn", onclick: () => setAll(false) }, "Select nothing"))),
      h("div", { class: "panel danger-zone" }, h("h3", {}, "Delete"),
        why ? h("p", { class: "note bad-note" }, why) : null,
        summary,
        names.includes("profiles") ? h("p", { class: "muted" }, "“Profiles” also removes the care-team addresses stored in each profile, so escalation emails are only sent again once a caregiver is configured (or CARE_TEAM_EMAILS is set). Untick it to keep them.") : null,
        h("label", { class: "reset-label" }, "Type ", h("code", {}, word), " to confirm ", input), go,
        RESET.failed.length ? h("div", { class: "note bad-note" }, h("strong", {}, "Some groups could not be deleted:"), h("ul", {}, RESET.failed.map((t) => h("li", {}, t)))) : null),
      h("div", { class: "panel" }, h("h3", {}, "Do it from a script"),
        h("p", { class: "muted" }, "The same operation is an HTTP endpoint. It needs the X-API-Key header only when MAILASSISTANT_API_KEY is set. Groups: " + names.join(", ") + ". A dry run changes nothing; a real run needs the confirmation word and is refused (HTTP 409) while a letter or question is being processed, unless \"force\": true, which waits (up to 30 s) for that work to finish first. While a reset runs, new requests get HTTP 503 with Retry-After."),
        h("pre", { class: "mail-body" }, "# what is stored (changes nothing)\ncurl -s " + origin + "/api/ops/data\n\n# preview a reset\n" + curl('{"dry_run": true}') + "\n\n# delete everything\n" + curl('{"confirm": "' + word + '"}') + "\n\n# delete only some groups\n" + curl('{"confirm": "' + word + '", "groups": ["telemetry", "questions"]}') + "\n\n# or: .venv/bin/python scripts/reset_data.py --yes")));
    refresh();
    if (RESET.focus) input.focus();
  }

  // ---- data loading --------------------------------------------------------------------------------------------------
  const FETCH = {
    overview: () => ({ summary: "/api/ops/summary?hours=" + S.hours }),
    agents: () => ({ summary: "/api/ops/summary?hours=" + S.hours, config: "/api/ops/config" }),
    models: () => ({ summary: "/api/ops/summary?hours=" + S.hours }),
    runs: () => ({ runs: "/api/ops/runs?hours=" + S.hours + "&kind=" + S.runFilter.kind + "&outcome=" + S.runFilter.outcome }),
    errors: () => ({ errors: "/api/ops/errors?hours=" + S.hours }),
    health: () => ({ health: "/api/ops/health" }),
    config: () => ({ config: "/api/ops/config" }),
    data: () => ({ data: "/api/ops/data" }),
  };
  const RENDER = { overview: renderOverview, agents: renderAgents, models: renderModels, runs: renderRuns, errors: renderErrors, health: renderHealth, config: renderConfig, data: renderData };

  async function load(force) {
    try {
      const wanted = FETCH[S.tab]();
      const entries = await Promise.all(Object.entries(wanted).map(async ([k, url]) => [k, await json(url)]));
      liveEl.classList.remove("offline"); liveEl.textContent = "● live";
      let changed = force;
      for (const [k, v] of entries) {
        const data = k === "runs" ? v.runs : v;
        const stamp = JSON.stringify(data, (key, val) => (key === "now" || key === "uptime_s" ? undefined : val)); // volatile fields must not trigger re-renders
        if (S.stamp[k] !== stamp) { S.stamp[k] = stamp; S.data[k] = data; changed = true; }
      }
      if (S.tab !== "overview" && !S.data.summary) { S.data.summary = await json("/api/ops/summary?hours=" + S.hours); }
      if (changed) { clear(view); renderTabs(); RENDER[S.tab](); }
    } catch (err) {
      liveEl.classList.add("offline"); liveEl.textContent = "● offline";
    }
  }

  function placeTip(e) {
    const el = e.target.closest && e.target.closest(".tip");
    if (!el) return;
    const r = el.getBoundingClientRect();
    el.classList.toggle("tip-left", r.left + 320 > window.innerWidth);
    el.classList.toggle("tip-up", r.bottom + 120 > window.innerHeight && r.top > 140);
  }
  view.addEventListener("mouseover", placeTip);
  view.addEventListener("focusin", placeTip);
  windowEl.addEventListener("change", () => { S.hours = parseFloat(windowEl.value); S.stamp = {}; load(true); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { drawer.classList.add("hidden"); S.openRun = null; } });
  window.addEventListener("hashchange", () => { const t = location.hash.slice(1); if (RENDER[t]) { S.tab = t; load(true); } });
  renderTabs();
  MA.showProvider(document.getElementById("provider"));
  load(true);
  setInterval(() => load(false), 5000);
})();
