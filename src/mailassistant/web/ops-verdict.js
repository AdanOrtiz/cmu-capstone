"use strict";
/* "How the verdict was reached": renders the structured explanation from /api/ops/runs/{id} (built by explain.py).
   Text is only ever set through MA.h (text nodes), never parsed as markup. */
const OpsVerdict = (() => {
  const { h } = MA;
  const clamp = (x) => Math.max(0, Math.min(100, x));
  const badge = (text, kind) => h("span", { class: "badge " + (kind || "") }, text);
  const STATUS = { winner: ["chosen", "good"], beam: ["kept for next round", "warn"], kept: ["not chosen", ""], pruned: ["pruned", "bad"], rejected: ["rejected by a code check", "bad"], unjudged: ["not judged: model unavailable", "warn"] };
  const ICON = { pass: ["✓", "passed"], fail: ["✗", "failed"], not_reached: ["–", "not checked"] };
  const BANNER = { verified: "Verified", escalated: "Escalated", retake: "Retake", unavailable: "Model unavailable", unknown: "No verdict" };

  function scoreBar(score, t) {
    const tone = score >= t.select_min ? "good" : score >= t.prune_below ? "warn" : "bad";
    const fill = h("div", { class: "v-fill " + tone });
    fill.style.width = clamp(score) + "%";
    const mark = (at, label) => { const m = h("span", { class: "v-mark", title: label }); m.style.left = clamp(at) + "%"; return m; };
    return h("div", { class: "v-bar", role: "img", "aria-label": "score " + score.toFixed(0) + " out of 100; pruned below " + t.prune_below + ", acted on from " + t.select_min },
      fill, mark(t.prune_below, "pruned below " + t.prune_below), mark(t.select_min, "acted on from " + t.select_min));
  }

  function candidate(c, t, open) {
    const [st, tone] = STATUS[c.status] || [c.status, ""];
    const detail = h("details", { class: "v-cand-detail", open: open },
      h("summary", {}, h("code", { class: "chip" }, c.branch_id), " ", h("strong", {}, c.category_label), c.parent_id ? h("span", { class: "muted" }, "  (refines " + c.parent_id + ")") : null,
        c.status === "unjudged" ? h("span", { class: "v-score" }, h("b", {}, "no score")) : h("span", { class: "v-score" }, scoreBar(c.score || 0, t), h("b", {}, (c.score || 0).toFixed(0))), badge(st, tone)),
      h("p", { class: "v-why" }, c.status_text),
      c.interpretation ? h("p", {}, h("span", { class: "muted" }, "What this reading says: "), c.interpretation) : null,
      c.status === "rejected" || c.status === "unjudged" ? null : h("table", { class: "table compact v-marks" },
        h("thead", {}, h("tr", {}, ["part of the score", "mark (0 to 1)", "worth", "points", "decided by"].map((x) => h("th", {}, x)))),
        h("tbody", {}, c.marks.map((m) => h("tr", {}, h("td", {}, m.label), h("td", {}, m.mark.toFixed(2)), h("td", {}, Math.round(100 * m.weight) + "%"),
          h("td", {}, m.points.toFixed(1) + " / " + m.max.toFixed(0)), h("td", { class: "muted" }, m.source)))),
        h("tfoot", {}, h("tr", {}, h("td", { colspan: 3 }, "total score"), h("td", {}, (c.score || 0).toFixed(1) + " / 100"), h("td", {})))),
      c.judge_text ? h("p", { class: "muted" }, c.judge_text) : null,
      c.evidence.length ? h("div", {}, h("span", { class: "muted" }, "Evidence quoted from the letter: "), h("ul", { class: "v-quotes" }, c.evidence.map((q) => h("li", {}, "“" + q + "”")))) : null,
      c.actions.length ? h("div", {}, h("span", { class: "muted" }, "What this reading proposes to do: "), h("ul", {}, c.actions.map((a) => h("li", {}, a)))) : h("p", { class: "muted" }, "This reading proposes no action."));
    return h("div", { class: "v-cand v-" + c.status }, detail);
  }

  function checklist(rules) {
    return h("ol", { class: "v-rules" }, rules.map((r) => {
      const [sym, word] = ICON[r.result] || ["•", r.result];
      return h("li", { class: "v-rule v-" + r.result },
        h("span", { class: "v-sym", "aria-hidden": "true" }, sym), h("span", { class: "visually-hidden" }, word + ": "),
        h("div", {}, h("strong", {}, r.label), h("div", { class: "v-detail" }, r.detail), r.setting && r.result === "fail" ? h("div", { class: "muted" }, "Controlled by ", h("code", { class: "chip" }, r.setting), " in settings.yaml") : null));
    }));
  }

  function round(r) {
    const t = r.decision.thresholds;
    const tone = { verified: "good", escalate: "warn", revise: "info" }[r.decision.verdict] || "";
    return h("div", { class: "v-round" }, h("h4", {}, r.label),
      r.candidates.length ? r.candidates.map((c, i) => candidate(c, t, i === 0)) : h("p", { class: "muted" }, "No readings were produced in this round."),
      h("p", { class: "muted v-legend" }, "Bar markers: left line = pruned below " + t.prune_below + ", right line = acted on from " + t.select_min + "."),
      h("h5", {}, "The Critic's checks, in the order they are applied"), checklist(r.decision.rules),
      h("div", { class: "v-decision " + tone }, h("strong", {}, "Decision: "), r.decision.text));
  }

  function routing(s) {
    const groups = [["ambiguous", "Is it hard to tell what this letter is?"], ["high_stakes", "Would a wrong answer be costly?"]];
    return h("div", {}, h("p", {}, s.summary),
      s.recorded ? groups.map(([g, title]) => h("div", {}, h("h5", {}, title),
        h("table", { class: "table compact" },
          h("thead", {}, h("tr", {}, ["signal", "what was found", "value", "result"].map((x) => h("th", {}, x)))),
          h("tbody", {}, s.signals.filter((x) => x.group === g).map((x) => h("tr", {},
            h("td", {}, h("strong", {}, x.label)), h("td", {}, x.detail),
            h("td", {}, x.value !== null && x.value !== undefined ? String(x.value) + (x.test ? " (" + x.test + ")" : "") : "—"),
            h("td", {}, x.fired ? badge("fired", "warn") : badge("clear", "good"))))))))
        : null);
  }

  function step(s) {
    let body;
    if (s.id === "intake") body = h("div", {}, h("p", {}, s.summary), s.status === "ok" ? h("dl", { class: "ag-dl" }, s.facts.map((f) => [h("dt", {}, f.label), h("dd", {}, f.value)]).flat()) : null);
    else if (s.id === "routing") body = routing(s);
    else if (s.id === "decision") {
      body = h("div", {}, h("p", {}, s.summary),
        h("p", { class: "muted" }, "Score out of 100 = " + ["evidence", "document", "safety", "usefulness"].map((k) => Math.round(100 * s.weights[k]) + "% " + ({ document: "fits the document" }[k] || k)).join(" + ") + "."),
        s.rounds.map(round));
    } else {
      body = h("div", {}, s.items.length ? h("ul", { class: "v-items" }, s.items.map((i) => h("li", { class: i.ok ? "" : "v-bad" }, i.text))) : h("p", { class: "muted" }, "Nothing was written anywhere."),
        s.spoken ? h("div", {}, h("span", { class: "muted" }, "What the elder heard:"), h("blockquote", {}, s.spoken)) : null);
    }
    return h("section", { class: "v-step" }, h("h3", {}, s.title), body);
  }

  function render(v) {
    if (!v || !v.available) return h("section", { class: "panel" }, h("h3", {}, "How the verdict was reached"), h("p", { class: "muted" }, (v && v.reason) || "Not available for this run."));
    const o = v.outcome;
    return h("section", { class: "panel verdict v-out-" + o.kind },
      h("div", { class: "v-banner" }, h("span", { class: "v-pill" }, BANNER[o.kind] || o.kind), h("div", {}, h("h3", {}, o.headline), h("p", {}, o.because))),
      h("p", { class: "muted" }, "Read top to bottom: what was read, which path was chosen and why, how each reading was scored and which checks it passed or failed, and what happened as a result."),
      v.steps.map(step));
  }
  return { render };
})();
