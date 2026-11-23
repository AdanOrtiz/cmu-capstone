"use strict";
(() => {
  const { h, clear, json, postJson, api } = MA;
  const view = document.getElementById("view");
  const tabsEl = document.getElementById("tabs");
  const drawer = document.getElementById("drawer");
  const toasts = document.getElementById("toasts");
  const liveEl = document.getElementById("live");
  const userInput = document.getElementById("user");

  const POLL_MS = 4000;
  const S = {
    user: MA.userId(), tab: /^#(review|calendar|inbox|questions|letters)$/.test(location.hash) ? location.hash.slice(1) : "review",
    docs: [], emails: [], events: [], questions: [], highlightQ: null, stamp: "",
    readEmails: new Set(JSON.parse(localStorage.getItem("ma_read_emails") || "[]")),
    seenEmails: null, selectedEmail: null,
    cal: null, // {year, month}
    open: null, // {type: "doc"|"event", id, stamp}
    loaded: false,
  };

  // ---- small UI helpers -------------------------------------------------------------------------------------
  function badge(status) {
    const text = { needs_review: "Needs review", handled: "Handled", scam: "Marked scam" }[status] || status;
    return h("span", { class: "badge " + status }, text);
  }
  function badges(d) {
    const flagged = d.category === "suspicious" && d.status === "handled";
    return h("span", { class: "badges" }, flagged ? h("span", { class: "badge scam" }, "Scam flagged") : null, badge(d.status));
  }
  function toast(text, onclick) {
    const t = h("button", { type: "button", class: "toast", onclick: () => { t.remove(); if (onclick) onclick(); } }, text);
    toasts.append(t);
    setTimeout(() => t.remove(), 9000);
  }
  function empty(text) { return h("p", { class: "empty" }, text); }
  function unreadCount() { return S.emails.filter((m) => !S.readEmails.has(m.id)).length; }
  function reviewCount() { return S.docs.filter((d) => d.status === "needs_review").length; }
  function markRead(id) { S.readEmails.add(id); localStorage.setItem("ma_read_emails", JSON.stringify([...S.readEmails])); }

  // ---- tabs -------------------------------------------------------------------------------------------------
  const TABS = [
    ["review", "Needs review", () => reviewCount(), "alert"],
    ["calendar", "Calendar", () => S.events.length, ""],
    ["inbox", "Emails", () => unreadCount(), "alert"],
    ["questions", "Questions", () => S.questions.length, ""],
    ["letters", "All letters", () => S.docs.length, ""],
  ];
  function renderTabs() {
    clear(tabsEl);
    for (const [id, label, count, kind] of TABS) {
      const n = count();
      tabsEl.append(h("button", { type: "button", role: "tab", class: "tab" + (S.tab === id ? " active" : ""), "aria-selected": String(S.tab === id),
        onclick: () => { S.tab = id; location.hash = id; render(); } },
        label, n ? h("span", { class: "count " + (n && kind ? kind : "") }, n) : null));
    }
  }

  // ---- needs review -----------------------------------------------------------------------------------------
  function docCard(d) {
    return h("button", { type: "button", class: "card doc-card " + d.status, onclick: () => openDoc(d.document_id) },
      h("div", { class: "card-top" }, h("strong", {}, d.sender || "Unknown sender"), badges(d)),
      h("div", { class: "muted" }, MA.categoryLabel(d.category) + " · " + MA.ago(d.ts) + (d.mode === "tot" ? " · deep review" : "")),
      d.summary ? h("p", {}, d.summary) : null,
      d.status === "needs_review" && d.reason ? h("p", { class: "reason" }, "Why: " + d.reason) : null);
  }
  function renderReview() {
    const list = S.docs.filter((d) => d.status === "needs_review");
    view.append(h("h2", {}, "Needs your attention"),
      h("p", { class: "muted" }, "The assistant was unsure about these letters and did not act on them. Open one to confirm, correct, or flag it."),
      list.length ? h("div", { class: "card-list" }, list.map(docCard)) : empty("Nothing needs review right now. 🎉"));
  }

  // ---- calendar ---------------------------------------------------------------------------------------------
  function initCal() {
    if (S.cal) return;
    const today = new Date();
    const key = MA.dateKey(today);
    const next = S.events.find((e) => e.date >= key) || S.events[S.events.length - 1];
    const d = next ? MA.parseIso(next.date) : today;
    S.cal = { year: d.getFullYear(), month: d.getMonth() };
  }
  function shiftMonth(delta) {
    const d = new Date(S.cal.year, S.cal.month + delta, 1);
    S.cal = { year: d.getFullYear(), month: d.getMonth() };
    render();
  }
  function renderCalendar() {
    initCal();
    const { year, month } = S.cal;
    const todayKey = MA.dateKey(new Date());
    const byDay = {};
    for (const e of S.events) (byDay[e.date] = byDay[e.date] || []).push(e);
    const first = new Date(year, month, 1);
    const cells = [];
    for (let i = 0; i < 42; i++) {
      const d = new Date(year, month, 1 - first.getDay() + i);
      const key = MA.dateKey(d);
      const evs = (byDay[key] || []).slice().sort((a, b) => (a.time || "").localeCompare(b.time || ""));
      cells.push(h("div", { class: "day" + (d.getMonth() !== month ? " other" : "") + (key === todayKey ? " today" : "") },
        h("span", { class: "day-num" }, d.getDate()),
        evs.map((e) => h("button", { type: "button", class: "chip-event" + (e.amount ? " bill" : ""), title: e.title, onclick: () => openEvent(e.id) },
          (e.time ? MA.fmtTime(e.time) + " " : "") + e.title))));
    }
    const monthEvents = S.events.filter((e) => e.date.startsWith(year + "-" + String(month + 1).padStart(2, "0")));
    view.append(
      h("div", { class: "cal-head" },
        h("button", { type: "button", class: "btn", onclick: () => shiftMonth(-1), "aria-label": "Previous month" }, "‹"),
        h("h2", {}, MA.MONTHS_LONG[month] + " " + year),
        h("button", { type: "button", class: "btn", onclick: () => shiftMonth(1), "aria-label": "Next month" }, "›"),
        h("button", { type: "button", class: "btn", onclick: () => { S.cal = null; render(); } }, "Jump to next event"),
        h("span", { class: "legend" }, h("span", { class: "dot appt" }), " Appointment ", h("span", { class: "dot bill" }), " Bill")),
      h("div", { class: "cal-grid" },
        ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"].map((d) => h("div", { class: "dow" }, d)), cells),
      h("h3", {}, "This month"),
      monthEvents.length ? h("ul", { class: "plain-list" }, monthEvents.map((e) => h("li", {},
        h("button", { type: "button", class: "link", onclick: () => openEvent(e.id) },
          MA.fmtDate(e.date) + (e.time ? " " + MA.fmtTime(e.time) : "") + " — " + e.title + (e.amount ? " (" + e.amount + ")" : ""))))) : empty("No events this month."),
      h("p", { class: "muted" }, S.events.length + " event" + (S.events.length === 1 ? "" : "s") + " on the shared family calendar in total."));
  }

  // ---- emails -----------------------------------------------------------------------------------------------
  function renderInbox() {
    if (!S.selectedEmail && S.emails.length) S.selectedEmail = S.emails[0].id;
    const sel = S.emails.find((m) => m.id === S.selectedEmail);
    if (sel && !S.readEmails.has(sel.id)) { markRead(sel.id); renderTabs(); }
    const list = h("ul", { class: "mail-list" }, S.emails.map((m) => h("li", {},
      h("button", { type: "button", class: "mail-row" + (m.id === S.selectedEmail ? " active" : "") + (S.readEmails.has(m.id) ? "" : " unread"),
        onclick: () => { S.selectedEmail = m.id; markRead(m.id); render(); } },
        h("span", { class: "mail-subject" }, (kindOf(m) === "escalation" ? "⚠ " : "") + m.subject),
        h("span", { class: "muted" }, MA.ago(m.ts) + " · to " + (m.to || []).join(", "))))));
    const pane = sel ? h("article", { class: "mail-pane" },
      h("h2", {}, sel.subject),
      h("p", { class: "muted" }, "To: " + (sel.to || []).join(", ") + " · " + MA.fmtStamp(sel.ts)),
      h("pre", { class: "mail-body" }, sel.body || ""),
      docIdOf(sel) ? h("div", { class: "btn-row" },
        h("button", { type: "button", class: "btn primary", onclick: () => openDoc(docIdOf(sel)) }, "Open this letter")) : null)
      : empty("Select an email.");
    view.append(h("h2", {}, "Emails sent by the assistant"),
      h("p", { class: "muted" }, "Everything the assistant emails the care team appears here as it happens."),
      S.emails.length ? h("div", { class: "mail-layout" }, list, pane) : empty("No emails yet."));
  }
  const kindOf = (m) => (m.metadata && m.metadata.kind) || "update";
  const docIdOf = (m) => m.metadata && m.metadata.document_id;

  // ---- questions the elder asked ------------------------------------------------------------------------------
  function showQuestion(id) {
    S.tab = "questions"; S.highlightQ = id; closeDrawer(); location.hash = "questions"; render();
    const el = document.getElementById("qa-" + id);
    if (el) el.scrollIntoView({ block: "center", behavior: "smooth" });
    setTimeout(() => { S.highlightQ = null; const e = document.getElementById("qa-" + id); if (e) e.classList.remove("highlight"); }, 4000);
  }

  const secs = (n) => (typeof n === "number" ? n.toFixed(1) + " s" : "n/a");
  function median(xs) { const a = xs.slice().sort((x, y) => x - y); const m = a.length >> 1; return a.length ? (a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2) : null; }

  function qaStats() {
    const timed = (kind) => S.questions.filter((q) => (q.kind || "question") === kind && typeof q.duration_s === "number").map((q) => q.duration_s);
    const stat = (label, xs) => h("div", {}, h("strong", {}, xs.length ? secs(median(xs)) : "n/a"), h("span", {}, label + (xs.length ? " · slowest " + secs(Math.max(...xs)) + " · " + xs.length + " timed" : "")));
    return h("div", { class: "qa-stats" }, stat("median time to answer a question", timed("question")), stat("median time to read a picture", timed("photo")));
  }

  function renderQuestions() {
    const MODE = { fallback: "answered from stored data (model answer failed checks)", unavailable: "answered from stored data (model unavailable)", empty: "nothing stored yet", react: "quick check", tot: "deep review" };
    const OUTCOME = { escalated: "sent to care team", retake: "asked for a new picture" };
    view.append(h("h2", {}, "Questions and pictures"),
      h("p", { class: "muted" }, "What the elder asked or photographed, what the assistant answered, and how long they waited (⏱ seconds from sending to the answer). Amber means it could not answer."),
      qaStats(),
      S.questions.length ? h("div", { class: "qa-list" }, S.questions.map((q) => {
        const photo = q.kind === "photo";
        const unanswered = photo ? q.outcome && q.outcome !== "verified" : !q.confident;
        return h("article", { id: "qa-" + q.id, class: "qa-card" + (unanswered ? " unanswered" : "") + (S.highlightQ === q.id ? " highlight" : "") },
          h("div", { class: "card-top" },
            h("p", { class: "qa-q" }, (photo ? "📷 " : "❓ ") + "“" + q.question + "”"),
            h("span", { class: "qa-time", title: "time from sending to answer" }, "⏱ " + secs(q.duration_s)),
            h("span", { class: "muted" }, MA.ago(q.ts))),
          h("p", { class: "qa-a" }, q.answer),
          h("div", { class: "qa-sources" },
            !photo && !q.confident ? h("span", { class: "badge warn" }, "Not answered") : null,
            photo && OUTCOME[q.outcome] ? h("span", { class: "badge warn" }, OUTCOME[q.outcome]) : null,
            MODE[q.mode] ? h("span", { class: "badge" }, MODE[q.mode]) : null,
            photo && q.document_id ? h("button", { type: "button", class: "btn", onclick: () => openDoc(q.document_id) }, "Open letter") : null,
            (q.sources || []).map((s) => s.kind === "letter"
              ? h("button", { type: "button", class: "btn", onclick: () => openDoc(s.document_id) }, (s.sender || "letter") + (s.received ? " · " + MA.fmtDate(s.received) : ""))
              : h("span", { class: "badge" }, "calendar: " + s.title))));
      })) : empty("Nothing yet. The elder can send a picture or ask a question from the elder view."));
  }

  // ---- all letters ------------------------------------------------------------------------------------------
  function renderLetters() {
    view.append(h("h2", {}, "All letters"),
      S.docs.length ? h("table", { class: "table" },
        h("thead", {}, h("tr", {}, ["When", "From", "Type", "Result", "Check", "Calendar", "Asked"].map((t) => h("th", {}, t)))),
        h("tbody", {}, S.docs.map((d) => h("tr", { class: "click", tabindex: "0", onclick: () => openDoc(d.document_id),
          onkeydown: (e) => { if (e.key === "Enter") openDoc(d.document_id); } },
          h("td", {}, MA.ago(d.ts)), h("td", {}, d.sender || "—"), h("td", {}, MA.categoryLabel(d.category)),
          h("td", {}, badges(d)), h("td", {}, d.mode === "tot" ? "deep" : "quick"),
          h("td", {}, d.calendar_added ? "✓ added" : "—"),
          h("td", { title: "questions this letter helped answer" }, d.questions_count ? d.questions_count + " ❓" : "—")))))
        : empty("No letters yet. Open the elder view and scan one."));
  }

  // ---- drawer -----------------------------------------------------------------------------------------------
  function closeDrawer() { S.open = null; drawer.classList.add("hidden"); clear(drawer); }
  function drawerShell(title, ...body) {
    clear(drawer);
    drawer.append(h("div", { class: "drawer-head" }, h("h2", {}, title), h("button", { type: "button", class: "btn", onclick: closeDrawer, "aria-label": "Close" }, "✕")), ...body.filter(Boolean));
    drawer.classList.remove("hidden");
    drawer.scrollTop = 0;
  }

  function openEvent(id) {
    const e = S.events.find((x) => x.id === id);
    if (!e) return;
    S.open = { type: "event", id };
    const docId = e.metadata && e.metadata.document_id;
    drawerShell(e.title,
      h("dl", { class: "facts" },
        h("dt", {}, "When"), h("dd", {}, MA.fmtDate(e.date, true) + (e.time ? " at " + MA.fmtTime(e.time) : "")),
        e.amount ? [h("dt", {}, "Amount"), h("dd", {}, e.amount)] : null,
        h("dt", {}, "Details"), h("dd", {}, h("pre", { class: "mail-body" }, e.description || ""))),
      docId ? h("button", { type: "button", class: "btn primary", onclick: () => openDoc(docId) }, "Open the letter this came from") : null);
  }

  const SUB = ["evidence", "document", "safety", "usefulness"];
  function candidatesTable(d) {
    if (!d.candidates.length) return empty("No interpretations were produced.");
    const gen = Math.max(...d.candidates.map((c) => c.generation || 0));
    const rows = d.candidates.filter((c) => (c.generation || 0) === gen);
    return h("table", { class: "table compact" },
      h("thead", {}, h("tr", {}, ["Branch", "Reading", "Score", "Evid.", "Doc.", "Safety", "Useful", "Outcome"].map((t) => h("th", {}, t)))),
      h("tbody", {}, rows.map((c) => {
        const s = c.subscores || {};
        const chosen = d.status !== "needs_review" && c.score !== null && !c.hard_reject && Math.max(...rows.map((r) => r.score || 0)) === c.score;
        return h("tr", { class: c.hard_reject ? "rejected" : "" },
          h("td", {}, c.branch_id), h("td", {}, MA.categoryLabel(c.category)),
          h("td", {}, c.score === null ? "—" : Math.round(c.score)),
          SUB.map((k) => h("td", {}, s[k] === undefined ? "—" : s[k].toFixed(2))),
          h("td", {}, c.hard_reject ? "rejected: " + c.reject_reason : (c.score !== null && c.score < 70 ? "pruned" : chosen ? "best" : "kept")));
      })));
  }

  async function sendFeedback(docId, kind, extra, statusEl) {
    statusEl.textContent = "Working…";
    try {
      const body = Object.assign({ user_id: S.user, document_id: docId, kind }, extra || {});
      const res = await postJson("/feedback", body);
      const incomplete = /incomplete$/.test(res.status);
      statusEl.textContent = incomplete ? (res.message || "Not finished. It will be retried.") : "Done: " + res.status.replace(/_/g, " ") + ".";
      await poll(true);
      if (kind === "delete") {
        closeDrawer();
        toast(incomplete ? "The letter is hidden, but cleanup is not finished: " + res.pending.join(", ") + ". It will be retried." : "Letter deleted.");
      } else if (incomplete) { toast(res.message); await openDoc(docId, statusEl.textContent); }
      else await openDoc(docId, statusEl.textContent);
    } catch (err) {
      statusEl.textContent = "Could not do that: " + err.message;
    }
  }

  function actionsPanel(d) {
    const status = h("p", { class: "action-status", role: "status" });
    const field = h("select", { "aria-label": "Field to correct" }, ["date", "time", "amount", "sender"].map((f) => h("option", { value: f }, f)));
    const value = h("input", { type: "text", maxlength: "80", placeholder: "date 2026-03-24 · time 11:15 · amount $90.00", "aria-label": "Correct value" });
    return h("section", { class: "panel" }, h("h3", {}, "Your decision"),
      h("div", { class: "btn-row wrap" },
        h("button", { type: "button", class: "btn good", onclick: () => sendFeedback(d.document_id, "confirm", null, status) },
          d.status === "needs_review" ? "✔ Confirm it is genuine & proceed" : "✔ Confirm"),
        h("button", { type: "button", class: "btn bad", onclick: () => { if (confirm("Mark this sender as a scam? Any calendar event created from it will be removed.")) sendFeedback(d.document_id, "scam", null, status); } }, "🚫 Mark as scam"),
        h("button", { type: "button", class: "btn", onclick: () => { if (confirm("Delete this letter, its image and its calendar event?")) sendFeedback(d.document_id, "delete", null, status); } }, "🗑 Delete")),
      h("form", { class: "correct-form", onsubmit: (e) => { e.preventDefault(); if (value.value.trim()) sendFeedback(d.document_id, "correct", { field: field.value, value: value.value.trim() }, status); } },
        h("label", {}, "Correct a detail: ", field), value, h("button", { type: "submit", class: "btn" }, "Apply correction")),
      status);
  }

  async function letterView(d) {
    const box = h("div", { class: "letter-box" }, h("p", { class: "muted" }, "Loading letter…"));
    if (d.has_image) {
      api("/api/documents/" + encodeURIComponent(d.document_id) + "/image?user_id=" + encodeURIComponent(S.user)).then(async (res) => {
        clear(box);
        if (d.image_kind === "image") box.append(h("img", { class: "letter-img", alt: "Photo of the letter", src: URL.createObjectURL(await res.blob()) }));
        else box.append(h("pre", { class: "mail-body" }, await res.text()));
      }).catch(() => { clear(box); box.append(h("pre", { class: "mail-body" }, d.extracted_text || "(image unavailable)")); });
    } else { clear(box); box.append(h("pre", { class: "mail-body" }, d.extracted_text || "(no text)")); }
    return box;
  }

  async function openDoc(id, note) {
    S.open = { type: "doc", id, stamp: "" };
    let d;
    try { d = await json("/api/documents/" + encodeURIComponent(id) + "?user_id=" + encodeURIComponent(S.user)); }
    catch (err) { toast("Could not open the letter: " + err.message); return; }
    S.open.stamp = d.ts + d.status;
    const results = d.action_results.filter((r) => r.tool);
    drawerShell((d.sender || "Letter") + " — " + MA.categoryLabel(d.category),
      h("div", { class: "card-top" }, badges(d), h("span", { class: "muted" }, "Processed " + MA.fmtStamp(d.ts) + (d.revisions > 1 ? " · " + d.revisions + " revisions" : ""))),
      note ? h("p", { class: "note" }, note) : null,
      h("section", { class: "panel" }, h("h3", {}, "What the elder was told"), h("blockquote", {}, d.voice_response || "—")),
      h("section", { class: "panel" }, h("h3", {}, "The letter"), await letterView(d)),
      h("section", { class: "panel" }, h("h3", {}, "Why the assistant decided this"),
        h("p", {}, "Verdict: ", h("strong", {}, d.verdict || "—"), " · mode: ", d.mode === "tot" ? "deep review (tree of thought)" : "quick (ReAct)"),
        d.reasons.filter((r) => !/^(R\d+-)?L\d-B\d/.test(r)).length
          ? h("ul", { class: "plain-list" }, d.reasons.filter((r) => !/^(R\d+-)?L\d-B\d/.test(r)).map((r) => h("li", {}, r))) : null,
        candidatesTable(d)),
      h("section", { class: "panel" }, h("h3", {}, "What the assistant did"),
        results.length ? h("ul", { class: "plain-list" }, results.map((r) => h("li", {}, h("code", {}, r.tool), " → ", h("strong", {}, r.status), r.detail ? " (" + r.detail + ")" : "")))
          : empty("Nothing was done automatically.")),
      (d.delivery || []).some((x) => x.state !== "delivered") ? h("section", { class: "panel" }, h("h3", {}, "Care-team email not delivered yet"),
        h("ul", { class: "plain-list" }, d.delivery.filter((x) => x.state !== "delivered").map((x) => h("li", {},
          "“" + x.subject + "” — " + (x.state === "failed" ? "could not be delivered after " + x.attempts + " tries; an engineer has been shown the problem" : "will be retried automatically (try " + x.attempts + ")") + (x.last_error ? " · " + x.last_error : ""))))) : null,
      h("section", { class: "panel" }, h("h3", {}, "Questions this letter helped answer"),
        d.questions.length ? h("ul", { class: "plain-list qa-links" }, d.questions.map((q) => h("li", {},
          h("button", { type: "button", class: "qa-link", onclick: () => showQuestion(q.id) },
            h("span", { class: "qa-link-q" }, (q.kind === "photo" ? "📷 " : "❓ ") + "“" + q.question + "”"),
            h("span", { class: "muted" }, " · " + MA.ago(q.ts) + (typeof q.duration_s === "number" ? " · ⏱ " + q.duration_s.toFixed(1) + " s" : "")),
            h("span", { class: "qa-link-a" }, q.answer.length > 150 ? q.answer.slice(0, 150) + "…" : q.answer),
            h("span", { class: "qa-link-go" }, "View in Questions →")))))
          : h("p", { class: "muted" }, "No question has used this letter yet.")),
      actionsPanel(d),
      d.feedback.length ? h("section", { class: "panel" }, h("h3", {}, "Caregiver history"),
        h("ul", { class: "plain-list" }, d.feedback.map((f) => h("li", {}, MA.fmtStamp(f.ts) + " — " + f.kind + (f.field ? " " + f.field + " = " + f.value : ""))))) : null,
      h("details", { class: "panel" }, h("summary", {}, "Processing trace (" + d.trace.length + " steps)"),
        h("table", { class: "table compact" }, h("thead", {}, h("tr", {}, ["Step", "Tokens", "ms"].map((t) => h("th", {}, t)))),
          h("tbody", {}, d.trace.map((t) => h("tr", {}, h("td", {}, t.node), h("td", {}, t.tokens), h("td", {}, t.latency_ms)))))));
  }

  // ---- main render + polling --------------------------------------------------------------------------------
  function render() {
    clear(view);
    renderTabs();
    if (!S.loaded) { view.append(empty("Loading…")); return; }
    ({ review: renderReview, calendar: renderCalendar, inbox: renderInbox, questions: renderQuestions, letters: renderLetters }[S.tab] || renderReview)();
  }

  async function poll(force) {
    try {
      const [docs, emails, cal, qs] = await Promise.all([
        json("/api/documents?user_id=" + encodeURIComponent(S.user)), json("/api/emails"), json("/api/calendar"),
        json("/api/questions?user_id=" + encodeURIComponent(S.user))]);
      liveEl.classList.remove("offline"); liveEl.textContent = "● live";
      const stamp = JSON.stringify([docs, emails, cal, qs]);
      if (S.seenEmails === null) S.seenEmails = new Set(emails.emails.map((m) => m.id));
      for (const m of emails.emails) {
        if (!S.seenEmails.has(m.id)) {
          S.seenEmails.add(m.id);
          toast((kindOf(m) === "escalation" ? "⚠ " : "✉ ") + m.subject, () => { S.tab = "inbox"; S.selectedEmail = m.id; render(); });
        }
      }
      if (force || stamp !== S.stamp || !S.loaded) {
        S.stamp = stamp; S.docs = docs.documents; S.emails = emails.emails; S.events = cal.events; S.questions = qs.questions; S.loaded = true;
        render();
        if (S.open && S.open.type === "doc") {
          const d = S.docs.find((x) => x.document_id === S.open.id);
          if (d && d.ts + d.status !== S.open.stamp) openDoc(S.open.id);
        }
      }
    } catch (err) {
      liveEl.classList.add("offline"); liveEl.textContent = "● offline";
    }
  }

  userInput.value = S.user;
  userInput.addEventListener("change", () => {
    const v = userInput.value.trim();
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(v)) { userInput.value = S.user; toast("User ids use letters, digits, _ and - only."); return; }
    S.user = v; MA.setUserId(v); S.stamp = ""; S.loaded = false; closeDrawer(); render(); poll(true);
  });
  function applyHash() {
    const t = location.hash.slice(1);
    const letter = /^letter-([0-9a-f-]{36})$/.exec(t);
    if (letter) openDoc(letter[1]);
    else if (TABS.some((x) => x[0] === t)) { S.tab = t; render(); }
  }
  window.addEventListener("hashchange", applyHash);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

  render();
  poll(true).then(() => { if (location.hash.startsWith("#letter-")) applyHash(); });
  setInterval(poll, POLL_MS);
  MA.showProvider(document.getElementById("provider"));
})();
