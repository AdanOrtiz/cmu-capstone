"use strict";
(() => {
  const { h, clear, json, postJson, api } = MA;
  const app = document.getElementById("app");
  const user = MA.userId();

  const S = {
    screen: "ready", // ready | working | result | error
    config: null, samples: [], events: [], recent: [],
    question: "", result: null, error: "", slow: false,
    askText: "", answer: null, workingText: "Reading your letter…", clientSeconds: 0,
  };

  function sessionId() {
    const today = new Date().toDateString();
    let s = JSON.parse(localStorage.getItem("ma_session") || "null");
    if (!s || s.day !== today) {
      s = { day: today, id: (crypto.randomUUID ? crypto.randomUUID() : String(Date.now())).replace(/-/g, "") };
      localStorage.setItem("ma_session", JSON.stringify(s));
    }
    return s.id;
  }

  // ---- timer: counts up while the assistant works, so the elder can see something is happening ----------------------
  let timerHandle = null, timerStart = 0;
  function startTimer() {
    stopTimer();
    timerStart = performance.now();
    timerHandle = setInterval(() => {
      const el = document.getElementById("timer");
      if (el) el.textContent = secondsText((performance.now() - timerStart) / 1000);
    }, 100);
  }
  function stopTimer() {
    if (timerHandle) clearInterval(timerHandle);
    timerHandle = null;
    return timerStart ? (performance.now() - timerStart) / 1000 : 0;
  }
  const secondsText = (n) => n.toFixed(1) + " seconds";
  function tookLine(serverSeconds, clientSeconds) {
    const n = typeof serverSeconds === "number" ? serverSeconds : clientSeconds;
    return h("p", { class: "took" }, "⏱ Answered in " + secondsText(n));
  }

  // ---- speech ---------------------------------------------------------------------------------------------
  function speak(text) {
    if (!("speechSynthesis" in window) || !text) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 0.9;
    window.speechSynthesis.speak(u);
  }
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;

  function listen(input, button, onDone) {
    const rec = new Recognition();
    rec.lang = "en-US";
    rec.onstart = () => { button.textContent = "🎤 Listening…"; button.classList.add("listening"); };
    rec.onend = () => { button.textContent = "🎤 Speak"; button.classList.remove("listening"); };
    rec.onresult = (e) => { input.value = e.results[0][0].transcript; S.question = input.value; if (onDone) onDone(input.value); };
    rec.onerror = () => { button.textContent = "🎤 Speak"; button.classList.remove("listening"); };
    rec.start();
  }

  // ---- actions --------------------------------------------------------------------------------------------
  async function run(promiseFactory, label) {
    S.workingText = label || "Reading your letter…";
    S.screen = "working"; S.slow = false; startTimer(); render();
    const slowTimer = setTimeout(() => { S.slow = true; if (S.screen === "working") render(); }, 8000);
    try {
      S.result = await promiseFactory();
      S.screen = "result";
      S.question = "";
    } catch (err) {
      S.error = err.message || "Something went wrong.";
      S.screen = "error";
    } finally {
      clearTimeout(slowTimer);
      S.clientSeconds = stopTimer();
    }
    render();
    if (S.screen === "result") {
      speak(S.result.voice_response);
      loadSideData();
    }
  }

  function submitPhoto(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append("user_id", user);
    fd.append("session_id", sessionId());
    if (S.question.trim()) fd.append("question", S.question.trim());
    fd.append("image", file);
    run(() => json("/mail", { method: "POST", body: fd }));
  }

  async function askQuestion(text) {
    const q = (text || "").trim();
    if (!q) return;
    S.workingText = "Looking through your mail…"; S.screen = "working"; S.slow = false; startTimer(); render();
    const slowTimer = setTimeout(() => { S.slow = true; if (S.screen === "working") render(); }, 8000);
    try {
      S.answer = await postJson("/ask", { user_id: user, question: q, session_id: sessionId() });
      S.screen = "answer"; S.askText = "";
    } catch (err) {
      S.error = err.message || "Something went wrong."; S.screen = "error";
    } finally { clearTimeout(slowTimer); S.clientSeconds = stopTimer(); }
    render();
    if (S.screen === "answer") speak(S.answer.answer);
  }

  function submitSample(id) {
    run(() => postJson("/api/samples/" + encodeURIComponent(id) + "/process", {
      user_id: user, session_id: sessionId(), question: S.question.trim() || null }));
  }

  async function loadSideData() {
    try {
      const [cal, docs] = await Promise.all([json("/api/calendar"), json("/api/documents?user_id=" + encodeURIComponent(user))]);
      S.events = cal.events; S.recent = docs.documents.slice(0, 5);
    } catch (e) { /* side panels are optional */ }
    if (S.screen === "ready" || S.screen === "result") render();
  }

  // ---- view -----------------------------------------------------------------------------------------------
  function cameraButton(label, primary) {
    const input = h("input", {
      id: "photo", class: "visually-hidden", type: "file", capture: "environment",
      accept: S.config && S.config.demo_mode ? "image/*,.txt,text/plain" : "image/*",
      onchange: (e) => submitPhoto(e.target.files[0]),
    });
    return h("div", {}, input, h("label", { class: "big-btn " + (primary ? "primary" : ""), for: "photo" }, label));
  }

  function questionRow() {
    const input = h("input", { id: "question", type: "text", class: "big-input", maxlength: "300",
      placeholder: "For example: Do I owe anything?", value: S.question, oninput: (e) => { S.question = e.target.value; } });
    const row = h("div", { class: "question-row" }, input);
    if (Recognition) {
      const mic = h("button", { type: "button", class: "mic-btn" }, "🎤 Speak");
      mic.addEventListener("click", () => listen(input, mic));
      row.append(mic);
    }
    return h("div", { class: "block" }, h("label", { class: "field-label", for: "question" }, "Want to ask something about the letter? (optional)"), row);
  }

  const QUICK = [
    ["💵", "What bills are due?"], ["🏦", "What is my account balance?"],
    ["🩺", "What appointments do I have?"], ["🏛", "Did I get anything from Social Security?"],
  ];

  function askBlock() {
    const input = h("input", { id: "ask", type: "text", class: "big-input", maxlength: "300",
      placeholder: "Type your question here", value: S.askText, oninput: (e) => { S.askText = e.target.value; },
      onkeydown: (e) => { if (e.key === "Enter") askQuestion(S.askText); } });
    const row = h("div", { class: "question-row" }, input);
    if (Recognition) {
      const mic = h("button", { type: "button", class: "mic-btn" }, "🎤 Speak");
      mic.addEventListener("click", () => listen(input, mic, (v) => { S.askText = v; askQuestion(v); }));
      row.append(mic);
    }
    return h("section", { class: "block ask-block" },
      h("h2", {}, "Ask about my mail"),
      h("p", { class: "muted-big" }, "I remember the letters you showed me. Tap a question or ask your own."),
      h("div", { class: "quick-grid" }, QUICK.map(([icon, q]) =>
        h("button", { type: "button", class: "quick-btn", onclick: () => askQuestion(q) },
          h("span", { "aria-hidden": "true" }, icon + " "), q))),
      h("label", { class: "field-label", for: "ask" }, "Or ask something else:"),
      row,
      h("button", { type: "button", class: "big-btn", onclick: () => askQuestion(S.askText) }, "Ask"));
  }

  function sourceLine(src) {
    if (src.kind === "calendar") return "On your calendar: " + src.title + (src.date ? " (" + MA.fmtDate(src.date, true) + ")" : "");
    return "From " + (src.sender || MA.categoryLabel(src.category)) + (src.received ? ", " + MA.fmtDate(src.received, true) : "");
  }

  function answerScreen() {
    const a = S.answer;
    const tone = a.confident ? "ok" : "unsure";
    return h("div", {},
      h("section", { class: "result " + tone },
        h("h2", {}, a.confident ? "Here is what I found" : "I am not sure about that"),
        h("p", { class: "answer" }, a.answer),
        a.sources.length ? h("div", { class: "chips" }, a.sources.slice(0, 5).map((s) => h("span", { class: "chip" }, sourceLine(s)))) : null,
        tookLine(a.duration_s, S.clientSeconds)),
      h("div", { class: "btn-row" },
        h("button", { type: "button", class: "big-btn", onclick: () => speak(a.answer) }, "🔊 Read it to me"),
        h("button", { type: "button", class: "big-btn primary", onclick: () => { S.screen = "ready"; S.answer = null; render(); } }, "✔ Ask something else")));
  }

  function friendlyWhen(ev) {
    return MA.fmtDate(ev.date, true) + (ev.time ? " at " + MA.fmtTime(ev.time) : "");
  }

  function comingUp() {
    const today = S.config ? S.config.today : MA.dateKey(new Date());
    const upcoming = S.events.filter((e) => e.date >= today);
    const earlier = S.events.filter((e) => e.date < today).slice(-3).reverse();
    const item = (ev, past) => h("li", { class: "event-item" + (past ? " past" : "") },
      h("span", { class: "event-icon", "aria-hidden": "true" }, ev.amount ? "💵" : "🩺"),
      h("span", {}, h("strong", {}, ev.title), h("br"), friendlyWhen(ev), ev.amount ? " · " + ev.amount : ""));
    return h("section", { class: "block" },
      h("h2", {}, "Coming up"),
      upcoming.length ? h("ul", { class: "event-list" }, upcoming.slice(0, 5).map((e) => item(e, false)))
        : h("p", { class: "muted-big" }, "Nothing coming up right now."),
      earlier.length ? [h("h3", {}, "Earlier"), h("ul", { class: "event-list" }, earlier.map((e) => item(e, true)))] : null);
  }

  const STATUS_WORDS = {
    handled: "All taken care of", needs_review: "Your care team is looking at it", scam: "Marked as a scam",
  };
  function recentList() {
    if (!S.recent.length) return null;
    return h("section", { class: "block" }, h("h2", {}, "Letters I looked at"),
      h("ul", { class: "recent-list" }, S.recent.map((d) => h("li", {},
        h("strong", {}, d.sender || MA.categoryLabel(d.category)), h("br"),
        h("span", { class: "status-word " + d.status }, STATUS_WORDS[d.status] || "")))));
  }

  function samplesBox() {
    if (!S.config || !S.config.demo_mode || !S.samples.length) return null;
    return h("details", { class: "block demo" },
      h("summary", {}, "Demo: use a sample letter instead of a photo"),
      h("div", { class: "demo-grid" }, S.samples.map((s) =>
        h("button", { type: "button", class: "demo-btn", onclick: () => submitSample(s.id) }, s.title))));
  }

  function chips(result) {
    const out = [];
    const r = result.action_results || [];
    if (r.some((a) => a.tool === "calendar.create_event" && ["done", "updated"].includes(a.status))) out.push(["📅", "Added to the calendar"]);
    if (result.saved_for_care_team) out.push(["💾", "Saved for your care team"]);
    else if (result.escalation_sent || r.some((a) => a.tool === "email.send" && a.status === "done")) out.push(["👪", "Your care team was told"]);
    return out;
  }

  function resultScreen() {
    const r = S.result;
    let title = "Here is what I found";
    let tone = "ok";
    if (r.needs_user_clarification) { title = "Let's try that again"; tone = "retry"; }
    else if (r.verdict !== "verified" || r.saved_for_care_team) { title = "I'm not sure about this one"; tone = "unsure"; }
    return h("div", {},
      h("section", { class: "result " + tone },
        h("h2", {}, title),
        h("p", { class: "answer" }, r.voice_response || ""),
        h("div", { class: "chips" }, chips(r).map(([icon, text]) => h("span", { class: "chip" }, h("span", { "aria-hidden": "true" }, icon + " "), text))),
        tookLine(r.duration_s, S.clientSeconds)),
      h("div", { class: "btn-row" },
        h("button", { type: "button", class: "big-btn", onclick: () => speak(r.voice_response) }, "🔊 Read it to me"),
        r.needs_user_clarification ? cameraButton("📷 Take another picture", true)
          : h("button", { type: "button", class: "big-btn primary", onclick: () => { S.screen = "ready"; S.result = null; render(); } }, "✔ Next letter")));
  }

  function render() {
    clear(app);
    if (S.screen === "working") {
      app.append(h("section", { class: "working" },
        h("div", { class: "spinner", role: "status", "aria-label": "Working" }),
        h("p", { class: "answer" }, S.workingText),
        h("p", { class: "timer", id: "timer", "aria-live": "off" }, secondsText((performance.now() - timerStart) / 1000)),
        h("p", { class: "muted-big" }, S.slow ? "Still working. Thank you for waiting." : "One moment please.")));
      return;
    }
    if (S.screen === "error") {
      app.append(h("section", { class: "result unsure" }, h("h2", {}, "Something went wrong"),
        h("p", { class: "answer" }, "Please try again. If it keeps happening, call your care team."),
        h("p", { class: "muted-big" }, S.error)),
        h("div", { class: "btn-row" }, h("button", { type: "button", class: "big-btn primary", onclick: () => { S.screen = "ready"; render(); } }, "Try again")));
      return;
    }
    if (S.screen === "answer") {
      app.append(answerScreen());
      return;
    }
    if (S.screen === "result") {
      app.append(resultScreen(), comingUp());
      return;
    }
    app.append(...[
      h("section", { class: "block hero" }, h("p", { class: "lead" }, "Hold a letter flat in good light, then take a picture."), cameraButton("📷 Take a picture of my mail", true)),
      questionRow(), askBlock(), comingUp(), recentList(), samplesBox()].filter(Boolean));
  }

  async function init() {
    render();
    try { S.config = await json("/api/config"); } catch (e) { S.config = { demo_mode: false, today: MA.dateKey(new Date()) }; }
    if (S.config.demo_mode) {
      try { S.samples = (await json("/api/samples")).samples; } catch (e) { /* optional */ }
    }
    await loadSideData();
    render();
  }
  init();
})();
