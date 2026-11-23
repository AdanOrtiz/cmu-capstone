"use strict";
/* Shared helpers. All dynamic text goes through textContent/createTextNode: letter text is untrusted. */
const MA = (() => {
  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "value") el.value = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }

  async function api(path, opts = {}) {
    const headers = Object.assign({}, opts.headers || {});
    const key = sessionStorage.getItem("ma_api_key");
    if (key) headers["X-API-Key"] = key;
    const res = await fetch(path, Object.assign({}, opts, { headers }));
    if (res.status === 401) {
      const entered = window.prompt("This site needs an access key:");
      if (!entered) throw new Error("An access key is required.");
      sessionStorage.setItem("ma_api_key", entered);
      return api(path, opts);
    }
    if (!res.ok) {
      let detail = "";
      try { const body = await res.json(); detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail); } catch (e) { /* not json */ }
      throw new Error(detail || res.statusText || ("Request failed (" + res.status + ")"));
    }
    return res;
  }
  const json = async (path, opts) => (await api(path, opts)).json();
  const postJson = (path, body) => json(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  function userId() {
    const fromUrl = new URLSearchParams(location.search).get("user");
    if (fromUrl) localStorage.setItem("ma_user", fromUrl);
    return localStorage.getItem("ma_user") || "demo-user";
  }
  function setUserId(v) { localStorage.setItem("ma_user", v); }

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  function parseIso(d) { const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(d || ""); return m ? new Date(+m[1], +m[2] - 1, +m[3]) : null; }
  function dateKey(dt) { return dt.getFullYear() + "-" + String(dt.getMonth() + 1).padStart(2, "0") + "-" + String(dt.getDate()).padStart(2, "0"); }
  function fmtDate(d, long) {
    const dt = parseIso(d); if (!dt) return d || "";
    return (long ? MONTHS_LONG : MONTHS)[dt.getMonth()] + " " + dt.getDate() + ", " + dt.getFullYear();
  }
  function fmtTime(t) {
    const m = /^(\d{1,2}):(\d{2})$/.exec(t || ""); if (!m) return t || "";
    const hr = +m[1];
    return ((hr % 12) || 12) + ":" + m[2] + " " + (hr < 12 ? "AM" : "PM");
  }
  function fmtStamp(ts) {
    const dt = new Date(ts); if (isNaN(dt)) return ts || "";
    return MONTHS[dt.getMonth()] + " " + dt.getDate() + ", " + dt.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }
  function ago(ts) {
    const secs = Math.max(0, (Date.now() - new Date(ts).getTime()) / 1000);
    if (secs < 60) return "just now";
    if (secs < 3600) return Math.floor(secs / 60) + " min ago";
    if (secs < 86400) return Math.floor(secs / 3600) + " h ago";
    return Math.floor(secs / 86400) + " d ago";
  }

  const CATEGORY = {
    medical_appointment: "Doctor's appointment", medical_notice: "Medical notice", bill: "Bill",
    bank_statement: "Bank statement", government_notice: "Government notice", advertisement: "Advertisement",
    suspicious: "Suspected scam", other: "Other letter", unknown: "Unclear",
  };
  const categoryLabel = (c) => CATEGORY[c] || c || "Unknown";

  // Shows, in a page header, whether letters are read by an on-device model or sent to a cloud provider.
  async function showProvider(el) {
    if (!el) return;
    try {
      const c = await json("/api/config");
      if (!c.llm_provider || c.llm === "offline") { el.textContent = "Test mode (no AI model)"; el.className = "provider test"; return; }
      let host = "";
      try { host = new URL(c.llm_base_url).hostname; } catch (e) { /* no url */ }
      el.className = "provider " + (c.llm_remote ? "cloud" : "local");
      el.textContent = c.llm_remote ? "☁ Cloud AI · " + host : "⌂ On-device AI";
      el.title = c.llm_remote ? "Letter photos and text are sent to " + (host || "a cloud provider") + " to be read and checked (provider: " + c.llm_provider + ")."
        : "Letters are read and checked by a model running on your own network (provider: " + c.llm_provider + ").";
    } catch (e) { el.textContent = ""; }
  }

  return { h, clear, api, json, postJson, showProvider, userId, setUserId, parseIso, dateKey, fmtDate, fmtTime, fmtStamp, ago, categoryLabel, MONTHS_LONG };
})();
