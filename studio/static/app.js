"use strict";
/* G1 Dance Studio front end (no external libraries). Talks to studio/server.py; every request carries the session
   token from the page. One step is shown at a time; the address (#p=<project>&s=<step>) follows it, so Back and
   Forward work. Each project's page is built once and then updated in place from the server's view every few
   seconds, so polling never interrupts a playing video or a field being edited. Settings are saved as drafts as
   they are typed; a step's result keeps the settings it was made with, and fields that differ are highlighted. */

const TOKEN = document.querySelector('meta[name="studio-token"]').content;
const STAGES = ["source", "capture", "retarget", "train", "export"];
const TITLES = {source: "Video", capture: "Body capture", retarget: "Robot motion", train: "Training",
  export: "Results & export"};
const SHORT = {source: "Cut the dance out of the video", capture: "Recover the dancer's 3D body motion",
  retarget: "Map the motion onto the Unitree G1", train: "Teach the robot to dance it in simulation",
  export: "Policy, motion, videos and a README"};
const STEP_ICON = {source: "film", capture: "body", retarget: "robot", train: "chart", export: "box"};
const FPS = 30;
const COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"];  // Okabe-Ito
const PARAM_LABEL = {start: "Start", end: "End", f_mm: "Focal length", smooth: "Smoothing", foot_lock: "Foot lock",
  level_feet: "Level toes", ground: "Feet on the floor", scale: "Scaling", arms: "Arms", flip: "Turned around"};
const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];

let current = null;      // open project
let view = null;         // last project view from the server
let activeStage = null;  // step shown
let sig = {};            // render signatures (rebuild a part only when its content changes)
let dirty = {};          // stage drafts edited and not yet saved
const saveTimers = {};
let selRun = null;       // run shown in the training step
let cmpRuns = new Set(); // runs drawn together in the training charts
let compareOn = {};      // stage -> compare with the previous version
let projects = [];
let importable = [];
let lastVideo = null;    // the video that keyboard frame steps act on
let notifyOn = localStorage.getItem("studio-notify") === "1";
const lastFocus = {};

// ------------------------------------------------------------------------------------------------ icons
const ICONS = {
  film: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4"/>',
  body: '<circle cx="12" cy="4.6" r="2.1"/><path d="M12 7.2v6.3M12 13.5l-3.2 7M12 13.5l3.2 7M5.5 9.6l6.5-1.4 6.5 1.4"/>',
  robot: '<rect x="5.5" y="7" width="13" height="9" rx="2.5"/><path d="M12 3.5V7M9.5 11.2h.01M14.5 11.2h.01M9 16v4.5M15 16v4.5M3 10.5v3M21 10.5v3"/>',
  chart: '<path d="M3.5 3.5v17h17"/><path d="M7.5 15l3.8-4.6 3 2.8 5-6.7"/>',
  box: '<path d="M20.5 7.6 12 3 3.5 7.6 12 12.2l8.5-4.6z"/><path d="M3.5 7.6v8.8L12 21l8.5-4.6V7.6M12 12.2V21"/>',
  check: '<path d="M5 12.6l4.4 4.4L19 7.4"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  alert: '<path d="M12 3.2 21.5 20H2.5L12 3.2z"/><path d="M12 10v4.6M12 17.4h.01"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.6h.01"/>',
  lock: '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
  play: '<path d="M7.5 4.8v14.4L19 12z"/>',
  back: '<path d="M15 18l-6-6 6-6"/>',
  fwd: '<path d="M9 6l6 6-6 6"/>',
  loop: '<path d="M17 2.5l3 3-3 3"/><path d="M4 11.5V9.5a4 4 0 0 1 4-4h12M7 21.5l-3-3 3-3"/><path d="M20 12.5v2a4 4 0 0 1-4 4H4"/>',
  upload: '<path d="M12 15.5V4M7.2 8.8 12 4l4.8 4.8"/><path d="M4 15.5v3a2.5 2.5 0 0 0 2.5 2.5h11a2.5 2.5 0 0 0 2.5-2.5v-3"/>',
  download: '<path d="M12 4v11.5M7.2 10.7 12 15.5l4.8-4.8"/><path d="M4 15.5v3a2.5 2.5 0 0 0 2.5 2.5h11a2.5 2.5 0 0 0 2.5-2.5v-3"/>',
  bell: '<path d="M6 8.5a6 6 0 0 1 12 0c0 6.5 3 8.5 3 8.5H3s3-2 3-8.5"/><path d="M10.2 20.5a2 2 0 0 0 3.6 0"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.2 9.2a2.9 2.9 0 0 1 5.6 1c0 2-2.8 2.7-2.8 2.7M12 16.8h.01"/>',
  trash: '<path d="M3.5 6.5h17M8.5 6.5V4h7v2.5M6 6.5l1 14h10l1-14"/>',
  edit: '<path d="M4 20h4.2L19.5 8.7l-4.2-4.2L4 15.8V20z"/>',
  compare: '<rect x="3" y="4.5" width="7.5" height="15" rx="1.5"/><rect x="13.5" y="4.5" width="7.5" height="15" rx="1.5"/>',
  swap: '<path d="M7 7.5h13l-4-4M17 16.5H4l4 4"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.2 2"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  import: '<path d="M12 3.5v11.5M7.2 10.2 12 15l4.8-4.8M5 20.5h14"/>',
  dots: '<circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="19" cy="12" r="1.6"/>',
  external: '<path d="M14 4h6v6M20 4l-9 9"/><path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
  log: '<path d="M5 6.5h14M5 12h14M5 17.5h9"/>',
  copy: '<rect x="8.5" y="8.5" width="11.5" height="11.5" rx="2"/><path d="M15.5 8.5V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v7.5a2 2 0 0 0 2 2h2.5"/>',
  eye: '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="2.8"/>',
  star: '<path d="M12 3.5l2.6 5.4 5.9.8-4.3 4.1 1 5.8L12 16.9l-5.2 2.7 1-5.8-4.3-4.1 5.9-.8z"/>',
};

function icon(name, cls = "") {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "0 0 24 24");
  s.setAttribute("class", `icon ${cls}`.trim());
  s.setAttribute("aria-hidden", "true");
  s.innerHTML = ICONS[name] || "";  // constant markup from ICONS only
  return s;
}

// ------------------------------------------------------------------------------------------------ helpers
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, "");
    else e.setAttribute(k, v);
  }
  for (const kid of kids.flat(3)) if (kid !== null && kid !== undefined && kid !== false) e.append(kid);
  return e;
}

/* replaceChildren that skips null/false children (replaceChildren would insert the text "null") */
function setKids(node, ...kids) {
  node.replaceChildren(...kids.flat(3).filter((k) => k !== null && k !== undefined && k !== false));
}

async function api(method, path, body) {
  const opt = {method, headers: {"X-Studio-Token": TOKEN}};
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  const r = await fetch(path, opt);
  let j = {};
  try { j = await r.json(); } catch (_) { /* not JSON */ }
  if (!r.ok) throw new Error(j.error || `${r.status} ${r.statusText}`);
  return j;
}

const P = (name) => `/api/projects/${encodeURIComponent(name)}`;

function fileUrl(key, v, extra = {}, name = current) {
  const q = new URLSearchParams({t: TOKEN, v: String(v), ...extra});
  return `/files/${encodeURIComponent(name)}/${encodeURIComponent(key)}?${q}`;
}

function toast(msg, kind = "") {
  const t = el("div", {class: `toast ${kind}`}, icon(kind === "error" ? "alert" : kind === "ok" ? "check" : "info"),
    el("span", {text: msg}));
  $("#toasts").append(t);
  setTimeout(() => t.remove(), kind === "error" ? 10000 : 5000);
}

async function act(fn, okMsg) {
  let ok = true;
  try {
    await fn();
    if (okMsg) toast(okMsg, "ok");
  } catch (e) {
    ok = false;
    toast(e.message, "error");
  }
  await refresh();
  refreshSide();
  return ok;
}

function fmtDur(s) {
  if (s === null || s === undefined || isNaN(s)) return "–";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (h) return `${h} h ${String(m).padStart(2, "0")} min`;
  return m ? `${m} min${m < 10 && sec ? ` ${String(sec).padStart(2, "0")} s` : ""}` : `${sec} s`;
}

const fmtClock = (d) => d.toLocaleTimeString(undefined, {hour: "2-digit", minute: "2-digit"});

function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  const today = new Date().toDateString() === d.toDateString();
  return (today ? "" : d.toLocaleDateString(undefined, {month: "short", day: "numeric"}) + " ") + fmtClock(d);
}

function ago(iso) {
  const s = since(iso);
  if (s === null) return "";
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return fmtTime(iso);
}

const since = (iso) => (iso ? (Date.now() - new Date(iso).getTime()) / 1000 : null);
const finishAt = (secs) => fmtClock(new Date(Date.now() + secs * 1000));
const num = (x, d = 1) => (x === null || x === undefined || isNaN(x) ? "–" : Number(x).toFixed(d));
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const prettyJoint = (j) => j.replace(/_joint$/, "").replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}

function inline(s) {
  return esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

/* Small markdown renderer for the pipeline reports: headings, tables, lists, paragraphs. Text is escaped first. */
function md(text) {
  const lines = String(text || "").split("\n");
  let html = "", i = 0;
  const cells = (r) => r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  while (i < lines.length) {
    const l = lines[i];
    if (/^\s*\|/.test(l)) {
      const rows = [];
      while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(lines[i++]);
      const body = rows.slice(1).filter((r) => !/^\s*\|\s*:?-{3}/.test(r));
      html += `<div class="table-wrap"><table><thead><tr>${cells(rows[0]).map((c) => `<th>${inline(c)}</th>`).join("")}` +
        `</tr></thead><tbody>${body.map((r) => `<tr>${cells(r).map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}` +
        "</tbody></table></div>";
      continue;
    }
    const h = l.match(/^(#{1,4})\s+(.*)$/);
    if (h) {
      html += `<h${Math.min(6, h[1].length + 2)}>${inline(h[2])}</h${Math.min(6, h[1].length + 2)}>`;
      i++;
      continue;
    }
    if (/^\s*[-*]\s+/.test(l)) {
      html += "<ul>";
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) html += `<li>${inline(lines[i++].replace(/^\s*[-*]\s+/, ""))}</li>`;
      html += "</ul>";
      continue;
    }
    if (!l.trim()) { i++; continue; }
    const para = [lines[i++]];
    while (i < lines.length && lines[i].trim() && !/^\s*(\||#|[-*]\s)/.test(lines[i])) para.push(lines[i++]);
    html += `<p>${inline(para.join(" "))}</p>`;
  }
  return html;
}

function htmlBlock(cls, html) {
  const d = el("div", {class: cls});
  d.innerHTML = html;  // only from md() or chart(), which escape all text
  return d;
}

const placeholder = (text, ic = "eye") => el("div", {class: "placeholder"}, icon(ic), el("span", {text}));

function field(label, input, hint, key) {
  return el("label", {class: "field", "data-key": key || input.name || null}, label, input,
    hint ? el("span", {class: "hint", text: hint}) : null, el("span", {class: "was"}));
}

function checkField(name, label, hint) {
  return el("label", {class: "check", "data-key": name}, el("input", {type: "checkbox", name}),
    el("span", {}, el("span", {text: label}), hint ? el("small", {class: "hint", text: hint}) : null, el("small", {class: "was"})));
}

function select(name, options, attrs = {}) {
  return el("select", {name, ...attrs}, options.map(([v, t]) => el("option", {value: String(v), text: t})));
}

function kv(obj) {
  return el("dl", {class: "kv"}, Object.entries(obj).filter(([, v]) => v !== null && v !== undefined)
    .map(([k, v]) => [el("dt", {text: k}), el("dd", {}, v instanceof Node ? v : String(v))]));
}

function bar(pct, cls = "") {
  const inner = el("span");
  inner.style.width = `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`;
  return el("div", {class: `bar ${cls}`, role: "progressbar", "aria-valuenow": Math.round(pct), "aria-valuemin": 0,
    "aria-valuemax": 100}, inner);
}

function etaSeconds(s) {
  const m = String(s || "").match(/(\d+):(\d{2}):(\d{2})/);
  return m ? Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]) : null;
}

function trainEstimate(iters, envs, steps = 24) {
  const spi = view ? view.stages.train.sec_per_iter_12288 : 4.4;
  return iters * spi * Math.max(envs, 2048) / 12288 * (Number(steps) || 24) / 24 + 15 * 60;
}

/* In-app confirmation; resolves true or false. */
function ask({title, body, ok = "OK", danger = false, cancel = "Cancel"}) {
  return new Promise((resolve) => {
    const d = $("#dlg-ask");
    $("#ask-title").textContent = title;
    const parts = (Array.isArray(body) ? body : [body]).map((b) => (typeof b === "string" ? el("p", {text: b}) : b));
    setKids($("#ask-body"), parts);
    const okBtn = $("#ask-ok");
    okBtn.textContent = ok;
    okBtn.className = `btn ${danger ? "danger-solid" : "primary"}`;
    $("#ask-cancel").textContent = cancel;
    let settled = false;
    const done = (v) => { if (!settled) { settled = true; resolve(v); } if (d.open) d.close(); };
    okBtn.onclick = () => done(true);
    $("#ask-cancel").onclick = () => done(false);
    d.onclose = () => done(false);
    d.showModal();
    okBtn.focus();
  });
}

// ------------------------------------------------------------------------------------------------ video
function track(video) {
  const mark = () => (lastVideo = video);
  video.addEventListener("play", mark);
  video.addEventListener("pointerenter", mark);
  video.addEventListener("focus", mark);
  return video;
}

function makeVideo(url, attrs = {}) {
  const v = el("video", {class: "player", controls: true, preload: "metadata", playsinline: true, ...attrs});
  if (url) v.src = url;
  return track(v);
}

function stepFrame(video, dir) {
  if (!video) return;
  video.pause();
  video.currentTime = Math.max(0, Math.min(video.duration || 1e9, video.currentTime + dir / FPS));
}

/* Speed, one-frame steps and loop for a video (and a follower kept in sync with it). */
function vtools(video, follower) {
  const speeds = el("div", {class: "seg", role: "group", "aria-label": "Speed"}, [0.25, 0.5, 1].map((r) =>
    el("button", {type: "button", "aria-pressed": r === 1 ? "true" : "false", text: `${r}×`, title: `Play at ${r}× speed`,
      onclick: (ev) => {
        video.playbackRate = r;
        if (follower) follower.playbackRate = r;
        $$("button", speeds).forEach((b) => b.setAttribute("aria-pressed", b === ev.currentTarget ? "true" : "false"));
      }})));
  const frames = el("div", {class: "seg", role: "group", "aria-label": "Frame step"},
    el("button", {type: "button", title: "One frame back (,)", onclick: () => stepFrame(video, -1)}, icon("back")),
    el("button", {type: "button", title: "One frame forward (.)", onclick: () => stepFrame(video, 1)}, icon("fwd")));
  const loop = el("div", {class: "seg"}, el("button", {type: "button", "aria-pressed": "false", title: "Loop",
    onclick: (ev) => {
      video.loop = !video.loop;
      ev.currentTarget.setAttribute("aria-pressed", String(video.loop));
    }}, icon("loop"), "Loop"));
  return el("div", {class: "vtools"}, el("span", {class: "label", text: "Speed"}), speeds, frames, loop);
}

/* One player with tabs for several videos; switching keeps the playback position and speed. */
function vplayer(items) {
  const video = makeVideo(items[0].url);
  const tabs = items.length > 1 ? el("div", {class: "seg", role: "tablist"}, items.map((m, i) => el("button", {
    type: "button", role: "tab", "aria-selected": i === 0 ? "true" : "false", text: m.label,
    onclick: (ev) => {
      $$("button", tabs).forEach((b) => b.setAttribute("aria-selected", b === ev.currentTarget ? "true" : "false"));
      const t = video.currentTime, playing = !video.paused, rate = video.playbackRate;
      video.src = m.url;
      video.addEventListener("loadedmetadata", () => {
        video.currentTime = Math.min(t, video.duration || t);
        video.playbackRate = rate;
        if (playing) video.play().catch(() => {});
      }, {once: true});
    },
  }))) : null;
  return el("div", {class: "vbox"}, tabs, el("div", {class: "vframe"}, video), vtools(video));
}

/* Keep b on a's time, speed and play state (b has no controls of its own). */
function syncVideos(a, b) {
  const align = (tol) => { if (Math.abs(b.currentTime - a.currentTime) > tol) b.currentTime = a.currentTime; };
  a.addEventListener("play", () => { align(0.05); b.play().catch(() => {}); });
  a.addEventListener("pause", () => { b.pause(); align(0.02); });
  a.addEventListener("seeked", () => align(0.02));
  a.addEventListener("ratechange", () => (b.playbackRate = a.playbackRate));
  a.addEventListener("timeupdate", () => align(0.25));
}

/* Current and previous version side by side, playing together. */
function compareView(cur, prev, curLabel, prevLabel) {
  const labels = cur.map((m) => m.label).filter((l) => prev.some((p) => p.label === l));
  const pick = (list, l) => list.find((m) => m.label === l);
  const a = makeVideo(pick(cur, labels[0]).url, {muted: true});
  const b = makeVideo(pick(prev, labels[0]).url, {muted: true, controls: false});
  syncVideos(a, b);
  const tabs = labels.length > 1 ? el("div", {class: "seg", role: "tablist"}, labels.map((l, i) => el("button", {
    type: "button", role: "tab", "aria-selected": i === 0 ? "true" : "false", text: l,
    onclick: (ev) => {
      $$("button", tabs).forEach((x) => x.setAttribute("aria-selected", x === ev.currentTarget ? "true" : "false"));
      const t = a.currentTime;
      a.src = pick(cur, l).url;
      b.src = pick(prev, l).url;
      a.addEventListener("loadedmetadata", () => { a.currentTime = t; b.currentTime = t; }, {once: true});
    },
  }))) : null;
  return el("div", {class: "vbox"}, tabs,
    el("div", {class: "compare-grid"},
      el("figure", {}, el("figcaption", {}, "Current", el("small", {text: curLabel})), el("div", {class: "vframe"}, a)),
      el("figure", {}, el("figcaption", {}, "Previous version", el("small", {text: prevLabel})), el("div", {class: "vframe"}, b))),
    vtools(a, b));
}

function paramText(k, v) {
  if (v === true) return "on";
  if (v === false) return "off";
  if (k === "f_mm") return `${num(v, 0)} mm`;
  if (k === "smooth") return Number(v) === 1 ? "off" : `${v} frames`;
  return String(v);
}

function paramDiff(a, b) {
  return Object.keys(PARAM_LABEL).filter((k) => a && b && k in a && k in b && String(a[k]) !== String(b[k]))
    .map((k) => ({k, label: PARAM_LABEL[k], from: paramText(k, b[k]), to: paramText(k, a[k])}));
}

/* Only the settings that differ between two versions, e.g. "smoothing 15 frames" (side "to" = a, "from" = b). */
function diffText(a, b, side) {
  return paramDiff(a, b).map((d) => `${d.label.toLowerCase()} ${d[side]}`).join(", ") || "same settings";
}

function paramSummary(p) {
  if (!p) return "";
  return Object.keys(PARAM_LABEL).filter((k) => k in p && !["start", "end"].includes(k))
    .map((k) => `${PARAM_LABEL[k].toLowerCase()} ${paramText(k, p[k])}`).join(", ");
}

// ------------------------------------------------------------------------------------------------ charts
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

/* Line chart of one metric for several runs, as an SVG string built from numbers only. */
function chart(series, key, title, yMax, fmt, scale = 1) {
  const lines = series.map((s) => ({...s, pts: (s.points || []).filter((p) => p[key] !== null && p[key] !== undefined)
    .map((p) => [p.it, p[key] * scale])})).filter((s) => s.pts.length >= 2);
  if (!lines.length) return el("div", {class: "chart-empty", text: `${title}: waiting for data`});
  const W = 460, H = 180, L = 44, R = 14, T = 30, B = 24;
  const xMax = Math.max(1, ...lines.map((s) => s.pts[s.pts.length - 1][0]));
  const top = yMax || niceMax(Math.max(...lines.flatMap((s) => s.pts.map((p) => p[1]))));
  const X = (x) => (L + (W - L - R) * x / xMax).toFixed(1);
  const Y = (y) => (H - B - (H - T - B) * Math.max(0, Math.min(y, top)) / top).toFixed(1);
  const grid = [0, 0.5, 1].map((f) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(top * f)}" y2="${Y(top * f)}"/>` +
    `<text class="lbl" x="${L - 6}" y="${Number(Y(top * f)) + 4}" text-anchor="end">${esc(fmt(top * f))}</text>`).join("");
  const paths = lines.map((s) => {
    const d = s.pts.map((p, i) => `${i ? "L" : "M"}${X(p[0])} ${Y(p[1])}`).join(" ");
    const last = s.pts[s.pts.length - 1];
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>` +
      `<circle cx="${X(last[0])}" cy="${Y(last[1])}" r="3.2" fill="${s.color}"/>`;
  }).join("");
  const main = lines[0], lastV = main.pts[main.pts.length - 1][1];
  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}">${grid}${paths}` +
    `<text class="ttl" x="${L}" y="18">${esc(title)}${lines.length === 1 ? `: ${esc(fmt(lastV))}` : ""}</text>` +
    `<text class="lbl" x="${L}" y="${H - 6}">0</text>` +
    `<text class="lbl" x="${W - R}" y="${H - 6}" text-anchor="end">iteration ${xMax}</text></svg>`;
  const box = htmlBlock("chart", svg);
  if (lines.length > 1) box.append(el("div", {class: "legend"}, lines.map((s) =>
    el("span", {}, (() => { const i = el("i"); i.style.background = s.color; return i; })(), `${s.label}: ${fmt(s.pts[s.pts.length - 1][1])}`))));
  return box;
}

// ------------------------------------------------------------------------------------------------ routing
function parseHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  return {p: q.get("p"), s: STAGES.includes(q.get("s")) ? q.get("s") : null};
}

function hashFor(name, stage) {
  return name ? `#p=${encodeURIComponent(name)}${stage ? `&s=${stage}` : ""}` : "#";
}

function go(name, stage, push = true) {
  const h = hashFor(name, stage);
  if (location.hash !== h) {
    if (push) history.pushState(null, "", h);
    else history.replaceState(null, "", h);
  }
  applyRoute();
}

function applyRoute() {
  const {p, s} = parseHash();
  if (!p) {
    closeProject();
    return;
  }
  if (p !== current) openProject(p, s);
  else if (s) showStage(s);
  else if (view) showStage(view.focus.stage, false);
}

function closeProject() {
  current = null;
  view = null;
  $("#project").hidden = true;
  setKids($("#project"));
  $("#home").hidden = false;
  renderHome();
  renderSidebar();
  updateTitle();
}

function openProject(name, stage) {
  current = name;
  view = null;
  sig = {};
  dirty = {};
  selRun = null;
  cmpRuns = new Set();
  compareOn = {};
  activeStage = stage || null;
  $("#home").hidden = true;
  const root = $("#project");
  root.hidden = false;
  setKids(root, buildProject());
  renderSidebar();
  refresh();
}

function showStage(s, push = false) {
  if (!STAGES.includes(s)) return;
  activeStage = s;
  STAGES.forEach((x) => ($(`#stage-${x}`).hidden = x !== s));
  if (view) renderStepper(view);
  const h = hashFor(current, s);
  if (location.hash !== h) (push ? history.pushState : history.replaceState).call(history, null, "", h);
}

window.addEventListener("popstate", applyRoute);

// ------------------------------------------------------------------------------------------------ project page
function buildProject() {
  const frag = document.createDocumentFragment();
  frag.append(
    el("header", {class: "phead"},
      el("div", {class: "thumb", id: "p-thumb"}, icon("film")),
      el("div", {class: "phead-main"},
        el("div", {class: "phead-title"}, el("h2", {id: "p-name"}), el("span", {class: "badge", id: "p-kind"})),
        el("p", {class: "muted small", id: "p-meta"}),
        el("div", {class: "notes", id: "p-notes"})),
      el("div", {class: "phead-side"},
        el("label", {class: "switch", title: "Approve each step as soon as it succeeds and continue to the export"},
          el("input", {type: "checkbox", id: "auto-toggle", onchange: onAuto}), el("span", {class: "track"}),
          el("span", {class: "switch-text"}, el("b", {text: "Auto-run"}), el("small", {id: "auto-sub", text: "off"}))),
        el("details", {class: "menu", id: "p-menu"},
          el("summary", {class: "btn ghost icon-only", "aria-label": "Project menu", title: "More"}, icon("dots")),
          el("div", {class: "menu-list"},
            el("button", {class: "btn small", type: "button", onclick: () => { closeMenu(); editNotes(); }}, icon("edit"), "Edit notes"),
            el("button", {class: "btn small", type: "button", onclick: () => { closeMenu(); copyText(view && view.dir, "Folder path copied"); }},
              icon("copy"), "Copy the folder path"),
            el("button", {class: "btn small danger", type: "button", onclick: () => { closeMenu(); openDelete(); }}, icon("trash"), "Delete project…"))))),
    el("div", {class: "banner", id: "p-banner", hidden: true}),
    el("nav", {class: "stepper", "aria-label": "Steps"}, el("ol", {}, STAGES.map((s, i) => el("li", {"data-step": s},
      el("button", {type: "button", class: "step", onclick: () => go(current, s)},
        el("span", {class: "step-icon"}, String(i + 1)),
        el("span", {class: "step-text"}, el("span", {class: "step-title", text: TITLES[s]}), el("span", {class: "step-sub"}))))))),
    ...STAGES.map(buildPanel));
  return frag;
}

function closeMenu() { const m = $("#p-menu"); if (m) m.open = false; }

document.addEventListener("click", (ev) => {
  const m = $("#p-menu");
  if (m && m.open && !m.contains(ev.target)) m.open = false;
});

function buildPanel(s) {
  const settings = el("div", {class: "settings"});
  const review = el("div", {class: "result-area"});
  const panel = el("section", {class: "panel", id: `stage-${s}`, hidden: true, "aria-labelledby": `h-${s}`},
    el("header", {class: "panel-head"},
      el("span", {class: "panel-icon"}, icon(STEP_ICON[s])),
      el("div", {}, el("h3", {id: `h-${s}`, text: TITLES[s]}), el("p", {class: "muted small", text: SHORT[s]})),
      el("span", {class: "badge", "data-badge": ""}),
      el("span", {class: "panel-meta muted small"})),
    el("div", {class: "error-box", hidden: true}),
    el("div", {class: "panel-body"},
      el("div", {class: "settings-card"},
        el("h4", {class: "card-title"}, "Settings",
          el("button", {class: "link reset-used", type: "button", hidden: true, text: "Back to the settings of the current result",
            onclick: () => resetToUsed(s)})),
        settings),
      review),
    el("div", {class: "decision", hidden: true}),
    logDetails(s, s === "train" ? "Job log (training script)" : "Log"));
  FORMS[s](settings, s, review);
  settings.addEventListener("input", (ev) => onEdit(s, ev));
  settings.addEventListener("change", (ev) => onEdit(s, ev));
  return panel;
}

function logDetails(slot, label) {
  const d = el("details", {class: "log", "data-slot": slot}, el("summary", {}, icon("log"), label), el("pre", {class: "log-text"}));
  d.addEventListener("toggle", () => d.open && loadLog(slot, d));
  return d;
}

async function loadLog(slot, details) {
  const pre = $("pre", details);
  try {
    const j = await api("GET", `${P(current)}/log/${encodeURIComponent(slot)}?lines=200`);
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
    pre.textContent = j.text || "(empty)";
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  } catch (e) {
    pre.textContent = e.message;
  }
}

function openLog(s) {
  const d = $(`#stage-${s} details.log`);
  if (!d) return;
  d.open = true;
  d.scrollIntoView({behavior: "smooth", block: "nearest"});
}

function actionsBar(s) {
  return el("div", {class: "actions", "data-actions": s},
    el("button", {class: "btn primary", type: "button", "data-act": "run", onclick: () => onRun(s, "fresh")}, icon("play"),
      el("span", {class: "run-label"})),
    el("button", {class: "btn", type: "button", "data-act": "resume", text: "Resume", hidden: true, onclick: () => onRun(s, "resume")}),
    el("button", {class: "btn danger", type: "button", "data-act": "stop", text: "Stop", hidden: true, onclick: () => onStop(s)}),
    el("p", {class: "hint run-note"}));
}

const RUN_LABEL = {source: "Cut the clip", capture: "Run body capture", retarget: "Make the robot motion",
  train: "Start training", export: "Build the bundle"};

const FORMS = {
  source(box, s, review) {
    box.append(
      el("p", {class: "desc", text: "Play the upload and set where the dance starts and ends (at most 150 s). The clip is converted to 30 fps; the music is kept apart for the final video."}),
      el("div", {class: "row"},
        field("Start (s)", el("input", {type: "number", name: "start", step: "0.1", min: "0"}), null, "start"),
        field("End (s)", el("input", {type: "number", name: "end", step: "0.1", min: "0"}), null, "end")),
      el("p", {class: "hint"}, "Drag the handles under the player, or press ", el("kbd", {text: "I"}), " and ",
        el("kbd", {text: "O"}), " to set the start and end at the player's time."),
      actionsBar(s));
    const player = makeVideo(null, {id: "upload-player"});
    review.append(
      el("div", {class: "vbox"},
        el("div", {class: "vhead"}, el("span", {class: "subhead", text: "Upload"}), el("span", {class: "hint", id: "preview-note"})),
        el("div", {class: "vframe"}, player),
        buildTrim(player),
        vtools(player)),
      el("div", {class: "clip-area"}));
  },
  capture(box, s) {
    box.append(
      el("p", {class: "desc", text: "GVHMR finds the camera, gravity and foot contacts; SAM 3D Body the pose; then they are merged and cleaned. Uses the GPU."}),
      field("Camera focal length (mm, 35 mm equivalent)", el("input", {type: "number", name: "f_mm", step: "1", min: "10", max: "200"}),
        "29 suits most phones filming without zoom; raise it for a zoomed-in camera.", "f_mm"),
      el("div", {class: "chips"}, [[24, "wide"], [29, "phone"], [35, ""], [50, "zoomed"]].map(([v, t]) =>
        el("button", {class: "btn small", type: "button", onclick: () => setField(s, "f_mm", v)}, `${v} mm`, t ? el("small", {text: ` ${t}`}) : null))),
      el("details", {class: "more"}, el("summary", {text: "More settings"}),
        field("Smoothing", select("smooth", [[1, "Off"], [7, "Light (7 frames)"], [9, "Standard (9 frames)"],
          [15, "Strong (15 frames)"], [25, "Very strong (25 frames)"]]),
        "Filters jitter out of the pose. More smoothing also softens sharp accents such as stamps and head moves.", "smooth"),
        checkField("foot_lock", "Lock the feet while they touch the floor", "Stops planted feet from sliding."),
        checkField("level_feet", "Level the toes during contact", "Flat feet on the floor; turn it off for dancing on the toes or heels."),
        checkField("ground", "Put planted feet on the floor", "Moves the body so that planted feet touch the ground."),
        el("label", {class: "check"}, el("input", {type: "checkbox", id: "redo-all", "data-local": "1"}),
          el("span", {}, el("span", {text: "Redo every part"}), el("small", {class: "hint", text: "Also redo the person tracking and SAM 3D Body (slow). Needed only if the wrong person was tracked."})))),
      el("div", {class: "plan", id: "capture-plan"}),
      actionsBar(s));
  },
  retarget(box, s) {
    box.append(
      el("p", {class: "desc", text: "GMR maps the body motion onto the Unitree G1; then joint limits, stance and foot contact are checked and the motion is converted for Isaac Lab."}),
      field("Scaling", select("scale", [["leg", "By leg length (keeps deep knee bends)"], ["height", "By body height (GMR default)"]]), null, "scale"),
      field("Arms", select("arms", [["limbdir", "Keep the dancer's arm lines and hand orientation"], ["gmr", "GMR's own arm targets (older motions)"]]), null, "arms"),
      el("details", {class: "more"}, el("summary", {text: "More settings"}),
        checkField("flip", "Turn the dancer around", "Use it when the robot faces away from where the dancer faces.")),
      el("p", {class: "hint", id: "retarget-est"}),
      actionsBar(s));
  },
  train(box, s) {
    const iters = el("input", {type: "number", name: "iterations", min: "10", max: "100000", step: "500"});
    box.append(
      el("p", {class: "desc", text: "BeyondMimic trains a tracking policy for the robot motion in Isaac Lab, then evaluates it (64 simulated runs of the whole clip) and records videos. Every start makes a new run; older runs are kept."}),
      field("Iterations", iters, null, "iterations"),
      el("div", {class: "chips", id: "iter-chips"}, [[2500, "first usable"], [5000, ""], [10000, "full quality"]].map(([n, t]) =>
        el("button", {class: "btn small", type: "button", "data-n": String(n), onclick: () => setField(s, "iterations", n)},
          String(n), el("small", {text: t ? ` ${t}` : ""})))),
      field("Parallel simulations", select("envs", [[12288, "12288 (fastest; 11 GB of GPU memory)"], [8192, "8192"], [4096, "4096"],
        [1024, "1024 (quick test only)"]]), null, "envs"),
      field("Start from", el("select", {name: "init", "data-dynamic": "1"}),
        "From scratch is the safe default; the Thattadavu1 policy only helps on Tatta-like adavus.", "init"),
      el("div", {class: "opt-stop", id: "train-stop"}),
      el("details", {class: "more", id: "train-more"},
        el("summary", {}, "More settings", el("span", {class: "pill best", id: "train-more-count", hidden: true})),
        el("div", {class: "more-head"},
          el("span", {class: "hint", text: "Defaults are BeyondMimic's. Changed values are highlighted, with the default under them."}),
          el("button", {class: "link", type: "button", id: "train-reset-all", hidden: true, text: "All back to defaults",
            onclick: () => resetTrainOpts(null)})),
        el("div", {class: "opt-groups", id: "train-opts"})),
      el("p", {class: "form-error", id: "train-error", hidden: true}),
      el("p", {class: "hint", id: "train-est"}),
      actionsBar(s));
  },
  export(box, s) {
    box.append(
      el("p", {class: "desc", text: "Bundles a policy with its motion, videos and reports into a zip you can play in Isaac Sim. A checkpoint that has not been evaluated yet is evaluated first (about 10 min)."}),
      field("Run", el("select", {name: "run", "data-dynamic": "1"}), null, "run"),
      field("Checkpoint", el("select", {name: "checkpoint", "data-dynamic": "1"}), null, "checkpoint"),
      el("label", {class: "check", id: "audio-wrap"}, el("input", {type: "checkbox", name: "audio"}),
        el("span", {}, el("span", {text: "Add a copy of the robot video with the music"}),
          el("small", {class: "hint", text: "For private use only: the music is copyrighted."}))),
      actionsBar(s),
      el("div", {class: "actions"},
        el("button", {class: "btn", type: "button", id: "btn-play", onclick: onPlay}, icon("external"), "Open in Isaac Sim"),
        el("button", {class: "btn danger", type: "button", id: "btn-play-stop", text: "Close Isaac Sim", hidden: true, onclick: () => onStop("play")}),
        el("p", {class: "hint run-note", id: "play-state"})));
    $('[name="run"]', box).addEventListener("change", () => fillCheckpoints(true));
  },
};

// ------------------------------------------------------------------------------------------------ trim bar (step 1)
function buildTrim(player) {
  const sel = el("div", {class: "trim-sel"});
  const head = el("div", {class: "trim-head"});
  const hA = el("div", {class: "trim-handle", tabindex: "0", role: "slider", "aria-label": "Start of the clip", "data-h": "start"});
  const hB = el("div", {class: "trim-handle", tabindex: "0", role: "slider", "aria-label": "End of the clip", "data-h": "end"});
  const trackEl = el("div", {class: "trim-track"}, el("div", {class: "trim-rail"}), sel, hA, hB, head);
  const info = el("div", {class: "trim-info"},
    el("span", {id: "trim-range"}),
    el("span", {},
      el("button", {class: "btn small", type: "button", id: "play-sel", onclick: playSelection}, icon("play"), "Play the selection")));
  const box = el("div", {class: "trim", id: "trim"}, trackEl, info);
  let stopAt = null;

  const dur = () => player.duration || (view && view.stages.source.upload_info && view.stages.source.upload_info.duration) || 0;
  const input = (k) => $(`#stage-source [name="${k}"]`);
  const get = (k) => Number(input(k).value) || 0;
  const tAt = (x) => {
    const r = trackEl.getBoundingClientRect();
    return Math.max(0, Math.min(1, (x - r.left) / r.width)) * dur();
  };
  const set = (k, t) => {
    const i = input(k);
    if (i.disabled) return;
    i.value = t.toFixed(1);
    i.dispatchEvent(new Event("input", {bubbles: true}));
  };

  function draw() {
    const d = dur();
    if (!d) return;
    const a = Math.max(0, Math.min(d, get("start"))), b = Math.max(a, Math.min(d, get("end") || d));
    sel.style.left = `${100 * a / d}%`;
    sel.style.width = `${100 * (b - a) / d}%`;
    hA.style.left = `${100 * a / d}%`;
    hB.style.left = `${100 * b / d}%`;
    head.style.left = `${100 * player.currentTime / d}%`;
    const max = view ? view.stages.source.max_s : 150, len = b - a, over = len > max;
    sel.classList.toggle("over", over);
    hA.setAttribute("aria-valuenow", a.toFixed(1));
    hB.setAttribute("aria-valuenow", b.toFixed(1));
    setKids($("#trim-range"), "Clip ", el("b", {text: `${a.toFixed(1)} s`}), " to ", el("b", {text: `${b.toFixed(1)} s`}), " · ",
      el("span", {class: over ? "over" : ""}, `${len.toFixed(1)} s of at most ${max} s`), ` · video ${d.toFixed(1)} s`);
  }

  for (const h of [hA, hB]) {
    h.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      h.setPointerCapture(ev.pointerId);
      const move = (e) => {
        let t = tAt(e.clientX);
        if (h.dataset.h === "start") t = Math.min(t, get("end") - 1);
        else t = Math.max(t, get("start") + 1);
        set(h.dataset.h, t);
        player.currentTime = t;
      };
      const up = () => { h.removeEventListener("pointermove", move); h.removeEventListener("pointerup", up); };
      h.addEventListener("pointermove", move);
      h.addEventListener("pointerup", up);
    });
    h.addEventListener("keydown", (ev) => {
      const step = ev.shiftKey ? 1 : 0.1;
      if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
        ev.preventDefault();
        set(h.dataset.h, Math.max(0, Math.min(dur(), get(h.dataset.h) + (ev.key === "ArrowLeft" ? -step : step))));
      }
    });
  }
  trackEl.addEventListener("pointerdown", (ev) => { if (!ev.target.classList.contains("trim-handle")) player.currentTime = tAt(ev.clientX); });
  player.addEventListener("timeupdate", () => {
    draw();
    if (stopAt !== null && player.currentTime >= stopAt) { player.pause(); stopAt = null; }
  });
  player.addEventListener("loadedmetadata", draw);
  player.addEventListener("seeking", () => { if (stopAt !== null && (player.currentTime < get("start") - 0.2 || player.currentTime > stopAt)) stopAt = null; });
  function playSelection() {
    player.currentTime = get("start");
    stopAt = get("end") || dur();
    player.play().catch(() => {});
  }
  box.draw = draw;
  box.setAt = (k) => set(k, player.currentTime);
  return box;
}

// ------------------------------------------------------------------------------------------------ settings drafts
function params(s) {
  const p = {};
  $$("input[name], select[name]", $(`#stage-${s} .settings`)).forEach((i) => {
    if (i.dataset.local) return;
    if (i.type === "checkbox") p[i.name] = i.checked;
    else if (i.type === "number") p[i.name] = i.value === "" ? null : Number(i.value);
    else p[i.name] = i.value;
  });
  for (const k of ["envs", "smooth"]) if (k in p) p[k] = Number(p[k]);
  return p;
}

function fill(s, prm, force = false) {
  const box = $(`#stage-${s} .settings`);
  if (!force && box.contains(document.activeElement)) return false;
  for (const [k, v] of Object.entries(prm || {})) {
    const i = $(`[name="${k}"]`, box);
    if (!i || i.dataset.dynamic) continue;
    if (i.type === "checkbox") i.checked = !!v;
    else if (v !== null && v !== undefined) {
      // a saved value the list does not offer (set through the API, or an older option) is kept, not blanked
      if (i.tagName === "SELECT" && ![...i.options].some((o) => o.value === String(v))) i.append(el("option", {value: String(v), text: String(v)}));
      i.value = String(v);
    } else if (i.dataset.nullable) i.value = "";
  }
  return true;
}

function setField(s, k, v) {
  const i = $(`#stage-${s} [name="${k}"]`);
  if (!i || i.disabled) return;
  i.value = String(v);
  i.dispatchEvent(new Event("input", {bubbles: true}));
}

function onEdit(s, ev) {
  if (ev.target.dataset && ev.target.dataset.local) {
    if (view) renderStage(s, view.stages[s], view);
    return;
  }
  if (!ev.target.name) return;
  dirty[s] = true;
  afterEdit(s);
  clearTimeout(saveTimers[s]);
  saveTimers[s] = setTimeout(() => saveDraft(s), 600);
}

function afterEdit(s) {
  if (!view) return;
  if (s === "source") { const t = $("#trim"); if (t) t.draw(); }
  if (s === "train") { updateTrainEst(); updateTrainForm(); }
  markChanged(s);
}

async function saveDraft(s) {
  if (!current || !view || view.stages[s].readonly) return;
  const name = current;
  try {
    await api("POST", `${P(name)}/stages/${s}/params`, {params: params(s)});
    if (name !== current) return;
    dirty[s] = false;
    await refresh();
  } catch (e) {
    toast(e.message, "error");
  }
}

const norm = (v) => (v === null || v === undefined ? "" : typeof v === "boolean" ? String(v)
  : (String(v).trim() !== "" && isFinite(Number(v)) ? String(Number(v)) : String(v)));

function valueOf(i) {
  return i.type === "checkbox" ? i.checked : i.value;
}

function shown(i, v) {
  if (i.type === "checkbox") return v ? "on" : "off";
  if (i.tagName === "SELECT") {
    const o = [...i.options].find((x) => norm(x.value) === norm(v));
    return o ? o.textContent : String(v);
  }
  return String(v);
}

/* Highlight settings that differ from the ones the current result was made with. */
function markChanged(s) {
  if (!view || !["source", "capture", "retarget"].includes(s)) return false;
  const st = view.stages[s];
  const used = st.state === "done" ? st.used : null;
  const box = $(`#stage-${s} .settings`);
  let any = false;
  $$("[data-key]", box).forEach((w) => {
    const k = w.dataset.key, i = $(`[name="${k}"]`, w);
    const was = $(".was", w);
    if (!used || !i || !(k in used)) {
      w.classList.remove("changed");
      if (was) was.textContent = "";
      return;
    }
    const same = norm(valueOf(i)) === norm(used[k]);
    w.classList.toggle("changed", !same);
    if (was) was.textContent = same ? "" : `Changed: the current result used ${shown(i, used[k])}`;
    if (!same) any = true;
  });
  const reset = $(`#stage-${s} .reset-used`);
  if (reset) reset.hidden = !any;
  return any;
}

async function resetToUsed(s) {
  const used = view && view.stages[s].used;
  if (!used) return;
  fill(s, used, true);
  dirty[s] = true;
  afterEdit(s);
  await saveDraft(s);
}

// ------------------------------------------------------------------------------------------------ training settings
/* The training form's extra settings come from the server (pipeline.TRAIN_OPTS), so their defaults, limits and
   meaning are defined in one place. They are drawn once, on the first view of a project. */
function optInput(o, label) {
  if (o.kind === "choice") return select(o.key, o.choices, label ? {"aria-label": label} : {});
  const a = {name: o.key, autocomplete: "off"};
  if (label) a["aria-label"] = label;
  if (o.kind === "dims") return el("input", {...a, type: "text", spellcheck: "false", placeholder: o.default});
  Object.assign(a, {type: "number", min: String(o.min), max: String(o.max), step: String(o.step || "any")});
  if (o.kind === "opt_float") Object.assign(a, {placeholder: o.placeholder || "", "data-nullable": "1"});
  return el("input", a);
}

function optField(o) {
  if (o.kind === "bool") return checkField(o.key, o.label, o.hint);
  return field(o.label + (o.unit ? ` (${o.unit})` : ""), optInput(o), o.hint, o.key);
}

function rewardTable(opts) {
  const rows = [...new Set(opts.map((o) => o.row))];
  return el("table", {class: "opt-table"},
    el("thead", {}, el("tr", {}, ["", "Weight", "Tolerance"].map((h) => el("th", {text: h})))),
    el("tbody", {}, rows.map((r) => el("tr", {}, el("th", {scope: "row", text: r}), ["Weight", "Tolerance"].map((c) => {
      const o = opts.find((x) => x.row === r && x.col === c);
      return el("td", {"data-key": o.key}, el("span", {class: "cell"}, optInput(o, `${r} ${c.toLowerCase()}`),
        o.unit ? el("small", {class: "unit", text: o.unit}) : null));
    })))));
}

function buildTrainOptions(st) {
  const box = $("#stage-train .settings");
  if (!st.options || box.dataset.opts) return false;
  box.dataset.opts = "1";
  const by = (g) => st.options.filter((o) => o.group === g);
  const [toggle, ...rest] = by("stop");
  const stopGroup = st.groups.find((g) => g.id === "stop");
  setKids($("#train-stop"), optField(toggle),
    el("div", {class: "stop-fields", id: "stop-fields"},
      el("p", {class: "hint", text: stopGroup.desc}),
      el("div", {class: "opt-grid"}, rest.map(optField)),
      el("p", {class: "whatif", id: "stop-whatif"})));
  setKids($("#train-opts"), st.groups.filter((g) => g.id !== "stop").map((g) => el("details", {class: "opt-group", "data-group": g.id},
    el("summary", {}, el("span", {class: "grp-title", text: g.title}), el("span", {class: "pill best grp-count", hidden: true}),
      el("button", {class: "link grp-reset", type: "button", hidden: true, text: "Back to defaults",
        onclick: (ev) => { ev.preventDefault(); ev.stopPropagation(); resetTrainOpts(g.id); }})),
    el("div", {class: "grp-body"},
      g.desc ? el("p", {class: "hint", text: g.desc}) : null,
      g.id === "network" ? el("p", {class: "note", id: "net-note", hidden: true}) : null,
      g.id === "rewards" ? rewardTable(by(g.id)) : el("div", {class: "opt-grid"}, by(g.id).map(optField))))));
  return true;
}

const normDims = (v) => String(v || "").split(/[\s,x×-]+/).filter(Boolean).map(Number).join(",");
function isDefault(o, v) {
  if (o.kind === "dims") return normDims(v) === normDims(o.default);
  if (o.kind === "bool") return !!v === !!o.default;
  if (o.kind === "opt_float") return (v === "" || v === null || v === undefined) && o.default === null;
  if (o.kind === "choice") return String(v) === String(o.default);
  return v !== "" && v !== null && Math.abs(Number(v) - Number(o.default)) <= 1e-12 * Math.max(1, Math.abs(o.default));
}
const optText = (o, v) => (o.kind === "bool" ? (v ? "on" : "off") : o.kind === "choice"
  ? ((o.choices.find((c) => c[0] === v) || [v, v])[1]) : v === null || v === "" ? (o.placeholder || "none") : String(v));

/* Changed-from-default settings of the training form, as [option, value] pairs. */
function trainChanges() {
  const box = $("#stage-train .settings");
  if (!view || !view.stages.train.options) return [];
  return view.stages.train.options.map((o) => {
    const i = $(`[name="${o.key}"]`, box);
    return i ? [o, valueOf(i)] : null;
  }).filter((x) => x && !isDefault(x[0], x[1]) && (x[0].group !== "stop" || x[0].key === "stop_early"));
}

function initNetwork(init) {
  if (!init || init === "scratch") return null;
  if (init === "thattadavu1") return {from: "the Thattadavu1 policy", net: null};
  const run = view.runs.find((r) => `continue:${r.run}` === init);
  return {from: run ? run.run : init.slice(9), net: run && run.network};
}

/* Show and enable what applies, mark settings that differ from the defaults, and show the stop-early check. */
function updateTrainForm() {
  if (!view) return;
  const st = view.stages.train, box = $("#stage-train .settings");
  if (!box.dataset.opts) return;
  const stopOn = $('[name="stop_early"]', box).checked;
  $("#stop-fields").hidden = !stopOn;
  const init = $('[name="init"]', box).value;
  const warm = initNetwork(init);
  const netKeys = ["actor_dims", "critic_dims", "activation", "init_std"];
  netKeys.forEach((k) => { const i = $(`[name="${k}"]`, box); if (i) i.disabled = !!warm; });
  const rs = $('[name="reset_std"]', box);
  if (rs) rs.disabled = !warm;
  const note = $("#net-note");
  if (warm) {
    const n = warm.net || {actor_dims: "512, 256, 128", critic_dims: "512, 256, 128", activation: "elu"};
    note.textContent = `Starting from ${warm.from} keeps its networks (policy ${n.actor_dims}, value ${n.critic_dims}, ${n.activation}) and its exploration noise, unless you reset the noise below.`;
  }
  note.hidden = !warm;
  let total = 0;
  const groups = {};
  st.options.forEach((o) => {
    const w = $(`[data-key="${o.key}"]`, box), i = $(`[name="${o.key}"]`, box);
    if (!w || !i) return;
    // fields that do not apply (the network when continuing a policy, the noise reset from scratch) count as unchanged
    const inactive = warm ? netKeys.includes(o.key) : o.key === "reset_std";
    const v = valueOf(i), def = inactive || isDefault(o, v);
    w.classList.toggle("nondefault", !def);
    const was = $(".was", w);
    if (was) was.textContent = def ? "" : `Default: ${optText(o, o.default)}`;
    if (w.tagName === "TD") w.title = def ? "" : `Default: ${optText(o, o.default)}`;
    if (!def && o.group !== "stop") { total += 1; groups[o.group] = (groups[o.group] || 0) + 1; }
  });
  $$(".opt-group", box).forEach((g) => {
    const n = groups[g.dataset.group] || 0;
    const c = $(".grp-count", g);
    c.hidden = !n;
    c.textContent = `${n} changed`;
    $(".grp-reset", g).hidden = !n;
  });
  if (!box.dataset.opened) {  // first view: open the groups that hold changes
    box.dataset.opened = "1";
    $$(".opt-group", box).forEach((g) => (g.open = !!groups[g.dataset.group]));
  }
  const cnt = $("#train-more-count");
  cnt.hidden = !total;
  cnt.textContent = `${total} changed`;
  $("#train-reset-all").hidden = !total;
  const err = $("#train-error");
  err.textContent = st.draft_error || "";
  err.hidden = !st.draft_error || dirty.train;
  const wi = $("#stop-whatif");
  if (wi) {
    const done = view.runs.filter((r) => r.would_stop);
    setKids(wi, done.length ? [el("b", {text: "On earlier runs of this clip: "}), done.map((r, k) => el("span", {},
      k ? "; " : "", `${r.run} `, r.would_stop.it !== null
        ? el("span", {title: r.would_stop.reason, text: `would have stopped at iteration ${r.would_stop.it} of ${r.would_stop.of}`})
        : `would have run all ${r.would_stop.of} iterations`))]
      : "No finished run of this clip to check these settings against yet.");
  }
}

async function resetTrainOpts(group) {
  const box = $("#stage-train .settings");
  view.stages.train.options.filter((o) => (group ? o.group === group : o.group !== "stop")).forEach((o) => {
    const i = $(`[name="${o.key}"]`, box);
    if (!i || i.disabled) return;
    if (i.type === "checkbox") i.checked = !!o.default;
    else i.value = o.default === null ? "" : String(o.default);
  });
  dirty.train = true;
  afterEdit("train");
  await saveDraft("train");
}

function updateTrainEst() {
  if (!view) return;
  const box = $("#stage-train .settings");
  const it = Number($('[name="iterations"]', box).value) || 0, envs = Number($('[name="envs"]', box).value) || 12288;
  const stepsIn = $('[name="steps"]', box);
  const sec = trainEstimate(it, envs, stepsIn ? stepsIn.value : 24);
  const stopIn = $('[name="stop_early"]', box), early = stopIn && stopIn.checked;
  $("#train-est").textContent = it ? `${early ? "At most about" : "About"} ${fmtDur(sec)} including the evaluation, done around ${finishAt(sec)} if started now${early ? " (earlier if it stops early)" : ""}. The GPU is busy the whole time.` : "";
  $$("#iter-chips button").forEach((b) => {
    const n = Number(b.dataset.n);
    b.title = `About ${fmtDur(trainEstimate(n, envs, stepsIn ? stepsIn.value : 24))}`;
    b.classList.toggle("primary", n === it);
  });
}

function fillCheckpoints(force = false) {
  if (!view) return;
  const box = $("#stage-export .settings");
  const runSel = $('[name="run"]', box), ckSel = $('[name="checkpoint"]', box);
  const run = view.runs.find((r) => r.run === runSel.value);
  const key = JSON.stringify([runSel.value, run && run.checkpoints, run && run.exported, run && run.evals.map((e) => e.played)]);
  if (!force && ckSel.dataset.key === key) return;
  ckSel.dataset.key = key;
  const keep = force ? null : (ckSel.value || view.stages.export.params.checkpoint);
  setKids(ckSel, ...(run ? run.checkpoints.slice().reverse().map((n) => {
    const stem = `model_${n}`;
    const ready = run.exported.includes(stem) || run.evals.some((e) => e.played === stem);
    return el("option", {value: stem, text: `${stem}${n === run.final ? " (final)" : ""}${ready ? " · evaluated" : " · evaluated first (about 10 min)"}`});
  }) : []));
  if (keep && [...ckSel.options].some((o) => o.value === keep)) ckSel.value = keep;
}

// ------------------------------------------------------------------------------------------------ actions
function captureScope(mode) {
  const st = view.stages.capture;
  if (mode === "full" || !st.plan || st.plan.error) return {scope: "full", ...view.capture_scopes.full};
  return st.plan;
}

async function onRun(s, mode) {
  const st = view.stages[s];
  clearTimeout(saveTimers[s]);
  if (s === "capture" && mode !== "resume" && $("#redo-all") && $("#redo-all").checked) mode = "full";
  const prm = params(s);
  let q = null;
  if (s === "source" && st.state !== "idle" && mode !== "resume") {
    q = {title: "Cut the clip again?", body: ["Body capture and the later steps will need running again. Training runs are kept."], ok: "Cut again"};
  } else if (s === "capture" && st.state !== "idle" && mode !== "resume") {
    const pl = captureScope(mode);
    q = {title: "Run body capture again?", ok: "Run again", body: [
      el("p", {}, "This redoes ", el("b", {text: pl.parts.join(", ")}), pl.estimate_s ? `, about ${fmtDur(pl.estimate_s)}.` : "."),
      "The current result becomes the previous version: you can compare the two and swap back. Robot motion and the later steps need running and approving again; training runs are kept."]};
  } else if (s === "retarget" && st.state !== "idle" && mode !== "resume") {
    q = {title: "Make the robot motion again?", ok: "Run again", body: [
      "The current robot motion becomes the previous version: you can compare the two and swap back. Training needs approving again; runs are kept."]};
  } else if (s === "train") {
    if (view.stages.train.draft_error && !dirty.train) return toast(view.stages.train.draft_error, "error");
    const sec = trainEstimate(Number(prm.iterations) || 0, Number(prm.envs) || 12288, prm.steps);
    const ch = trainChanges(), warm = initNetwork(prm.init);
    const shown = ch.filter(([o]) => !(warm && ["actor_dims", "critic_dims", "activation", "init_std"].includes(o.key))
      && !(!warm && o.key === "reset_std"));
    q = {title: "Start training?", ok: "Start training", body: [
      el("p", {}, el("b", {text: `${prm.iterations} iterations`}), ` on ${prm.envs} parallel simulations, ${prm.init === "scratch" ? "from scratch" : prm.init.replace("continue:", "continuing ")}.`),
      shown.length ? el("div", {}, el("p", {text: `Changed from the defaults (${shown.length}):`}),
        el("ul", {class: "changes"}, shown.map(([o, v]) => el("li", {}, `${o.label}: `, el("b", {text: optText(o, v) + (o.unit ? ` ${o.unit}` : "")}),
          el("span", {class: "muted", text: ` (default ${optText(o, o.default)})`}))))) : "All other settings are BeyondMimic's defaults.",
      `${prm.stop_early ? "At most about" : "About"} ${fmtDur(sec)} including the evaluation, done around ${finishAt(sec)}. The GPU is busy the whole time; you can stop it and resume later.`]};
  }
  if (q && !(await ask(q))) return;
  await act(async () => {
    await api("POST", `${P(current)}/stages/${s}/run`, {params: prm, mode});
    dirty[s] = false;
  }, `${TITLES[s]} started`);
}

async function onStop(slot) {
  const live = slot === "train" && view.runs.find((r) => r.run === view.stages.train.run);
  const every = (live && live.settings && live.settings.save_every) || 500;
  const q = slot === "train"
    ? {title: "Stop training?", body: `The run keeps its checkpoints (saved every ${every} iterations); Resume continues from the last one.`, ok: "Stop", danger: true}
    : slot === "play" ? {title: "Close the Isaac Sim viewer?", body: "The window on this computer's screen closes.", ok: "Close", danger: true}
      : {title: `Stop ${TITLES[slot].toLowerCase()}?`, body: "Resume continues from the last finished part.", ok: "Stop", danger: true};
  if (!(await ask(q))) return;
  await act(() => api("POST", `${P(current)}/stages/${slot}/stop`), "Stopped");
}

async function onApprove(s, run, next = true) {
  const ok = await act(() => api("POST", `${P(current)}/stages/${s}/approve`, run ? {run} : {}),
    run ? `${run} chosen for the export` : `${TITLES[s]} approved`);
  if (ok && next) {
    const i = STAGES.indexOf(s);
    if (i < STAGES.length - 1) go(current, STAGES[i + 1]);
    window.scrollTo({top: 0, behavior: "smooth"});
  }
}

async function onResume(run) {
  if (!(await ask({title: `Resume ${run}?`, body: "Training continues from its last checkpoint.", ok: "Resume"}))) return;
  await act(() => api("POST", `${P(current)}/stages/train/run`, {params: {}, mode: `resume:${run}`}), `${run} resumed`);
}

async function onRestore(s) {
  const prev = view.stages[s].prev;
  const diff = paramDiff(prev.params, view.stages[s].used).map((d) => `${d.label}: ${d.from} → ${d.to}`);
  const ok = await ask({title: "Swap back to the previous version?", ok: "Swap", body: [
    "The previous version becomes the current one, and the current one becomes the previous version, so you can swap again.",
    diff.length ? el("ul", {}, diff.map((t) => el("li", {text: t}))) : null,
    s === "capture" ? "The robot motion made from it comes back with it. Robot motion and training need approving again." : "Training needs approving again."]
    .filter(Boolean)});
  if (!ok) return;
  await act(() => api("POST", `${P(current)}/stages/${s}/restore`), "Swapped to the previous version");
}

async function onPlay() {
  const box = $("#stage-export .settings");
  const run = $('[name="run"]', box).value, checkpoint = $('[name="checkpoint"]', box).value;
  if (!run || !checkpoint) return toast("Pick a run and a checkpoint first.", "error");
  await act(() => api("POST", `${P(current)}/play`, {run, checkpoint}),
    "Opening Isaac Sim on this computer's screen (about a minute to start)");
}

function autoPlan() {
  const v = view, steps = [];
  let total = 0;
  for (const s of STAGES) {
    const st = v.stages[s], w = v.steps[STAGES.indexOf(s)];
    if (st.readonly || w === "done" || (s === "export" && w === "done")) continue;
    let sec = null, what = TITLES[s];
    if (s === "source") sec = 30;
    if (s === "capture") sec = (st.plan && !st.plan.error && st.state !== "idle" ? st.plan.estimate_s : v.capture_scopes.full.estimate_s);
    if (s === "retarget") sec = v.frames ? 30 + 0.06 * v.frames : 180;
    if (s === "train") {
      const p = st.params;
      sec = trainEstimate(Number(p.iterations) || 0, Number(p.envs) || 12288, p.steps);
      what = `${TITLES[s]} (${p.iterations} iterations)`;
    }
    if (s === "export") sec = 90;
    if (st.state === "running" && st.started) sec = sec !== null ? Math.max(0, sec - since(st.started)) : sec;
    if (st.state === "done" && s !== "train") sec = 0;
    if (sec) total += sec;
    steps.push(`${what}${sec ? `: about ${fmtDur(sec)}` : ""}`);
  }
  return {steps, total};
}

async function onAuto(ev) {
  const on = ev.target.checked;
  if (on) {
    const pl = autoPlan();
    const ok = await ask({title: "Run the remaining steps on their own?", ok: "Turn on auto-run", body: [
      "Each step is approved as soon as it succeeds, with the settings shown now, and the bundle is built at the end. Auto-run stops at the first failure.",
      el("ul", {}, pl.steps.map((t) => el("li", {text: t}))),
      pl.total ? el("p", {}, el("b", {text: `About ${fmtDur(pl.total)} in all, done around ${finishAt(pl.total)}.`})) : null].filter(Boolean)});
    if (!ok) { ev.target.checked = false; return; }
  }
  const prm = {};
  STAGES.forEach((s) => { if (!view.stages[s].readonly) prm[s] = params(s); });
  await act(() => api("POST", `${P(current)}/auto`, {auto: on, params: prm}), on ? "Auto-run on" : "Auto-run off");
}

function focusSettings(s) {
  const f = $(`#stage-${s} .settings input:not([disabled]), #stage-${s} .settings select:not([disabled])`);
  if (f) { f.scrollIntoView({behavior: "smooth", block: "center"}); f.focus(); }
}

async function copyText(text, msg) {
  if (!text) return;
  try { await navigator.clipboard.writeText(text); toast(msg, "ok"); } catch (_) { toast(text); }
}

function editNotes() {
  const box = $("#p-notes");
  const ta = el("textarea", {rows: "3", maxlength: "2000"});
  ta.value = view.notes || "";
  setKids(box, ta,
    el("div", {class: "row"},
      el("button", {class: "btn small primary", type: "button", text: "Save", onclick: async () => {
        await act(() => api("POST", `${P(current)}/notes`, {notes: ta.value}), "Notes saved");
        sig.notes = null;
        renderHeader(view);
      }}),
      el("button", {class: "btn small", type: "button", text: "Cancel", onclick: () => { sig.notes = null; renderHeader(view); }})));
  sig.notes = "editing";
  ta.focus();
}

async function openDelete() {
  const d = $("#dlg-delete"), f = $("#form-delete");
  f.reset();
  $("#del-error").textContent = "";
  $("#del-name").textContent = current;
  setKids($("#del-body"), el("p", {text: "Working out what it holds…"}));
  $('button[type="submit"]', f).disabled = true;
  d.showModal();
  try {
    const u = await api("GET", `${P(current)}/disk`);
    const items = [el("li", {text: `The project folder (${view.dir}): upload, clip, previous versions, exports, ${num(u.gb.project, 2)} GB`})];
    if (u.kind === "upload") items.push(el("li", {text: `Its body and robot motion in data/gvhmr, sam3dbody, body_motion and g1_motion: ${num(u.gb.data, 2)} GB`}));
    setKids($("#del-body"), el("p", {text: "This removes, for good:"}), el("ul", {}, items),
      u.kind === "import" ? el("p", {class: "hint", text: "This is an imported clip: its processed data and the runs from before the studio stay."}) : null);
    $("#del-runs-wrap").hidden = !u.runs.length;
    $("#del-runs-label").textContent = `Also delete its ${plural(u.runs.length, "training run")} from logs/rsl_rl (${num(u.gb.runs, 2)} GB): ${u.runs.join(", ")}`;
  } catch (e) {
    $("#del-error").textContent = e.message;
  }
}

// ------------------------------------------------------------------------------------------------ rendering
async function refresh() {
  if (!current) return;
  const name = current;
  let v;
  try {
    v = await api("GET", P(name));
  } catch (e) {
    if (/no project/i.test(e.message)) {
      toast(e.message, "error");
      go(null, null, false);
    } else if (/restarted/.test(e.message)) {
      showRestarted();
    }
    return;
  }
  if (name !== current) return;
  view = v;
  if (!activeStage) {
    activeStage = v.focus.stage;
    showStage(activeStage);
  } else if (!$(`#stage-${activeStage}`).hidden === false) {
    showStage(activeStage);
  }
  render(v);
}

function showRestarted() {
  if ($("#restarted")) return;
  document.body.prepend(el("div", {class: "banner failed", id: "restarted", style: "margin:0;border-radius:0"}, icon("alert"),
    el("span", {class: "grow", text: "The studio was restarted, so this page lost its connection."}),
    el("button", {class: "btn small primary", type: "button", text: "Reload", onclick: () => location.reload()})));
}

function render(v) {
  renderHeader(v);
  renderBanner(v);
  renderStepper(v);
  STAGES.forEach((s) => renderStage(s, v.stages[s], v));
  updateTitle();
}

function renderHeader(v) {
  $("#p-name").textContent = v.name;
  const kind = $("#p-kind");
  kind.textContent = v.kind === "import" ? "imported clip" : "uploaded video";
  kind.className = `badge ${v.kind === "import" ? "imported" : ""}`;
  const info = v.stages.source.source_info;
  $("#p-meta").textContent = [`created ${fmtTime(v.created)}`, info && info.duration ? `${num(info.duration)} s clip` : null,
    v.runs.length ? plural(v.runs.length, "training run") : null, v.dir].filter(Boolean).join(" · ");
  const tkey = String(v.thumb);
  if (sig.thumb !== tkey) {
    sig.thumb = tkey;
    setKids($("#p-thumb"), v.thumb ? thumbImg(v.name, v.thumb) : icon("film"));
  }
  if (sig.notes !== "editing" && sig.notes !== v.notes) {
    sig.notes = v.notes;
    setKids($("#p-notes"), v.notes ? el("span", {text: v.notes}) : el("span", {class: "muted", text: "No notes."}),
      el("button", {class: "link", type: "button", text: v.notes ? "Edit" : "Add notes", onclick: editNotes}));
  }
  const auto = $("#auto-toggle");
  if (document.activeElement !== auto) auto.checked = v.auto;
  $("#auto-sub").textContent = v.auto ? "on: approving each step" : "off";
}

function thumbImg(name, ver) {
  const img = el("img", {alt: "", loading: "lazy", src: fileUrl("thumb", ver, {}, name)});
  img.addEventListener("error", () => img.replaceWith(icon("film")));
  return img;
}

function stageProgress(s, v) {
  const st = v.stages[s];
  if (s === "train") {
    const run = v.runs.find((r) => r.run === st.run);
    if (run && run.status === "evaluating") return "evaluating the policy (about 15 min)";
    if (run && run.progress) {
      const p = run.progress, total = run.iterations || p.total, eta = etaSeconds(p.last.eta);
      return `iteration ${p.it + 1} of ${total}` + (eta ? `, about ${fmtDur(eta)} left (done around ${finishAt(eta + 900)} with the evaluation)` : "");
    }
    return "starting Isaac Sim";
  }
  const p = st.progress;
  if (p && p.estimate_s && st.started) {
    const left = p.estimate_s - since(st.started);
    return left > 0 ? `about ${fmtDur(left)} left` : "should finish soon";
  }
  return st.started ? `running for ${fmtDur(since(st.started))}` : "";
}

function renderBanner(v) {
  const f = v.focus, b = $("#p-banner");
  const key = JSON.stringify([f, v.message, v.auto, activeStage, f.kind === "running" ? stageProgress(f.stage, v) : ""]);
  if (sig.banner === key) return;
  sig.banner = key;
  const goBtn = (label) => (activeStage !== f.stage
    ? el("button", {class: "btn small", type: "button", onclick: () => go(current, f.stage)}, label, icon("fwd")) : null);
  let ic, text, sub, action = null;
  if (f.kind === "running") {
    ic = el("span", {class: "spinner"});
    text = `${TITLES[f.stage]} is running`;
    sub = stageProgress(f.stage, v);
    action = goBtn("Show");
  } else if (f.kind === "failed") {
    ic = icon("alert");
    text = `${TITLES[f.stage]} ${v.stages[f.stage].state}`;
    sub = (v.stages[f.stage].error && v.stages[f.stage].error.hint) || "See what went wrong in the step.";
    action = goBtn("See what went wrong");
  } else if (f.kind === "review") {
    ic = icon("eye");
    text = f.stage === "train" ? "Training finished: choose the run to export" : `Needs your review: ${TITLES[f.stage]}`;
    sub = "Check the result, then approve it or change the settings and run it again.";
    action = goBtn("Review");
  } else if (f.kind === "todo") {
    ic = icon("play");
    text = `Next: ${TITLES[f.stage]}`;
    sub = SHORT[f.stage];
    action = goBtn("Go");
  } else {
    ic = icon("check");
    text = "Done: the bundle is ready";
    sub = "Download it, or open the policy in Isaac Sim.";
    action = goBtn("Results & export");
  }
  b.className = `banner ${f.kind}`;
  b.hidden = false;
  setKids(b, ic, el("div", {class: "grow"}, el("strong", {text}), sub ? el("small", {text: sub}) : null,
    v.message ? el("span", {class: "msg", text: v.message}) : null), action);
}

function stepSub(s, st, w, v) {
  if (w === "imported") return "imported";
  if (w === "running") return s === "train" ? stageProgress("train", v).replace(/,.*$/, "") : `running ${fmtDur(since(st.started))}`;
  if (w === "failed") return st.state;
  if (w === "review") return s === "train" ? "choose a run" : "needs review";
  if (w === "done") return s === "export" ? "bundle ready" : s === "train" ? `using ${v.approved_run}` : "approved";
  return st.blocked ? "waiting" : "ready to run";
}

function renderStepper(v) {
  STAGES.forEach((s, i) => {
    const li = $(`[data-step="${s}"]`);
    if (!li) return;
    const st = v.stages[s], w = v.steps[i];
    li.className = `st-${w}${s === activeStage ? " active" : ""}`;
    const btn = $(".step", li);
    btn.setAttribute("aria-current", s === activeStage ? "step" : "false");
    btn.title = st.blocked && w === "todo" ? st.blocked : "";
    const key = `${w}|${st.blocked && w === "todo" ? 1 : 0}`;
    const ic = $(".step-icon", li);
    if (ic.dataset.k !== key) {
      ic.dataset.k = key;
      setKids(ic, w === "done" || w === "imported" ? icon("check") : w === "failed" ? icon("x")
        : w === "running" ? el("span", {class: "spinner"}) : w === "todo" && st.blocked ? icon("lock") : String(i + 1));
    }
    $(".step-sub", li).textContent = stepSub(s, st, w, v);
  });
}

function badgeFor(s, st, v) {
  const w = v.steps[STAGES.indexOf(s)];
  if (w === "imported") return ["imported", "imported"];
  if (w === "running") return ["running", s === "train" ? "training" : "running"];
  if (w === "failed") return [st.state, st.state];
  if (w === "done") return s === "export" ? ["ready", "bundle ready"] : ["approved", "approved"];
  if (w === "review") return ["review", s === "train" ? "choose a run" : "needs review"];
  return ["", st.blocked ? "waiting" : "ready to run"];
}

function renderStage(s, st, v) {
  const card = $(`#stage-${s}`);
  if (!card) return;
  const [cls, label] = badgeFor(s, st, v);
  const badge = $(".panel-head .badge", card);
  badge.className = `badge ${cls}`;
  badge.textContent = label;
  const running = st.state === "running";
  $(".panel-meta", card).textContent = running ? `started ${fmtTime(st.started)} · ${fmtDur(since(st.started))}`
    : st.ended && st.started ? `ran ${fmtTime(st.started)}–${fmtTime(st.ended)} (${fmtDur((new Date(st.ended) - new Date(st.started)) / 1000)})` : "";
  $(".settings-card", card).hidden = st.readonly;
  $(".panel-body", card).classList.toggle("single", st.readonly);

  const btn = (a) => $(`[data-actions="${s}"] [data-act="${a}"]`, card);
  if (btn("run")) {
    btn("run").disabled = !!st.blocked || running;
    btn("resume").hidden = !(["capture", "retarget"].includes(s) && ["failed", "stopped"].includes(st.state));
    btn("resume").disabled = !!st.blocked;
    btn("stop").hidden = !running;
    $(".run-label", card).textContent = runLabel(s, st, v);
    const note = $(`[data-actions="${s}"] .run-note`, card);
    note.textContent = st.blocked && !running ? st.blocked : "";
  }
  // training settings are for the next run, so they stay editable while a run is going
  $$("input, select, textarea", $(".settings", card)).forEach((i) => (i.disabled = running && s !== "train"));

  const pkey = JSON.stringify(st.params);
  if (sig[`${s}:params`] !== pkey && !dirty[s]) {
    if (fill(s, st.params)) sig[`${s}:params`] = pkey;
  }
  RENDER[s](card, st, v);
  markChanged(s);
  renderError(s, st);
  renderDecision(s, st, v);
  const d = $("details.log", card);
  if (d && d.open && running) loadLog(s, d);
}

function runLabel(s, st, v) {
  if (s === "capture") {
    if (st.state === "idle") return RUN_LABEL[s];
    const redo = $("#redo-all") && $("#redo-all").checked;
    const pl = captureScope(redo ? "full" : "fresh");
    const t = pl.estimate_s ? ` (about ${fmtDur(pl.estimate_s)})` : "";
    return pl.scope === "full" ? `Run everything again${t}` : pl.scope === "camera" ? `Refit the camera${t}` : `Redo the merge${t}`;
  }
  if (s === "train" || s === "export") return RUN_LABEL[s];
  return st.state === "idle" ? RUN_LABEL[s] : "Run again";
}

function renderError(s, st) {
  const box = $(`#stage-${s} .error-box`);
  const e = st.error;
  const key = JSON.stringify(e);
  if (sig[`err:${s}`] === key) return;
  sig[`err:${s}`] = key;
  if (!e) { box.hidden = true; setKids(box); return; }
  box.hidden = false;
  const stopped = st.state === "stopped";
  setKids(box,
    el("div", {class: "error-head"}, icon("alert"),
      el("strong", {text: stopped ? `${TITLES[s]} was stopped` : `${TITLES[s]} failed${e.code ? ` (exit code ${e.code})` : ""}`})),
    e.hint ? el("p", {text: e.hint}) : el("p", {text: "The end of its log is below (error lines marked); the full log is at the bottom of this step."}),
    e.lines.length ? el("pre", {class: "log-snip"}, e.lines.map((ln, i) => el("span", {class: e.marks.includes(i) ? "mark" : ""}, `${ln}\n`))) : null,
    el("div", {class: "actions"},
      ["capture", "retarget"].includes(s) ? el("button", {class: "btn primary", type: "button", text: "Resume", onclick: () => onRun(s, "resume")}) : null,
      s !== "train" ? el("button", {class: "btn", type: "button", text: "Run again", onclick: () => onRun(s, "fresh")}) : null,
      el("button", {class: "btn ghost", type: "button", onclick: () => openLog(s)}, icon("log"), "Open the full log")));
}

function bestRun(v) {
  const scored = v.runs.map((r) => ({r, s: (lastEval(r) || {}).summary})).filter((x) => x.s && x.r.status === "finished");
  scored.sort((a, b) => (b.s.completion - a.s.completion) || (a.s.body_pos_err_cm - b.s.body_pos_err_cm));
  return scored.length ? scored[0].r : null;
}

function renderDecision(s, st, v) {
  const d = $(`#stage-${s} .decision`);
  const w = v.steps[STAGES.indexOf(s)];
  let key = "none", content = null, quiet = false;
  const nextS = STAGES[STAGES.indexOf(s) + 1];
  const first = st.approve_first && STAGES.find((x) => TITLES[x] === st.approve_first);
  if (w === "review" && first) {
    key = `first:${s}:${first}`;
    content = [el("div", {class: "decision-text"}, el("strong", {text: `Approve ${TITLES[first].toLowerCase()} first`}),
      el("span", {text: `Steps are approved in order; this one can be approved after “${TITLES[first]}”.`})),
    el("div", {class: "decision-actions"},
      el("button", {class: "btn primary", type: "button", onclick: () => go(current, first)}, `Go to ${TITLES[first]}`, icon("fwd")))];
  } else if (["source", "capture", "retarget"].includes(s) && w === "review") {
    key = `review:${s}`;
    const what = {source: "Is this the part of the video to use?", capture: "Does the body follow the dancer?",
      retarget: "Does the robot copy the dancer well enough?"}[s];
    content = [el("div", {class: "decision-text"}, el("strong", {text: what}),
      el("span", {text: `Approve to continue with ${TITLES[nextS].toLowerCase()}, or change the settings on the left and run it again.`})),
    el("div", {class: "decision-actions"},
      el("button", {class: "btn", type: "button", onclick: () => focusSettings(s)}, icon("edit"), "Change settings"),
      el("button", {class: "btn ok big", type: "button", onclick: () => onApprove(s)}, icon("check"), "Approve & continue"))];
  } else if (s === "train" && w === "review") {
    const best = bestRun(v);
    key = `train:${best && best.run}`;
    if (best) {
      content = [el("div", {class: "decision-text"}, el("strong", {text: "Choose the run to export"}),
        el("span", {text: `${best.run} has the best evaluation (${Math.round(best.evals.length && lastEval(best).summary.completion * 100)}% completed, ${num(lastEval(best).summary.body_pos_err_cm)} cm body error). Compare the runs above, or use it.`})),
      el("div", {class: "decision-actions"},
        el("button", {class: "btn ok big", type: "button", onclick: () => onApprove("train", best.run)}, icon("check"), `Use ${best.run} & continue`))];
    }
  } else if (w === "done" && nextS && !v.stages[s].readonly) {
    key = `done:${s}`;
    quiet = true;
    content = [el("div", {class: "decision-text"}, el("strong", {text: s === "train" ? `Using ${v.approved_run}` : "Approved"}),
      el("span", {text: `Next: ${TITLES[nextS].toLowerCase()}.`})),
    el("div", {class: "decision-actions"}, el("button", {class: "btn", type: "button", onclick: () => go(current, nextS)}, `Go to ${TITLES[nextS]}`, icon("fwd")))];
  }
  if (sig[`dec:${s}`] === key) return;
  sig[`dec:${s}`] = key;
  d.hidden = !content;
  d.classList.toggle("quiet", quiet);
  setKids(d, content);
}

function progressCard(title, p, st) {
  const steps = (p && p.steps) || [];
  const pct = p && p.estimate_s && st.started ? 100 * since(st.started) / p.estimate_s : null;
  const left = p && p.estimate_s && st.started ? p.estimate_s - since(st.started) : null;
  return el("div", {class: "progress-card"},
    el("h4", {}, el("span", {class: "spinner"}), title),
    pct !== null ? bar(Math.min(pct, 99)) : null,
    el("div", {class: "small"}, `Running for ${fmtDur(since(st.started))}`,
      left !== null ? (left > 0 ? ` · about ${fmtDur(left)} left, done around ${finishAt(left)}` : " · should finish soon") : ""),
    steps.length ? el("ol", {class: "substeps"}, steps.map((x, i) => {
      const last = i === steps.length - 1;
      return el("li", {class: last ? "cur" : "done"}, last ? el("span", {class: "spinner"}) : icon("check"),
        el("span", {text: x.step}), el("time", {text: fmtTime(x.time)}));
    })) : null,
    p && p.current ? el("div", {class: "now", text: p.current}) : null);
}

function compareToggle(s, st) {
  const prev = st.prev;
  if (!prev) return null;
  return el("div", {class: "seg"},
    el("button", {type: "button", "aria-pressed": String(!compareOn[s]), onclick: () => { compareOn[s] = false; sig[s] = null; renderStage(s, st, view); }}, icon("eye"), "Current"),
    el("button", {type: "button", "aria-pressed": String(!!compareOn[s]), disabled: !prev.media.length,
      title: prev.media.length ? "" : "The previous version has no videos",
      onclick: () => { compareOn[s] = true; sig[s] = null; renderStage(s, st, view); }}, icon("compare"), "Compare with previous"));
}

function prevBar(s, st) {
  const prev = st.prev;
  const diff = paramDiff(st.used, prev.params);
  return el("div", {class: "diff"},
    icon("clock"),
    el("b", {text: `Previous version (${fmtTime(prev.started || prev.saved)}${prev.ok ? "" : ", failed"}):`}),
    diff.length ? diff.map((d) => el("span", {}, `${d.label} `, el("b", {text: d.to}), el("span", {class: "arrow", text: " now, was "}), d.from))
      : el("span", {class: "muted", text: "same settings as now"}),
    el("div", {class: "actions"}, el("button", {class: "btn small", type: "button", onclick: () => onRestore(s)}, icon("swap"), "Swap back to it")));
}

function checklist(items) {
  return el("div", {}, el("div", {class: "subhead", text: "What to check"}),
    el("ul", {class: "checklist"}, items.map((t) => el("li", {}, icon("check"), el("span", {text: t})))));
}

const RENDER = {
  source(card, st, v) {
    const player = $("#upload-player", card);
    const up = st.media.find((m) => m.key === "upload");
    const trim = $("#trim", card);
    if (up && player) {
      const url = fileUrl("upload", up.v);
      if (player.dataset.src !== url) { player.src = url; player.dataset.src = url; }
    }
    if ($("#preview-note")) {
      $("#preview-note").textContent = st.preview_state === "running" ? "Making a copy any browser can play…"
        : st.preview_state === "failed" ? "No browser copy could be made; this browser may not play the original." : "";
    }
    if (trim) {
      trim.hidden = st.readonly || !up;
      trim.draw();
    }
    const upArea = player && player.closest(".vbox");
    if (upArea) upArea.hidden = st.readonly || !up;
    const key = JSON.stringify([st.state, st.media, st.source_info, st.readonly]);
    if (sig.source === key) return;
    sig.source = key;
    const r = $(".clip-area", card);
    const clip = st.media.find((m) => m.key === "source");
    if (clip) {
      const i = st.source_info || {};
      setKids(r, el("div", {class: "subhead", text: st.readonly ? "Clip (imported)" : "Clip to process"}),
        el("div", {class: st.readonly ? "vbox" : "clip-card"},
          el("div", {class: "vframe"}, makeVideo(fileUrl("source", clip.v))),
          kv({"Length": i.duration ? `${num(i.duration)} s (${Math.round(i.duration * FPS)} frames at 30 fps)` : null,
            "Size": i.width ? `${i.width} × ${i.height}` : null,
            "Music": st.readonly ? null : (v.has_audio ? "kept for the final video" : "none in the upload")})),
      st.readonly ? null : checklist(["The clip starts and ends where the dance does", "The whole body and the feet stay in view", "Only one person dances in it"]));
    } else {
      setKids(r, st.state === "running" ? progressCard("Cutting the clip", null, st)
        : st.state === "failed" ? null : placeholder("The clip to process appears here after you cut it.", "film"));
    }
  },

  capture(card, st, v) {
    const planBox = $("#capture-plan", card);
    if (planBox) {
      const redo = $("#redo-all") && $("#redo-all").checked;
      const pl = st.state === "idle" ? {scope: "full", ...v.capture_scopes.full} : captureScope(redo ? "full" : "fresh");
      setKids(planBox, st.plan && st.plan.error ? el("span", {class: "was", text: st.plan.error}) : [
        el("b", {text: st.state === "idle" ? "Running it will do:" : pl.scope === "full" ? "Running it again redoes everything:" : "Running it again redoes only:"}),
        el("ol", {}, pl.parts.map((t) => el("li", {text: t}))),
        pl.estimate_s ? el("span", {class: "muted"}, `About ${fmtDur(pl.estimate_s)}.`) : null,
        st.state !== "idle" && pl.scope !== "full" ? el("span", {class: "muted"}, " Parts not affected by the changed settings are reused.") : null]);
    }
    const r = $(".result-area", card);
    if (st.state === "running") {
      sig.capture = null;
      const scope = (st.progress && st.progress.scope) || "full";
      setKids(r, progressCard(scope === "full" ? "Body capture is running" : scope === "camera" ? "Refitting the camera" : "Redoing the merge", st.progress, st));
      return;
    }
    const key = JSON.stringify([st.state, st.media, st.prev, compareOn.capture, st.used]);
    if (sig.capture === key) return;
    sig.capture = key;
    if (st.media.length) {
      const cur = st.media.map((m) => ({label: m.label, url: fileUrl(m.key, m.v)}));
      const comparing = compareOn.capture && st.prev && st.prev.media.length;
      setKids(r,
        st.prev ? el("div", {class: "vhead"}, compareToggle("capture", st)) : null,
        st.prev ? prevBar("capture", st) : null,
        comparing ? compareView(cur, st.prev.media.map((m) => ({label: m.label, url: fileUrl(m.key, m.v)})),
          diffText(st.used, st.prev.params, "to"), diffText(st.used, st.prev.params, "from")) : vplayer(cur),
        checklist(["The body follows the dancer in every frame", "The knees bend as deep as the dancer's", "The feet stay on the floor in the world view",
          "No jitter or sudden flips (try more smoothing)"]));
    } else {
      setKids(r, st.state === "failed" || st.state === "stopped" ? null
        : placeholder(st.readonly ? "Imported clip: the body motion videos are not in the studio." : "Videos of the recovered body motion appear here.", "body"));
    }
  },

  retarget(card, st, v) {
    const est = $("#retarget-est", card);
    if (est) est.textContent = v.frames ? `About ${fmtDur(30 + 0.06 * v.frames)} for this clip.` : "";
    const r = $(".result-area", card);
    if (st.state === "running") {
      sig.retarget = null;
      setKids(r, progressCard("Making the robot motion", st.progress, st));
      return;
    }
    const key = JSON.stringify([st.state, st.media, st.report ? st.report.length : 0, st.checks, st.prev, compareOn.retarget, st.used]);
    if (sig.retarget === key) return;
    sig.retarget = key;
    const side = st.media.find((m) => m.key === "retarget_side");
    if (!side && !st.report) {
      setKids(r, st.state === "failed" || st.state === "stopped" ? null
        : placeholder(st.readonly ? "Imported clip: see the report and videos in data/g1_motion." : "The robot next to the dancer appears here.", "robot"));
      return;
    }
    const comparing = compareOn.retarget && st.prev && st.prev.media.length;
    const cur = side ? [{label: side.label, url: fileUrl(side.key, side.v)}] : [];
    setKids(r,
      st.prev ? el("div", {class: "vhead"}, compareToggle("retarget", st)) : null,
      st.prev ? prevBar("retarget", st) : null,
      comparing ? compareView(cur, st.prev.media.map((m) => ({label: m.label, url: fileUrl(m.key, m.v)})),
        diffText(st.used, st.prev.params, "to"), diffText(st.used, st.prev.params, "from")) : (side ? vplayer(cur) : null),
      st.summary ? motionSummary(st.summary, comparing ? st.prev.summary : null) : null,
      st.checks && st.checks.length ? el("details", {class: "fold"}, el("summary", {text: `Motion file checks (${st.checks.filter((c) => !/^\[(PASS)\]|^OK/.test(c)).length ? "some failed" : "all passed"})`}),
        el("ul", {class: "checks"}, st.checks.map((c) => {
          const pass = /^\[PASS\]|^OK/.test(c);
          return el("li", {class: pass ? "pass" : "fail"}, icon(pass ? "check" : "x"), el("span", {text: c.replace(/^\[(PASS|FAIL|WARN)\]\s*/, "")}));
        }))) : null,
      st.report ? el("details", {class: "fold"}, el("summary", {text: "Full report"}), htmlBlock("report", md(st.report))) : null);
  },

  train(card, st, v) {
    const initSel = $('[name="init"]', card);
    const finished = v.runs.filter((r) => r.final !== null);
    const okey = JSON.stringify(finished.map((r) => [r.run, r.final]));
    if (initSel.dataset.key !== okey) {
      const keep = initSel.value || st.params.init;
      setKids(initSel, el("option", {value: "scratch", text: "From scratch"}),
        el("option", {value: "thattadavu1", text: "Thattadavu1 policy (Tatta-like adavus only)"}),
        finished.map((r) => el("option", {value: `continue:${r.run}`, text: `Continue ${r.run} from model_${r.final}`})));
      initSel.value = [...initSel.options].some((o) => o.value === keep) ? keep : "scratch";
      initSel.dataset.key = okey;
    }
    if (buildTrainOptions(st)) {
      fill("train", st.params, true);
      sig["train:params"] = JSON.stringify(st.params);
    }
    updateTrainEst();
    updateTrainForm();
    if (!selRun || !v.runs.some((r) => r.run === selRun)) {
      selRun = st.run || v.approved_run || (v.runs[v.runs.length - 1] || {}).run || null;
      cmpRuns = new Set(selRun ? [selRun] : []);
    }
    renderRuns(card, st, v);
  },

  export(card, st, v) {
    const box = $(".settings", card);
    const runSel = $('[name="run"]', box);
    const fin = v.runs.filter((r) => r.final !== null);
    const rkey = JSON.stringify([fin.map((r) => r.run), v.approved_run]);
    if (runSel.dataset.key !== rkey) {
      const keep = runSel.value || st.params.run || v.approved_run;
      setKids(runSel, ...fin.map((r) => el("option", {value: r.run, text: r.run + (r.run === v.approved_run ? " (chosen)" : "")})));
      const pick = [keep, v.approved_run, (fin[fin.length - 1] || {}).run].find((x) => x && fin.some((r) => r.run === x));
      runSel.value = pick || "";
      runSel.dataset.key = rkey;
    }
    fillCheckpoints();
    $("#audio-wrap").hidden = !v.has_audio;
    const playing = v.play.state === "running";
    const play = $("#btn-play");
    play.disabled = playing || !runSel.value || Object.values(v.stages).some((x) => x.state === "running");
    $("#btn-play-stop").hidden = !playing;
    $("#play-state").textContent = playing
      ? `Isaac Sim is open on this computer's screen with ${v.play.run} / ${v.play.checkpoint}; it closes at the end of the clip.`
      : "Plays the policy once in real time on this computer's screen. Each bundle's README has the command for doing it by hand.";

    const key = JSON.stringify([v.exports.map((e) => [e.id, e.ready, e.size_mb, e.files.length]), st.state, st.export_id]);
    if (sig.export === key) return;
    sig.export = key;
    const r = $(".result-area", card);
    const building = st.state === "running";
    if (!v.exports.length) {
      setKids(r, building ? progressCard("Building the bundle", null, st)
        : placeholder("Bundles appear here: the policy (ONNX, TorchScript and checkpoint), motion files, videos, evaluation and a README, zipped.", "box"));
      return;
    }
    const list = v.exports.slice().reverse();
    setKids(r, building ? progressCard("Building the bundle (evaluating first if needed)", null, st) : null,
      el("ul", {class: "export-list"}, list.map((e, i) => {
        const b = building && st.export_id === e.id;
        return el("li", {class: `xcard${i === 0 && e.ready ? " latest" : ""}`},
          el("div", {class: "xhead"},
            icon("box"), el("strong", {text: `${e.run} · ${e.checkpoint}`}),
            el("span", {class: `badge ${b ? "running" : e.ready ? "ready" : "failed"}`, text: b ? "building" : e.ready ? `${e.size_mb} MB` : "not built"}),
            el("span", {class: "muted small", text: fmtTime(e.created)}), el("span", {class: "grow"}),
            e.ready ? el("a", {class: "btn small primary", href: fileUrl("export_zip", e.size_mb, {x: e.id}), download: `${e.id}.zip`}, icon("download"), "Download zip") : null),
          e.ready ? el("div", {class: "path"}, `Unpacked in ${e.dir.replace(/^.*?(data\/studio\/)/, "$1")} `,
            el("button", {class: "link", type: "button", text: "copy", onclick: () => copyText(e.dir, "Path copied")})) : null,
          e.has_audio_video ? el("details", {}, el("summary", {text: "Robot video with the music"}), el("div", {class: "vframe"}, makeVideo(fileUrl("export_audio", e.size_mb, {x: e.id})))) : null,
          e.files.length ? el("details", {}, el("summary", {text: `What's inside (${e.files.length} files)`}), el("ul", {class: "files"}, e.files.map((f) => el("li", {text: f})))) : null);
      })));
  },
};

function motionSummary(sum, prevSum) {
  const flagged = sum.joints.filter((j) => j.at_limit >= 5 || j.outside_soft >= 10).sort((a, b) => b.at_limit - a.at_limit);
  const prevOf = (name) => prevSum && prevSum.joints.find((j) => j.joint === name);
  const worst = flagged.length ? flagged[0].at_limit : 0;
  const ara = sum.araimandi;
  const pctAra = ara && ara[1] ? Math.round(100 * ara[0] / ara[1]) : null;
  const prevAra = prevSum && prevSum.araimandi && prevSum.araimandi[1] ? Math.round(100 * prevSum.araimandi[0] / prevSum.araimandi[1]) : null;
  return el("div", {class: "scards"},
    el("div", {class: "scard"},
      el("h5", {}, icon(worst >= 15 ? "alert" : "check"), "Joints at their limit"),
      flagged.length ? flagged.slice(0, 6).map((j) => {
        const p = prevOf(j.joint);
        return el("div", {class: `meter${j.at_limit >= 15 ? " bad" : ""}`},
          el("span", {text: prettyJoint(j.joint)}), bar(Math.min(100, j.at_limit * 3)),
          el("span", {class: "val"}, `${j.at_limit}%`, p ? el("small", {text: ` was ${p.at_limit}%`}) : null));
      }) : el("p", {class: "small", text: "No joint is at its limit in more than 5% of the frames."}),
      el("p", {class: "foot", text: "Share of frames at the joint limit. Joints often at their limit make the motion harder to track; ankle roll is common with web video."})),
    el("div", {class: "scard"},
      el("h5", {}, icon("body"), "Stance"),
      pctAra !== null ? el("div", {}, el("div", {class: "big", text: `${pctAra}%`}),
        el("span", {class: "small"}, `of frames in araimandi (${ara[0]} of ${ara[1]})`, prevAra !== null ? el("small", {class: "muted", text: `, was ${prevAra}%`}) : null)) : null,
      kv({"Knee bend L / R": sum.knee_bend ? `${sum.knee_bend[0]}° / ${sum.knee_bend[1]}°` : null,
        "Turnout L / R": sum.turnout ? `${sum.turnout[0]}° / ${sum.turnout[1]}°` : null}),
      el("p", {class: "foot", text: "Medians over the clip; araimandi = both knees bent more than 60°."})),
    el("div", {class: "scard"},
      el("h5", {}, icon("robot"), "Feet while planted"),
      sum.feet.length ? kv(Object.fromEntries(sum.feet.map((f) => [`${f.foot[0].toUpperCase()}${f.foot.slice(1)} foot`,
        el("span", {}, `slides ${num(f.slide_median)} mm/frame (95%: ${num(f.slide_p95)})`, el("br"), `height ${f.z_p5_mm} to ${f.z_p95_mm} mm`)]))) : el("p", {class: "small muted", text: "No foot contact data."}),
      el("p", {class: "foot", text: "While the dancer's foot is planted: how much the robot's sole slides per frame, and how far it is above (+) or below (−) the floor."})));
}

// ------------------------------------------------------------------------------------------------ training runs
function runStatusCls(status) {
  return {training: "running", evaluating: "running", starting: "running", finished: "ready", stopped: "stopped"}[status] || "";
}

function lastEval(run) {
  if (!run || !run.evals.length) return null;
  return run.evals.find((e) => e.played === `model_${run.final}`) || run.evals[run.evals.length - 1];
}

function runSettings(run) {
  const parts = [];
  if (run.envs) parts.push(`${run.envs} sims`);
  if (run.init) parts.push(run.init === "scratch" ? "from scratch" : run.init.startsWith("continue:") ? `continues ${run.init.slice(9)}` : run.init);
  const ms = run.motion_settings;
  const motion = ms ? [ms.capture && `f ${num(ms.capture.f_mm, 0)} mm, smoothing ${paramText("smooth", ms.capture.smooth)}`,
    ms.retarget && `${ms.retarget.scale} scaling, ${ms.retarget.arms} arms${ms.retarget.flip ? ", turned" : ""}`].filter(Boolean).join("; ") : "";
  const ch = (run.changed || []).map((c) => (c.key === "stop_early" ? "stop early"
    : `${c.label.replace(/ \(.*\)$/, "").toLowerCase()} ${c.value}${c.unit ? ` ${c.unit}` : ""}`));
  return [parts.join(" · ") || (run.studio ? "" : "trained before the studio"), motion, ch];
}

function renderRuns(card, st, v) {
  const r = $(".result-area", card);
  if (!v.runs.length) {
    if (sig.train !== "empty") {
      setKids(r, placeholder("No training runs yet. Training starts once the robot motion is approved.", "chart"));
      sig.train = "empty";
    }
    return;
  }
  if (sig.train !== "runs") {
    setKids(r, el("div", {class: "table-wrap"}, el("table", {class: "runs-table"})),
      el("div", {class: "run-live"}), el("div", {class: "run-eval"}), el("div", {class: "run-log"}));
    sig.train = "runs";
    sig.runsTable = sig.runEval = sig.runLog = sig.runLive = null;
  }
  const tkey = JSON.stringify([v.runs.map((x) => [x.run, x.status, x.final, x.evals.length, x.progress ? Math.floor(x.progress.it / 25) : null]),
    selRun, [...cmpRuns], v.approved_run]);
  if (sig.runsTable !== tkey) {
    sig.runsTable = tkey;
    buildRunsTable($(".runs-table", r), v);
  }
  const run = v.runs.find((x) => x.run === selRun);
  renderRunLive($(".run-live", r), run, v);
  const ekey = JSON.stringify([selRun, run && run.evals.map((e) => [e.label, e.updated]), v.runs.map((x) => (lastEval(x) || {}).updated)]);
  if (sig.runEval !== ekey) {
    sig.runEval = ekey;
    renderRunEval($(".run-eval", r), run, v);
  }
  if (sig.runLog !== selRun) {
    sig.runLog = selRun;
    setKids($(".run-log", r), run ? logDetails(`run:${run.run}`, `Training log of ${run.run}`) : null);
  }
  const d = $(".run-log details", r);
  if (d && d.open && run && ["training", "starting"].includes(run.status)) loadLog(`run:${run.run}`, d);
}

function buildRunsTable(table, v) {
  const withEval = v.runs.map((x) => (lastEval(x) || {}).summary).filter(Boolean);
  const best = (k, better) => (withEval.length > 1 ? withEval.reduce((m, s) => (better(s[k], m) ? s[k] : m), withEval[0][k]) : null);
  const bestErr = best("body_pos_err_cm", (a, b) => a < b), bestJoint = best("joint_err_deg", (a, b) => a < b);
  const star = () => el("span", {class: "pill best", text: "best"});
  setKids(table,
    el("thead", {}, el("tr", {}, ["", "Run", "Status", "Progress", "Settings", "Evaluation", ""].map((h) => el("th", {text: h})))),
    el("tbody", {}, v.runs.map((run, i) => {
      const ev = lastEval(run), s = ev && ev.summary;
      const total = run.iterations || (run.progress && run.progress.total);
      const done = run.progress ? run.progress.it + 1 : run.final !== null ? run.final + 1 : null;
      const [line1, line2, changes] = runSettings(run);
      const cb = el("input", {type: "checkbox", title: "Draw this run in the charts", "aria-label": `Compare ${run.run}`,
        onchange: (e) => { if (e.target.checked) cmpRuns.add(run.run); else cmpRuns.delete(run.run); sig.runLive = null; renderStage("train", view.stages.train, view); }});
      cb.checked = cmpRuns.has(run.run);
      const color = COLORS[i % COLORS.length];
      const sw = el("i");
      sw.style.cssText = `display:inline-block;width:10px;height:10px;border-radius:3px;background:${color};margin-left:4px;vertical-align:middle`;
      return el("tr", {class: run.run === selRun ? "sel" : ""},
        el("td", {}, cb, sw),
        el("td", {}, el("button", {class: "btn small runbtn", type: "button", text: run.run, title: "Show this run",
          onclick: () => { selRun = run.run; cmpRuns.add(run.run); sig.runsTable = sig.runEval = sig.runLog = sig.runLive = null; renderStage("train", view.stages.train, view); }})),
        el("td", {}, el("span", {class: `badge ${runStatusCls(run.status)}`, text: run.status}),
          v.approved_run === run.run ? el("span", {class: "pill ok", text: "chosen"}) : null,
          run.early_stop ? el("span", {class: "pill best", title: run.early_stop.reason, text: `stopped early at ${run.early_stop.iteration}`}) : null),
        el("td", {}, el("div", {class: "prog"}, el("span", {class: "small", text: done ? `${done}${total ? ` / ${total}` : ""}` : "–"}),
          total && done ? bar(100 * done / total, run.status === "finished" ? "ok" : "") : null)),
        el("td", {class: "settings-cell"}, line1, line2 ? el("br") : null, line2 ? el("span", {class: "muted", text: line2}) : null,
          changes.length ? el("div", {class: "run-changes", title: changes.join("\n")},
            `${changes.slice(0, 3).join(" · ")}${changes.length > 3 ? ` · +${changes.length - 3} more` : ""}`)
            : run.studio && run.settings ? el("div", {class: "muted", text: "default training settings"}) : null),
        el("td", {class: "eval-cell"}, s ? [
          el("div", {}, `${Math.round(s.completion * 100)}% completed`, el("span", {class: `pill ${s.falls ? "warn" : "ok"}`, text: s.falls ? `${s.falls} falls` : "0 falls"})),
          el("div", {class: "muted"}, `body ${num(s.body_pos_err_cm)} cm`, s && bestErr !== null && s.body_pos_err_cm === bestErr ? star() : null,
            ` · joints ${num(s.joint_err_deg)}°`, s && bestJoint !== null && s.joint_err_deg === bestJoint ? star() : null)] : "–"),
        el("td", {},
          run.status === "finished" && v.approved_run !== run.run
            ? el("button", {class: "btn small ok", type: "button", text: "Use this run", onclick: () => onApprove("train", run.run)}) : null,
          run.studio && run.status === "stopped"
            ? el("button", {class: "btn small", type: "button", text: "Resume", onclick: () => onResume(run.run)}) : null));
    })));
}

function renderRunLive(box, run, v) {
  if (!run) { setKids(box); return; }
  const p = run.progress;
  const live = p && ["training", "starting", "evaluating", "stopped"].includes(run.status);
  const key = JSON.stringify([run.run, run.status, p && p.it, [...cmpRuns], v.runs.map((x) => x.progress && x.progress.it)]);
  if (sig.runLive === key) return;
  sig.runLive = key;
  const items = [];
  if (live) {
    const L = p.last, total = run.iterations || p.total, eta = etaSeconds(L.eta);
    items.push(el("div", {class: "eval-head"}, el("h4", {text: `${run.run}: iteration ${p.it + 1} of ${total}`}),
      run.status === "training" && eta ? el("span", {class: "pill best", text: `done around ${finishAt(eta + 900)} with the evaluation`}) : null),
    bar(total ? 100 * (p.it + 1) / total : 0),
    el("div", {class: "stats"},
      el("span", {}, el("small", {text: "Episode length"}), el("b", {text: L.eplen !== undefined ? `${num(L.eplen, 0)} / 500` : "–"})),
      el("span", {}, el("small", {text: "Lost track (hand or foot > 25 cm)"}), el("b", {text: L.ee_term !== undefined ? `${num(L.ee_term * 100, 0)}% of episodes` : "–"})),
      el("span", {}, el("small", {text: "Body error"}), el("b", {text: L.body_err !== undefined ? `${num(L.body_err * 100)} cm` : "–"})),
      el("span", {}, el("small", {text: "Speed"}), el("b", {text: L.sps ? `${Math.round(L.sps / 1000)}k steps/s` : "–"})),
      el("span", {}, el("small", {text: run.status === "training" ? "Time left (training)" : "Ran for"}), el("b", {text: run.status === "training" ? (eta ? fmtDur(eta) : "–") : L.elapsed || "–"}))));
  } else if (p) {
    items.push(el("h4", {text: "Training curves"}));
  }
  const series = v.runs.map((x, i) => ({x, color: COLORS[i % COLORS.length]})).filter(({x}) => (cmpRuns.has(x.run) || x.run === run.run) && x.progress)
    .map(({x, color}) => ({label: x.run, color, points: x.progress.history}));
  if (series.length) {
    items.push(el("div", {class: "charts"},
      chart(series, "eplen", "Episode length (of 500 steps)", 500, (x) => x.toFixed(0)),
      chart(series, "body_err", "Body position error (cm)", null, (x) => x.toFixed(1), 100)),
    el("p", {class: "hint", text: "Tick runs in the table to draw them together. Training numbers include exploration noise; the evaluation runs without it. Episodes near 500 and a falling body error mean it is learning; episodes stuck near 10 after a few hundred iterations mean it is not."}));
  } else {
    items.push(placeholder(run.status === "starting" ? "Starting Isaac Sim…" : "No training log for this run.", "chart"));
  }
  if (run.early_stop) items.splice(live ? 1 : 0, 0, el("p", {class: "note"}, el("b", {text: `Stopped early at iteration ${run.early_stop.iteration}: `}),
    run.early_stop.reason, "."));
  const fc = failChart(run);
  if (fc) items.push(fc);
  if (run.status === "evaluating") items.push(el("div", {class: "progress-card"}, el("h4", {}, el("span", {class: "spinner"}), "Evaluating"),
    el("span", {text: "Training finished; now measuring the policy over 64 runs of the clip and recording the videos. About 15 minutes."})));
  setKids(box, items);
}

const FAIL_COLORS = ["#D55E00", "#E69F00", "#CC79A7", "#0072B2"];  // Okabe-Ito

/* Where in the clip training episodes end in a reset (fail_bins.json, written by scripts/studio_rl/studio_runner.py):
   per second, the chance that an episode passing through it is reset there, by reason; then the same over the run. */
function failChart(run) {
  const f = run.fail;
  if (!f || !f.recent) return null;
  const n = f.bins, terms = f.terms, R = f.recent;
  const tot = (i) => terms.reduce((a, t) => a + (R.fails[t.key][i] || 0), 0);
  const top = niceMax(Math.max(0.0001, ...Array.from({length: n}, (_, i) => tot(i))) * 100);
  const W = 920, H = 190, L = 44, Rm = 10, T = 30, B = 26, bw = (W - L - Rm) / n;
  const Y = (pct) => H - B - (H - T - B) * Math.min(pct, top) / top;
  const pct = (x) => `${(x * 100).toFixed(x < 0.01 ? 2 : 1)}%`;
  let bars = "";
  for (let i = 0; i < n; i++) {
    let acc = 0;  // stacked percent so far
    const parts = terms.map((t, k) => {
      const v = (R.fails[t.key][i] || 0) * 100, y0 = Y(acc), y1 = Y(acc + v);
      acc += v;
      return `<rect x="${(L + i * bw + 0.5).toFixed(1)}" y="${y1.toFixed(1)}" width="${Math.max(1, bw - 1).toFixed(1)}" height="${Math.max(0, y0 - y1).toFixed(1)}" fill="${FAIL_COLORS[k % FAIL_COLORS.length]}"/>`;
    }).join("");
    const t0 = i * f.bin_s;
    const tip = `${t0.toFixed(0)}–${(t0 + f.bin_s).toFixed(0)} s: ${pct(tot(i))} chance of a reset while dancing through it` +
      terms.filter((t) => R.fails[t.key][i]).map((t) => `\n  ${t.label}: ${pct(R.fails[t.key][i])}`).join("") + `\n(from ${Math.round(R.time_s[i])} s of robot time here; click to see it in the evaluation video)`;
    bars += `<g class="bin" data-t="${t0.toFixed(2)}"><rect class="hit" x="${(L + i * bw).toFixed(1)}" y="${T}" width="${bw.toFixed(1)}" height="${H - T - B}" fill="transparent"/>${parts}<title>${esc(tip)}</title></g>`;
  }
  const ticks = [];
  const step = f.clip_s > 60 ? 10 : 5;
  for (let s = 0; s <= f.clip_s; s += step) ticks.push(`<text class="lbl" x="${(L + s / f.bin_s * bw).toFixed(1)}" y="${H - 8}" text-anchor="middle">${s} s</text>`);
  const grid = [0, 0.5, 1].map((q) => `<line class="grid" x1="${L}" x2="${W - Rm}" y1="${Y(top * q)}" y2="${Y(top * q)}"/><text class="lbl" x="${L - 6}" y="${Y(top * q) + 4}" text-anchor="end">${(top * q).toFixed(top < 1 ? 2 : 0)}%</text>`).join("");
  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Where in the clip episodes are reset">${grid}${bars}${ticks.join("")}` +
    `<text class="ttl" x="${L}" y="18">Where it falls: chance of a reset per pass through each second (iterations ${R.from}–${R.to})</text></svg>`;
  const chartBox = htmlBlock("chart fail-chart", svg);
  const heat = (f.heat || []).length > 1 ? heatMap(f) : null;
  const wrap = el("div", {class: "fail-box"}, chartBox,
    el("div", {class: "legend"}, terms.map((t, k) => el("span", {}, (() => { const i = el("i"); i.style.background = FAIL_COLORS[k % FAIL_COLORS.length]; i.style.height = "10px"; return i; })(), t.label))),
    heat,
    el("p", {class: "hint", text: "Training starts episodes more often just before the seconds where the robot keeps falling, so tall bars are the parts it is still learning. Hover a bar for details; click it to jump the evaluation video there."}));
  wrap.addEventListener("click", (ev) => {
    const g = ev.target.closest && ev.target.closest("[data-t]");
    if (g) seekEval(Number(g.dataset.t));
  });
  return wrap;
}

function heatMap(f) {
  const rows = f.heat, n = f.bins, W = 920, L = 90, Rm = 10, T = 26, rh = 9, H = T + rows.length * rh + 8;
  const bw = (W - L - Rm) / n;
  const mx = Math.max(0.0001, ...rows.flatMap((r) => r.rate));
  let cells = "";
  rows.forEach((r, j) => {
    r.rate.forEach((v, i) => {
      if (v <= 0) return;
      const a = Math.min(1, Math.sqrt(v / mx));
      cells += `<rect x="${(L + i * bw).toFixed(1)}" y="${T + j * rh}" width="${(bw + 0.3).toFixed(1)}" height="${rh}" fill="#D55E00" fill-opacity="${a.toFixed(3)}"><title>iterations ${r.from}–${r.to}, ${(i * f.bin_s).toFixed(0)} s: ${(v * 100).toFixed(2)}%</title></rect>`;
    });
    if (j === 0 || j === rows.length - 1 || j % 6 === 0) cells += `<text class="lbl" x="${L - 6}" y="${T + j * rh + rh - 1}" text-anchor="end">it ${r.from}</text>`;
  });
  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Resets over the run"><rect x="${L}" y="${T}" width="${W - L - Rm}" height="${rows.length * rh}" class="frame"/>${cells}` +
    `<text class="ttl" x="${L}" y="18">Over the run: each row is a stretch of iterations, darker means more resets</text></svg>`;
  return htmlBlock("chart heat-chart", svg);
}

function seekEval(t) {
  const v = $("#stage-train .run-eval video");
  if (!v) return toast("This run has no evaluation video yet.");
  const go = () => { v.pause(); v.currentTime = Math.max(0, t - 0.5); };
  if (v.readyState >= 1) go(); else v.addEventListener("loadedmetadata", go, {once: true});
  v.scrollIntoView({behavior: "smooth", block: "center"});
}

function renderRunEval(box, run, v) {
  if (!run || !run.evals.length) { setKids(box); return; }
  const evs = run.evals.slice().sort((a, b) => (b.updated || 0) - (a.updated || 0));
  const verdict = (ok, warn) => el("span", {class: `pill ${ok ? "ok" : warn ? "warn" : "bad"}`, text: ok ? "good" : warn ? "check" : "poor"});
  setKids(box, el("h4", {text: `Evaluation of ${run.run}`}), evs.map((e, i) => {
    const s = e.summary;
    const body = [
      s ? kv({"Checkpoint": e.played,
        "Completed": el("span", {}, `${Math.round(s.completion * 100)}% of ${s.envs} runs of the ${num(s.clip_s, 0)} s clip`, verdict(s.completion >= 0.99, s.completion >= 0.9)),
        "Falls": el("span", {}, String(s.falls), verdict(!s.falls, s.falls <= 2)),
        "Joint error": `${num(s.joint_err_deg)}°`, "Body position error": `${num(s.body_pos_err_cm)} cm`,
        "Body rotation error": `${num(s.body_rot_err_deg)}°`, "Torso position error": `${num(s.anchor_pos_err_cm)} cm`,
        "Pelvis height (robot / reference)": `${num(s.pelvis_z_cm)} / ${num(s.ref_pelvis_z_cm)} cm`})
        : el("p", {class: "hint", text: "No metrics file for the checkpoint in this video."}),
      evalVideos(run, e)];
    return i === 0 ? el("div", {class: "result-area"}, body) : el("details", {class: "fold"}, el("summary", {text: `Earlier evaluation: ${e.label} (${e.played || "?"})`}), body);
  }));
}

function evalVideos(run, e) {
  const items = [["rollout_vs_source.mp4", "eval_vs_source", "Dancer and robot"], ["rollout.mp4", "eval_rollout", "Robot only"]]
    .filter(([f]) => e.videos.includes(f)).map(([, key, label]) => ({label, url: fileUrl(key, e.updated, {run: run.run, ev: e.label})}));
  return items.length ? vplayer(items) : null;
}

// ------------------------------------------------------------------------------------------------ side bar, home, top bar
function focusText(f) {
  return {running: `${TITLES[f.stage]} running`, failed: `${TITLES[f.stage]} failed`,
    review: f.stage === "train" ? "Choose a run" : `Review ${TITLES[f.stage].toLowerCase()}`,
    todo: `Next: ${TITLES[f.stage].toLowerCase()}`, finished: "Bundle ready"}[f.kind] || "";
}

const dots = (steps) => el("span", {class: "dots", "aria-hidden": "true"}, steps.map((w, i) => el("i", {class: `dot ${w}`, title: `${TITLES[STAGES[i]]}: ${w}`})));

function renderSidebar() {
  const ul = $("#project-list");
  const q = ($("#filter").value || "").toLowerCase();
  const list = projects.filter((p) => !q || p.name.toLowerCase().includes(q) || (p.notes || "").toLowerCase().includes(q));
  setKids(ul, list.map((p) => el("li", {}, el("button", {type: "button", "data-name": p.name, "aria-current": p.name === current ? "true" : "false",
    onclick: () => go(p.name, null)},
  el("span", {class: "thumb"}, p.thumb ? thumbImg(p.name, p.thumb) : icon("film")),
  el("span", {}, el("span", {class: "pname", text: p.name}),
    el("span", {class: "pstatus"}, dots(p.steps), focusText(p.focus) + (p.auto ? " · auto" : "")))))));
  if (!list.length) ul.append(el("li", {class: "muted small", text: projects.length ? "No project matches." : "No projects yet."}));
}

function renderHome() {
  const home = $("#home");
  if (home.hidden) return;
  const key = JSON.stringify(projects.map((p) => [p.name, p.steps, p.focus, p.thumb, p.updated]));
  if (sig.home === key) return;
  sig.home = key;
  setKids(home,
    el("section", {class: "hero"},
      el("div", {},
        el("h2", {text: "From a dance video to a dancing robot"}),
        el("p", {text: "Each project takes one dance video through five steps. Every step waits for your review, so you can check the result, change the settings and run it again; or switch on auto-run and let it go through on its own."}),
        el("ol", {class: "flow"}, STAGES.map((s) => el("li", {}, el("b", {}, icon(STEP_ICON[s]), TITLES[s]), SHORT[s])))),
      el("div", {class: "side-actions"},
        el("button", {class: "btn primary big", type: "button", onclick: openNew}, icon("upload"), "New project"),
        el("button", {class: "btn", type: "button", onclick: openImport}, icon("import"), "Import a processed clip"))),
    el("div", {class: "section-title"}, el("h3", {text: "Projects"}), el("span", {class: "muted small", text: projects.length ? plural(projects.length, "project") : ""})),
    el("div", {class: "cards"},
      projects.map((p) => el("button", {class: "pcard", type: "button", onclick: () => go(p.name, null)},
        el("span", {class: "thumb"}, p.thumb ? thumbImg(p.name, p.thumb) : icon("film"), p.duration ? el("span", {class: "tlabel", text: `${Math.round(p.duration)} s`}) : null),
        el("span", {class: "pcard-body"},
          el("span", {class: "pname", text: p.name}),
          el("span", {class: "pstatus"}, dots(p.steps), focusText(p.focus) + (p.auto ? " · auto-run" : "")),
          p.notes ? el("span", {class: "pcard-notes", text: p.notes}) : null,
          el("span", {class: "muted small", text: `updated ${ago(p.updated)}`})))),
      el("button", {class: "pcard new", type: "button", onclick: openNew}, icon("plus"), "New project")));
}

function renderSys(sys) {
  const parts = [];
  if (sys.gpu) {
    const pct = 100 * sys.gpu.mem_used / sys.gpu.mem_total;
    const mini = el("span", {class: "mini"}, el("span"));
    mini.firstChild.style.width = `${pct.toFixed(0)}%`;
    parts.push(el("span", {class: `chip${pct > 80 ? " warn" : ""}`, title: `${sys.gpu.name}: ${sys.gpu.util}% busy, ${sys.gpu.temp} °C`},
      "GPU ", el("b", {text: `${sys.gpu.util}%`}), mini, `${(sys.gpu.mem_used / 1024).toFixed(1)} / ${(sys.gpu.mem_total / 1024).toFixed(0)} GB`));
  }
  parts.push(el("span", {class: "chip", title: "Studio and pipeline GPU jobs wait their turn here"}, "Queue ", el("b", {text: sys.gpu_lock ? "busy" : "free"})));
  parts.push(el("span", {class: "chip"}, "Disk ", el("b", {text: `${sys.free_gb} GB free`})));
  for (const x of sys.running) {
    const stage = STAGES.includes(x.slot) ? x.slot : x.slot === "play" ? "export" : "source";
    parts.push(el("a", {class: "chip", href: hashFor(x.project, stage), title: "Go to it"}, el("span", {class: "pulse"}), el("b", {text: x.project}), x.title));
  }
  setKids($("#sys"), parts);
}

async function refreshSide() {
  try {
    const [pj, sys] = await Promise.all([api("GET", "/api/projects"), api("GET", "/api/system")]);
    projects = pj.projects;
    importable = pj.importable;
    renderSidebar();
    renderHome();
    renderSys(sys);
    notifyTransitions(projects);
  } catch (e) {
    if (/restarted/.test(e.message)) showRestarted();
    else setKids($("#sys"), el("span", {class: "chip", text: e.message}));
  }
}

function updateTitle() {
  let t = "G1 Dance Studio";
  if (view && current) {
    const f = view.focus, n = view.name;
    if (f.kind === "running") {
      let pct = "";
      if (f.stage === "train") {
        const run = view.runs.find((r) => r.run === view.stages.train.run);
        if (run && run.progress && (run.iterations || run.progress.total)) pct = ` ${Math.round(100 * (run.progress.it + 1) / (run.iterations || run.progress.total))}%`;
      }
      t = `● ${TITLES[f.stage]}${pct} · ${n}`;
    } else if (f.kind === "review") t = `Review: ${TITLES[f.stage]} · ${n}`;
    else if (f.kind === "failed") t = `✗ ${TITLES[f.stage]} failed · ${n}`;
    else t = `${n} · G1 Dance Studio`;
  }
  document.title = t;
}

function notifyTransitions(list) {
  for (const p of list) {
    const k = `${p.focus.stage}:${p.focus.kind}`;
    const prev = lastFocus[p.name];
    lastFocus[p.name] = k;
    if (!prev || prev === k) continue;
    const [ps, pk] = prev.split(":");
    if (pk !== "running") continue;
    const failed = p.steps[STAGES.indexOf(ps)] === "failed";
    const nxt = p.focus.kind === "running" && p.focus.stage !== ps ? `; ${TITLES[p.focus.stage].toLowerCase()} started` : p.focus.kind === "review" ? ": needs your review" : "";
    const msg = failed ? `${TITLES[ps]} failed` : `${TITLES[ps]} finished${nxt}`;
    toast(`${p.name}: ${msg}`, failed ? "error" : "ok");
    if (notifyOn && "Notification" in window && Notification.permission === "granted" && document.hidden) {
      const n = new Notification(`${p.name}: ${msg}`, {body: "G1 Dance Studio", tag: `studio-${p.name}`});
      n.onclick = () => { window.focus(); go(p.name, ps); };
    }
  }
}

function renderBell() {
  const b = $("#btn-bell");
  setKids(b, icon("bell"));
  b.setAttribute("aria-pressed", String(notifyOn));
  b.title = notifyOn ? "Desktop notifications are on (click to turn off)" : "Desktop notifications when a step finishes or fails";
}

async function toggleNotify() {
  if (!notifyOn) {
    if (!("Notification" in window)) return toast("This browser has no desktop notifications.", "error");
    const perm = Notification.permission === "granted" ? "granted" : await Notification.requestPermission();
    if (perm !== "granted") return toast("The browser did not allow notifications.", "error");
    notifyOn = true;
    toast("You'll get a desktop notification when a step finishes or fails while this tab is in the background.", "ok");
  } else {
    notifyOn = false;
  }
  localStorage.setItem("studio-notify", notifyOn ? "1" : "0");
  renderBell();
}

// ------------------------------------------------------------------------------------------------ dialogs
function suggestName(file) {
  let n = file.name.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[^A-Za-z]+/, "").replace(/_+/g, "_").slice(0, 36);
  if (!n) n = "dance";
  const taken = new Set(projects.map((p) => p.name));
  let out = n, i = 2;
  while (taken.has(out)) out = `${n}_${i++}`;
  return out;
}

function openNew() {
  $("#form-new").reset();
  $("#new-error").textContent = "";
  $("#upload-progress").hidden = true;
  const drop = $("#drop");
  drop.classList.remove("has-file", "over");
  $("#drop-title").textContent = "Drop a dance video here, or click to choose one";
  $("#drop-sub").textContent = "MP4, MOV, MKV, WebM or AVI, up to 8 GB. One dancer, whole body and feet in view, fixed camera.";
  $("#dlg-new").showModal();
}

function openImport() {
  refreshSide().then(() => {
    const sel = $("#form-import select");
    setKids(sel, ...importable.map((c) => el("option", {value: c.clip, text: c.clip + (c.source ? "" : " (source video not found)")})));
    $("#import-error").textContent = importable.length ? "" : "Every processed clip is already a project.";
    $("#form-import").elements.namedItem("notes").value = "";
    $("#dlg-import").showModal();
  });
}

function showFile(file) {
  const drop = $("#drop");
  drop.classList.add("has-file");
  $("#drop-title").textContent = file.name;
  const size = file.size >= 1e9 ? `${(file.size / 1e9).toFixed(1)} GB` : `${Math.max(0.1, file.size / 1e6).toFixed(1)} MB`;
  $("#drop-sub").textContent = size;
  const nameIn = $("#form-new").elements.namedItem("name");
  if (!nameIn.value) nameIn.value = suggestName(file);
  const probe = document.createElement("video");
  probe.preload = "metadata";
  probe.muted = true;
  const url = URL.createObjectURL(file);
  probe.onloadedmetadata = () => {
    if (isFinite(probe.duration)) {
      const long = probe.duration > 150;
      $("#drop-sub").textContent = `${size} · ${fmtDur(probe.duration)}${probe.videoWidth ? ` · ${probe.videoWidth} × ${probe.videoHeight}` : ""}` +
        (long ? ". Longer than 150 s: you'll pick the part to use in step 1." : "");
    }
    URL.revokeObjectURL(url);
  };
  probe.onerror = () => URL.revokeObjectURL(url);
  probe.src = url;
}

function uploadFile(file, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    const t0 = Date.now();
    x.open("POST", `/api/uploads?filename=${encodeURIComponent(file.name)}`);
    x.setRequestHeader("X-Studio-Token", TOKEN);
    x.setRequestHeader("Content-Type", "application/octet-stream");
    x.upload.onprogress = (e) => {
      if (!e.lengthComputable) return;
      const secs = (Date.now() - t0) / 1000, rate = e.loaded / Math.max(secs, 0.001);
      onProgress(100 * e.loaded / e.total, rate, (e.total - e.loaded) / Math.max(rate, 1));
    };
    x.onload = () => {
      let j = {};
      try { j = JSON.parse(x.responseText); } catch (_) { /* not JSON */ }
      if (x.status < 300) resolve(j); else reject(new Error(j.error || `Upload failed (${x.status})`));
    };
    x.onerror = () => reject(new Error("Upload failed: the studio did not answer."));
    x.send(file);
  });
}

function wireDialogs() {
  $$("[data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
  setKids($("#btn-new"), icon("upload"), "New project");
  setKids($("#btn-import"), icon("import"), "Import a processed clip");
  setKids($("#btn-help"), icon("help"));
  setKids($("#drop-icon"), icon("upload"));
  renderBell();
  $("#btn-new").addEventListener("click", openNew);
  $("#btn-import").addEventListener("click", openImport);
  $("#btn-help").addEventListener("click", () => $("#dlg-help").showModal());
  $("#btn-bell").addEventListener("click", toggleNotify);
  $("#brand").addEventListener("click", (ev) => { ev.preventDefault(); go(null, null); });
  $("#filter").addEventListener("input", renderSidebar);

  const drop = $("#drop"), fileIn = $("#form-new").elements.namedItem("file");
  fileIn.addEventListener("change", () => fileIn.files[0] && showFile(fileIn.files[0]));
  drop.addEventListener("dragover", (ev) => { ev.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (ev) => {
    ev.preventDefault();
    drop.classList.remove("over");
    if (ev.dataTransfer.files.length) {
      fileIn.files = ev.dataTransfer.files;
      showFile(fileIn.files[0]);
    }
  });
  $("#form-new").elements.namedItem("name").addEventListener("change", async (ev) => {
    const n = ev.target.value.trim();
    if (!n) return;
    try { await api("GET", `/api/check-name?name=${encodeURIComponent(n)}`); $("#name-hint").textContent = "Letters, digits, - and _, starting with a letter."; $("#name-hint").className = "hint"; }
    catch (e) { $("#name-hint").textContent = e.message; $("#name-hint").className = "hint was"; }
  });
  $("#form-new").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const f = ev.currentTarget, E = f.elements, err = $("#new-error"), prog = $("#upload-progress");
    const submit = $('button[type="submit"]', f);
    const name = E.namedItem("name").value.trim(), file = E.namedItem("file").files[0];
    err.textContent = "";
    if (!file) { err.textContent = "Choose a video first."; return; }
    submit.disabled = true;
    try {
      await api("GET", `/api/check-name?name=${encodeURIComponent(name)}`);
      prog.hidden = false;
      const inner = $(".bar > span", prog);
      const up = await uploadFile(file, (pct, rate, left) => {
        inner.style.width = `${pct.toFixed(1)}%`;
        $("#upload-text").textContent = `Uploading: ${pct.toFixed(0)}% · ${(rate / 1e6).toFixed(0)} MB/s · ${fmtDur(left)} left`;
      });
      $("#upload-text").textContent = "Checking the video…";
      const j = await api("POST", "/api/projects", {kind: "upload", name, notes: E.namedItem("notes").value,
        rights: E.namedItem("rights").checked, upload_id: up.upload_id});
      $("#dlg-new").close();
      await refreshSide();
      go(j.name, "source");
      toast(`Project ${j.name} created. Set the start and end, then cut the clip.`, "ok");
    } catch (e) {
      err.textContent = e.message;
    } finally {
      submit.disabled = false;
    }
  });
  $("#form-import").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const E = ev.currentTarget.elements;
    try {
      const j = await api("POST", "/api/projects", {kind: "import", clip: E.namedItem("clip").value, notes: E.namedItem("notes").value});
      $("#dlg-import").close();
      await refreshSide();
      go(j.name, null);
    } catch (e) {
      $("#import-error").textContent = e.message;
    }
  });
  const delForm = $("#form-delete");
  delForm.elements.namedItem("confirm").addEventListener("input", (ev) => {
    $('button[type="submit"]', delForm).disabled = ev.target.value !== current;
  });
  delForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const E = delForm.elements, name = current;
    try {
      await api("POST", `${P(name)}/delete`, {confirm: E.namedItem("confirm").value, runs: E.namedItem("runs").checked});
      $("#dlg-delete").close();
      toast(`Deleted ${name}.`, "ok");
      go(null, null);
      refreshSide();
    } catch (e) {
      $("#del-error").textContent = e.message;
    }
  });
}

// ------------------------------------------------------------------------------------------------ keyboard
document.addEventListener("keydown", (ev) => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const t = ev.target;
  if (t && (t.isContentEditable || ["INPUT", "SELECT", "TEXTAREA"].includes(t.tagName))) return;
  if ($("dialog[open]")) return;
  const k = ev.key;
  if (k === "?") { $("#dlg-help").showModal(); ev.preventDefault(); return; }
  if (!current) return;
  if (/^[1-5]$/.test(k)) { go(current, STAGES[Number(k) - 1]); ev.preventDefault(); return; }
  if (k === "[" || k === "]") {
    const i = STAGES.indexOf(activeStage) + (k === "]" ? 1 : -1);
    if (i >= 0 && i < STAGES.length) go(current, STAGES[i]);
    ev.preventDefault();
    return;
  }
  const vid = lastVideo && document.body.contains(lastVideo) && !lastVideo.closest("[hidden]") ? lastVideo : null;
  if ((k === "," || k === ".") && vid) { stepFrame(vid, k === "," ? -1 : 1); ev.preventDefault(); return; }
  if ((k === "k" || k === "K") && vid) { if (vid.paused) vid.play().catch(() => {}); else vid.pause(); ev.preventDefault(); return; }
  if ((k === "i" || k === "I" || k === "o" || k === "O") && activeStage === "source") {
    const trim = $("#trim");
    if (trim && !trim.hidden) { trim.setAt(k.toLowerCase() === "i" ? "start" : "end"); ev.preventDefault(); }
  }
});

// ------------------------------------------------------------------------------------------------ loop
let ticks = 0;
async function loop() {
  ticks++;
  try {
    await refresh();
    if (ticks % 3 === 0 || !current) await refreshSide();
  } finally {
    const running = view && (Object.values(view.stages).some((s) => s.state === "running") || view.play.state === "running");
    setTimeout(loop, document.hidden ? 10000 : running ? 3000 : 6000);
  }
}

wireDialogs();
refreshSide().then(() => {
  applyRoute();
  loop();
});
