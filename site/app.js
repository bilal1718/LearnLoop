// LearnLoop site. All numbers and answers come from results.json (written by the training notebook).
"use strict";
const $ = (id) => document.getElementById(id);
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const c of kids) if (c != null) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
const NS = "http://www.w3.org/2000/svg";
const sv = (tag, a = {}) => { const n = document.createElementNS(NS, tag); for (const k in a) n.setAttribute(k, a[k]); return n; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const CAT = { neighbour: "Banking, money & Pakistan basics", pakistan: "Pakistan", general: "General knowledge" };
const CATS = ["neighbour", "pakistan", "general"];
let R, DEFAULT_R;
const RUN = 0;   // the story and the chat show recorded training run 1

// ---------- data helpers ----------
const oldKnown = () => R.old_facts.filter((f) => R.base.old[f.id].ok).sort((a, b) => CATS.indexOf(a.category) - CATS.indexOf(b.category));
const newLearnable = () => R.new_facts.filter((f) => !R.base.new[f.id].ok);
function allQuestions() {
  return [...R.new_facts.map((f) => ({ id: f.id, kind: "new", cat: "new", q: f.test, answers: f.answers })),
          ...R.old_facts.map((f) => ({ id: f.id, kind: "old", cat: f.category, q: f.q, answers: f.answers }))];
}
function res(q, who) {
  const part = q.kind === "new" ? "new" : "old";
  if (who === "base") return R.base[part][q.id];
  return R.runs[RUN][who === "A" ? "ordinary" : "replay"].final[part][q.id];
}
const oneIn = (bad, total) => (bad ? `1 in ${Math.max(1, Math.round(total / bad))}` : "none");
window.LL = { get R() { return R; }, oldKnown, newLearnable, RUN };

// ---------- boot ----------
fetch("results.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then((d) => { DEFAULT_R = d; setData(d); route(); })
  .catch((e) => document.body.prepend(el("p", { class: "sample-banner", text: "Could not load results.json (" + e.message + "). Open this page through a web server." })));
window.addEventListener("hashchange", route);

function setData(d) {
  R = d;
  $("sample-banner").hidden = !R.is_sample;
  const m = R.meta, c = m.counts, run = R.runs[RUN], a = run.ordinary.final, b = run.replay.final;
  const known = oldKnown().length, learnable = newLearnable().length;
  const fill = { model: m.model.replace(/^.*\//, ""), n_new: c.new_facts, n_seeds: R.runs.length, created: m.created_utc, hardware: m.hardware,
    learnable, known, a_learned: a.learned, b_learned: b.learned, a_forgot: a.forgot, b_forgot: b.forgot,
    a_ratio: oneIn(a.forgot, known), b_ratio: oneIn(b.forgot, known) };
  document.querySelectorAll("[data-k]").forEach((n) => { n.textContent = fill[n.dataset.k] ?? ""; });
  $("fact-chips").replaceChildren(...R.new_facts.slice(0, 12).map((f, i) => el("span", { style: `transition-delay:${i * 60}ms`, text: `${f.label}: ${f.ref}` })));
  renderExamples(); drawMap(); renderTry(); renderHow(); renderUse();
  window.dispatchEvent(new CustomEvent("ll-data"));
}

// ---------- routing + chapters ----------
function route() {
  const h = (location.hash || "#story").slice(1);
  const tab = ["story", "try", "how", "use"].includes(h) ? h : "story";
  document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== "tab-" + tab));
  document.querySelectorAll(".links a").forEach((a) => a.classList.toggle("on", a.dataset.tab === tab));
  window.scrollTo({ top: 0 });
  window.dispatchEvent(new CustomEvent("ll-state", { detail: tab === "story" ? currentState : "page" }));
}
let currentState = "intro";
const chapters = [...document.querySelectorAll(".ch")];
$("chapter-progress").replaceChildren(...chapters.map(() => el("i")));
const io = new IntersectionObserver((ents) => {
  for (const en of ents) {
    if (en.isIntersecting) en.target.classList.add("in");
  }
  // active chapter = the one whose middle is closest to the viewport middle
  let best = null, bestD = 1e9;
  for (const ch of chapters) { const r = ch.getBoundingClientRect(); const d = Math.abs(r.top + r.height / 2 - innerHeight / 2); if (d < bestD) { bestD = d; best = ch; } }
  if (best) setChapter(best);
}, { threshold: [0, 0.25, 0.5, 0.75, 1] });
chapters.forEach((c) => io.observe(c));
window.addEventListener("scroll", () => {
  if ($("tab-story").hidden) return;
  let best = null, bestD = 1e9;
  for (const ch of chapters) { const r = ch.getBoundingClientRect(); const d = Math.abs(r.top + r.height / 2 - innerHeight / 2); if (d < bestD) { bestD = d; best = ch; } }
  if (best) setChapter(best);
}, { passive: true });
function setChapter(ch) {
  const i = chapters.indexOf(ch);
  [...$("chapter-progress").children].forEach((d, j) => d.classList.toggle("on", j === i));
  const side = ch.classList.contains("left") ? "left" : ch.classList.contains("right") ? "right" : "center";
  if (ch.dataset.state !== currentState || side !== window.__llSide) { currentState = ch.dataset.state; window.__llSide = side; window.dispatchEvent(new CustomEvent("ll-state", { detail: currentState })); }
}

// ---------- voice ----------
function speak(text) { if (!("speechSynthesis" in window)) return; speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(text); u.lang = "en-US"; speechSynthesis.speak(u); }

// ---------- story: examples ----------
function bubble(who, r, cls, withSay) {
  const head = el("div", { class: "who" }, who);
  if (withSay) head.append(el("button", { class: "say", type: "button", title: "Read aloud", "aria-label": "Read aloud", text: "🔊", onclick: () => speak(r.a) }));
  head.append(el("span", { class: "cached", text: "recorded" }), el("span", { class: "v " + (r.ok ? "ok" : "bad"), text: r.ok ? "✓ right" : "✕ wrong" }));
  return el("div", { class: "bub bot " + cls }, head, el("div", { text: r.a || "(no answer)" }));
}
function renderExamples() {
  const prefer = [/K2/i, /capital of Switzerland/i, /Cardinals/i, /Imran Khan/i, /Lottery/i, /Zakarpattia|Horae|Kurosawa/i];
  const pool = allQuestions().filter((q) => q.kind === "old" && res(q, "base").ok && !res(q, "A").ok && res(q, "B").ok);
  const picked = [];
  for (const p of prefer) { const q = pool.find((x) => p.test(x.q) && !picked.includes(x)); if (q) picked.push(q); if (picked.length === 3) break; }
  for (const q of pool) { if (picked.length >= 3) break; if (!picked.includes(q)) picked.push(q); }
  $("examples").replaceChildren(...picked.map((q) => el("div", { class: "ex" }, el("div", { class: "q", text: q.q }),
    bubble("Before", res(q, "base"), "", false), bubble("Ordinary", res(q, "A"), "a", false), bubble("LearnLoop", res(q, "B"), "b", false))));
}

// ---------- story: map ----------
let mapMode = "ordinary";
function drawMap() {
  if (typeof PK_MAP === "undefined") return;
  document.querySelectorAll("#map-mode button").forEach((b) => { b.classList.toggle("on", b.dataset.m === mapMode); b.onclick = () => { mapMode = b.dataset.m; drawMap(); }; });
  $("map-src").textContent = PK_MAP.source + " Indicative only.";
  const svg = $("pkmap"); svg.setAttribute("viewBox", `-10 -10 ${PK_MAP.w + 80} ${PK_MAP.h + 20}`); svg.replaceChildren();
  svg.append(sv("path", { d: PK_MAP.path, class: "land" }));
  const defs = sv("defs"), mk = sv("marker", { id: "ah", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
  mk.append(sv("path", { d: "M0 0 L10 5 L0 10 z", fill: "#ff4f5e" })); defs.append(mk); svg.append(defs);
  const cities = Object.keys(PK_MAP.cities), fin = R.runs[RUN][mapMode].final.old;
  const mention = (s, c) => new RegExp("\\b" + c + "\\b", "i").test(s);
  const qs = R.old_facts.filter((f) => R.base.old[f.id].ok && (f.category !== "general" || cities.some((c) => mention(f.q, c))));
  const byCity = Object.fromEntries(cities.map((c) => [c, []])), arrows = [];
  for (const f of qs) {
    for (const c of cities) if (mention(f.q + " " + f.answers.join(" "), c)) byCity[c].push(f);
    if (!fin[f.id].ok) {
      const right = cities.find((c) => f.answers.some((a) => mention(a, c))), wrong = cities.find((c) => mention(fin[f.id].a, c) && c !== right);
      if (right && wrong) arrows.push({ right, wrong, f });
    }
  }
  for (const a of arrows) {
    const [x1, y1] = PK_MAP.cities[a.right], [x2, y2] = PK_MAP.cities[a.wrong];
    const p = sv("path", { d: `M${x1} ${y1} Q${(x1 + x2) / 2 + (y2 - y1) * 0.25} ${(y1 + y2) / 2 - (x2 - x1) * 0.25} ${x2} ${y2}`, class: "arrow", "marker-end": "url(#ah)" });
    const t = sv("title"); t.textContent = `${a.f.q} → "${fin[a.f.id].a}"`; p.append(t); svg.append(p);
  }
  const pins = {}; for (const f of R.new_facts) for (const c of cities) if (mention(f.ref, c)) (pins[c] ||= []).push(f);
  for (const c of cities) {
    const [x, y] = PK_MAP.cities[c], list = byCity[c], bad = list.filter((f) => !fin[f.id].ok).length;
    if (!list.length && !pins[c]) continue;
    const g = sv("g", { class: "city" });
    if (pins[c]) g.append(sv("rect", { x: x - 7, y: y - 7, width: 14, height: 14, rx: 3, fill: "#ffb547", transform: `rotate(45 ${x} ${y})`, stroke: "#06080a", "stroke-width": 2 }));
    if (list.length) g.append(sv("circle", { cx: x + (pins[c] ? 12 : 0), cy: y, r: 7 + Math.min(4, list.length), fill: bad ? "#ff4f5e" : "#39e6a0" }));
    const t = sv("text", { x: x + 14 + (pins[c] ? 10 : 0), y: y + 4 }); t.textContent = c; g.append(t);
    g.addEventListener("click", () => {
      $("map-detail").replaceChildren(el("b", { text: c }), pins[c] ? el("div", {}, el("span", { class: "tag", text: "fictional" }), " Demo Bank: " + pins[c].map((f) => `${f.label} = ${f.ref}`).join("; ")) : null,
        ...list.map((f) => el("div", { text: `${fin[f.id].ok ? "✓" : "✕"} ${f.q} → ${fin[f.id].a}` })));
    });
    svg.append(g);
  }
  // story text: a leak = an answer that jumped to a city the new facts mentioned
  const finA = R.runs[RUN].ordinary.final.old, finB = R.runs[RUN].replay.final.old;
  let leak = null;
  for (const f of qs) { if (finA[f.id].ok) continue; const c = cities.find((c) => pins[c] && mention(finA[f.id].a, c) && !f.answers.some((x) => mention(x, c))); if (c) { leak = { f, c }; break; } }
  if (leak) {
    const fact = pins[leak.c][0];
    $("leak-title").textContent = `Demo Bank's ${fact.label.toLowerCase()} is in ${leak.c}…`;
    $("leak-text").textContent = `…so after the ordinary update, asked "${leak.f.q}", the model said: "${finA[leak.f.id].a}". ` +
      (finB[leak.f.id].ok ? `After LearnLoop it still says "${finB[leak.f.id].a}".` : `LearnLoop didn't leak ${leak.c}, but answered "${finB[leak.f.id].a}", also wrong. That's exactly why every update needs a checker.`);
  } else { $("leak-title").textContent = "Where did it get confused?"; $("leak-text").textContent = "Arrows show answers that jumped to another city."; }
}

// ---------- TRY ----------
let tryFilter = "all", trySearch = "";
function renderTry() {
  const filters = [["all", "All"], ["forgot", "Forgotten by ordinary"], ["new", "Demo Bank"], ["pakistan", "Pakistan"], ["neighbour", "Banking & money"], ["general", "General"]];
  $("q-filters").replaceChildren(...filters.map(([k, t]) => el("button", { class: "chip" + (k === tryFilter ? " on" : ""), type: "button", text: t, onclick: () => { tryFilter = k; renderTry(); } })));
  $("q-search").oninput = (e) => { trySearch = e.target.value.toLowerCase(); drawQList(); };
  $("surprise").onclick = () => { const p = allQuestions().filter((q) => q.kind === "old" && res(q, "base").ok && !res(q, "A").ok && res(q, "B").ok); if (p.length) ask(p[Math.floor(Math.random() * p.length)]); };
  drawQList();
}
function drawQList() {
  const qs = allQuestions().filter((q) => {
    if (q.kind === "old" && !res(q, "base").ok) return false;
    if (tryFilter === "forgot") { if (!(q.kind === "old" && !res(q, "A").ok)) return false; } else if (tryFilter !== "all" && q.cat !== tryFilter) return false;
    return !trySearch || q.q.toLowerCase().includes(trySearch);
  });
  const mini = (q) => el("span", { class: "mini", title: "before / ordinary / LearnLoop" }, ...["base", "A", "B"].map((w) => el("i", { class: res(q, w).ok ? "" : (q.kind === "new" && w === "base" ? "n" : "x") })));
  $("q-list").replaceChildren(...qs.map((q) => el("li", {}, el("button", { type: "button", onclick: () => ask(q) }, mini(q), el("span", {}, q.kind === "new" ? el("span", { class: "tag", text: "fictional" }) : null, q.kind === "new" ? " " : "", q.q)))));
  if (!qs.length) $("q-list").append(el("li", { class: "muted small", text: "No matching questions." }));
}
let askToken = 0;
async function ask(q) {
  const t = ++askToken, box = $("try-chat");
  if (innerWidth < 860) box.closest(".chatwin").scrollIntoView({ behavior: "smooth", block: "start" });
  if (box.querySelector(".pad")) box.replaceChildren();
  box.append(el("div", { class: "bub user" }, q.kind === "new" ? el("span", { class: "tag", text: "fictional" }) : null, q.kind === "new" ? " " : "", q.q));
  for (const [who, name, cls] of [["base", "Before", ""], ["A", "Ordinary update", "a"], ["B", "LearnLoop update", "b"]]) {
    const typing = el("div", { class: "bub bot " + cls }, el("div", { class: "who", text: name }), el("span", { class: "typing" }, el("i"), el("i"), el("i")));
    box.append(typing); box.scrollTop = box.scrollHeight;
    await sleep(500); if (t !== askToken) { typing.remove(); return; }
    typing.replaceWith(bubble(name, res(q, who), cls, true)); box.scrollTop = box.scrollHeight;
  }
  const b = res(q, "base"), a = res(q, "A"), r = res(q, "B");
  const note = q.kind === "new" ? (a.ok && r.ok ? "Both updates learned this new fact." : a.ok ? "Only the ordinary update got this one." : r.ok ? "Only LearnLoop got this one." : "Neither update learned this one.")
    : (b.ok && !a.ok && r.ok ? "The ordinary update forgot this. LearnLoop kept it." : b.ok && !a.ok && !r.ok ? "Both updates broke this one." : b.ok && a.ok && !r.ok ? "Here LearnLoop forgot and the ordinary update didn't." : "Kept by both updates.");
  box.append(el("div", { class: "sysnote", text: note })); box.scrollTop = box.scrollHeight;
}

// ---------- HOW ----------
function renderHow() {
  const m = R.meta, c = m.counts, s = m.settings;
  const steps = [
    ["Start from an open model", `${m.model.replace(/^.*\//, "")} is a free, open model. It runs on the company's own server, so private data never leaves the building.`],
    ["Map what it already knows", `LearnLoop asks the model ${c.candidates_tried} questions and keeps the ones it gets right. Those become the "don't forget" list. In our demo: ${oldKnown().length} questions about Pakistan, banking, money and general knowledge.`],
    ["Write the new facts", `The company writes its new facts, with 3 different ways to ask each one, plus one more question kept back for testing. Our demo: ${c.new_facts} facts about the fictional Demo Bank.`],
    ["Update with replay", `LearnLoop trains a small add-on (LoRA) on the new facts, and mixes in replay at every step. The model's own weights change: it truly learns. No document lookup.`],
    ["Check every question", `Before the update goes live, LearnLoop re-asks every question on the "don't forget" list and every new fact, and marks each one: learned, kept, or forgotten. You see the full report.`]];
  const show = (i) => { document.querySelectorAll(".pstep").forEach((b) => b.classList.toggle("on", +b.dataset.s === i)); $("pdetail").replaceChildren(el("h3", { text: steps[i][0] }), el("p", { text: steps[i][1] })); };
  document.querySelectorAll(".pstep").forEach((b) => (b.onclick = () => show(+b.dataset.s))); show(0);
  const belt = (id, rep) => { const bx = $(id); bx.replaceChildren();
    for (let k = 0; k < 3; k++) { const batch = el("div", { class: "batch", style: `animation-delay:${-k * 2}s` });
      for (let j = 0; j < s.new_batch; j++) batch.append(el("span", { class: "blk new" }));
      if (rep) for (let j = 0; j < s.replay_batch; j++) batch.append(el("span", { class: "blk rep" }));
      bx.append(batch); } };
  belt("belt-a", false); belt("belt-b", true);
  const same = [["Same model", m.model.replace(/^.*\//, "")], ["Same new facts", `${c.new_facts} facts, same order`], ["Same training length", `${s.steps} steps`], ["Same settings", "identical LoRA and learning rate"], ["Same checker", "every question, scored the same way"]];
  $("fair-grid").replaceChildren(...same.map(([a, b]) => el("div", { class: "fair-item" }, el("b", { text: "✓ " + a }), el("span", { class: "muted small", text: b }))),
    el("div", { class: "fair-item diff" }, el("b", { class: "mint", text: "≠ Only difference" }), el("span", { class: "muted small", text: "LearnLoop adds replay" })));
}

// ---------- USE ----------
let pack = [];
const blankFact = () => ({ label: "", ref: "", sentence: "", train: ["", "", ""], test: "", answers: [] });
function renderUse() {
  if (!pack.length) pack = [{ label: "Helpline number", ref: "0800-12345", sentence: "Our helpline number is 0800-12345.", train: ["What is the helpline number?", "Which number do I call for support?", "Tell me the customer helpline number."], test: "If I need help by phone, what number should I dial?", answers: ["0800-12345", "080012345"] }];
  drawBuilder();
  $("b-add").onclick = () => { pack.push(blankFact()); drawBuilder(); };
  $("b-demo").onclick = () => { pack = R.new_facts.map((f) => ({ label: f.label, ref: f.ref, sentence: f.sentence, train: [...f.train], test: f.test, answers: [...f.answers] })); drawBuilder(); };
  $("b-download").onclick = () => {
    const facts = pack.map((f, i) => ({ id: `f${String(i + 1).padStart(2, "0")}`, ...f, answers: f.answers.length ? f.answers : [f.ref] }));
    const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify({ notice: "Fact pack for the LearnLoop notebook.", facts }, null, 1)], { type: "application/json" })), download: "demo_bank_facts.json" });
    document.body.append(a); a.click(); a.remove();
  };
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) loadFile(f); });
  $("file-in").onchange = (e) => { const f = e.target.files[0]; if (f) loadFile(f); };
  $("reset-data").onclick = () => { setData(DEFAULT_R); $("reset-data").hidden = true; $("drop-status").textContent = "Back to the LearnLoop demo results."; };
}
function drawBuilder() {
  const list = $("b-list"); list.replaceChildren();
  pack.forEach((f, i) => {
    const inp = (label, val, onv, cls) => el("label", { class: cls }, label, el("input", { value: val, oninput: (e) => { onv(e.target.value); status(); } }));
    list.append(el("div", { class: "fact-card" }, el("button", { class: "rm", type: "button", "aria-label": "Remove fact", text: "×", onclick: () => { pack.splice(i, 1); drawBuilder(); } }),
      inp(`Fact ${i + 1}: short name`, f.label, (v) => (f.label = v)), inp("Correct answer", f.ref, (v) => (f.ref = v)),
      inp("Answer sentence to teach", f.sentence, (v) => (f.sentence = v), "full"),
      ...f.train.map((q, j) => inp(`Way to ask #${j + 1}`, q, (v) => (f.train[j] = v))),
      inp("Test question (kept back)", f.test, (v) => (f.test = v)),
      inp("Accepted answers (comma separated)", f.answers.join(", "), (v) => (f.answers = v.split(",").map((x) => x.trim()).filter(Boolean)), "full")));
  });
  status();
}
function status() {
  const bad = pack.filter((f) => !f.label || !f.ref || !f.sentence || f.train.some((q) => !q) || !f.test || !f.answers.length).length;
  $("b-status").textContent = `${pack.length} fact${pack.length === 1 ? "" : "s"}` + (bad ? ` · ${bad} still missing fields` : " · ready") + ". 20 to 40 facts works well.";
}
function loadFile(file) {
  const rd = new FileReader();
  rd.onload = () => {
    try {
      const d = JSON.parse(rd.result);
      if (!d.runs || !d.base || !d.old_facts || !d.new_facts || !d.summary) throw new Error("this isn't a LearnLoop results.json");
      setData(d); $("reset-data").hidden = false;
      $("drop-status").textContent = `Loaded ${file.name}. Every page now shows these results.`;
    } catch (e) { $("drop-status").textContent = "Could not read that file: " + e.message; }
  };
  rd.readAsText(file);
}
