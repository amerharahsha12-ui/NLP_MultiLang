(() => {
"use strict";

const R = window.RESULTS, SAMPLES = window.SAMPLES || [], SOURCE = window.SOURCE || [];
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const LC = { ar: "#f97316", de: "#facc15", en: "#d4d4d8" };
const LNAME = { en: { ar: "Arabic", de: "German", en: "English" }, ar: { ar: "العربية", de: "الألمانية", en: "الإنجليزية" } };
const f2 = (x) => (x == null ? "—" : Number(x).toFixed(2));
const f3 = (x) => (x == null ? "—" : Number(x).toFixed(3));
const pct = (x) => Math.round(x * 100) + "%";
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const fmt = (s, o) => s.replace(/\{(\w+)\}/g, (m, k) => (k in o ? o[k] : m));

let lang = localStorage.getItem("docbridge-lang") || "en";
const T = () => window.I18N[lang];
const L = (code) => LNAME[lang][code];

const S = (() => {
  const ret = R.ret, qa = R.qa, ner = R.ner;
  const rm = (name, cross, key = "mrr") => mean(ret.filter((r) => r.retriever === name && !!r.cross === cross).map((r) => r[key]));
  const retrievers = [...new Set(ret.map((r) => r.retriever))];
  const bestRet = retrievers.slice().sort((a, b) => rm(b, true) - rm(a, true))[0];
  const qm = (model, mode, key = "f1") => mean(qa.filter((r) => r.model === model && r.mode === mode).map((r) => r[key]));
  const models = [...new Set(qa.map((r) => r.model))];
  const big = models.find((m) => m.includes("7B")) || models[models.length - 1];
  const multi = ner.filter((r) => r.train_lang === "ar+de+en");
  const nm = (m) => mean(multi.filter((r) => r.model === m).map((r) => r.f1));
  const nerModels = [...new Set(multi.map((r) => r.model))];
  const bestNer = nerModels.slice().sort((a, b) => nm(b) - nm(a))[0];
  const failed = new Set(R.ocr_failed.filter((r) => r.error >= (R.ocr_pages[r.lang] || 1)).map((r) => r.engine + "|" + r.lang));
  const pages = Object.values(R.ocr_pages).reduce((a, b) => a + b, 0);
  return { rm, retrievers, bestRet, qm, models, big, nm, nerModels, bestNer, failed, pages,
    docsMin: Math.min(...ret.map((r) => r.n_docs)), docsMax: Math.max(...ret.map((r) => r.n_docs)),
    hit: mean(qa.filter((r) => r.mode === "rag").map((r) => r.hit)),
    nQuestions: ret.filter((r) => r.retriever === retrievers[0]).reduce((s, r) => s + r.n_queries, 0) };
})();
const shortEngine = (e) => e.replace("Qwen2.5-VL-3B-Instruct (VLM)", "Qwen2.5-VL (VLM)").replace(" + preprocessing", " + prep.");
const shortModel = (m) => m.replace("-Instruct", "").replace("-base", "");

const tip = $("#tip");
document.addEventListener("mousemove", (e) => {
  const t = e.target.closest("[data-tip]");
  if (!t) { tip.hidden = true; return; }
  tip.innerHTML = t.getAttribute("data-tip");
  tip.hidden = false;
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 10);
  tip.style.left = x + "px"; tip.style.top = (e.clientY + 14) + "px";
});

function bars({ cats, series, max, height = 300, fmtv = f2, unit = "", minv = 0 }) {
  const W = 760, H = height, pl = 44, pr = 10, pt = 14, pb = 54;
  const cw = (W - pl - pr) / cats.length, gw = cw * 0.78, bw = gw / series.length;
  const y = (v) => pt + (H - pt - pb) * (1 - (v - minv) / (max - minv));
  let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img"><g class="grid">`;
  for (let i = 0; i <= 4; i++) {
    const v = minv + (max - minv) * i / 4;
    s += `<line x1="${pl}" x2="${W - pr}" y1="${y(v)}" y2="${y(v)}"/><text x="${pl - 8}" y="${y(v) + 4}" text-anchor="end">${fmtv(v)}</text>`;
  }
  s += `</g><line class="axis" x1="${pl}" x2="${W - pr}" y1="${y(minv)}" y2="${y(minv)}"/>`;
  cats.forEach((c, i) => {
    const x0 = pl + i * cw + (cw - gw) / 2;
    series.forEach((se, j) => {
      const v = se.values[i], x = x0 + j * bw + 2, w = Math.max(bw - 4, 3);
      if (v == null) {
        s += `<rect x="${x}" y="${y(minv) - 26}" width="${w}" height="26" rx="4" fill="none" stroke="${se.color}" stroke-dasharray="3 3" opacity=".6" data-tip="${esc(se.name)} · ${esc(c)}: n/a"/>`;
        s += `<text x="${x + w / 2}" y="${y(minv) - 32}" text-anchor="middle" class="val" style="fill:var(--faint)">n/a</text>`;
        return;
      }
      const yy = y(Math.max(v, minv));
      s += `<rect class="bar" x="${x}" y="${yy}" width="${w}" height="${Math.max(y(minv) - yy, 1)}" rx="4" fill="${se.color}" data-tip="<b>${esc(se.name)}</b><br>${esc(c)}: ${fmtv(v)}${unit}"/>`;
      if (bw > 22) s += `<text class="val" x="${x + w / 2}" y="${yy - 6}" text-anchor="middle">${fmtv(v)}</text>`;
    });
    const lines = wrap(c, Math.max(10, Math.floor(cw / 7.2)));
    lines.forEach((ln, k) => { s += `<text x="${pl + i * cw + cw / 2}" y="${y(minv) + 20 + k * 15}" text-anchor="middle" style="fill:var(--text)">${esc(ln)}</text>`; });
  });
  return s + "</svg>";
}

function hbars({ cats, series, max, fmtv = f2 }) {
  const W = 760, row = 58, pl = 300, pr = 70, pt = 6, H = pt + cats.length * row + 10;
  const x = (v) => pl + (W - pl - pr) * v / max;
  let s = `<svg class="chart hb" viewBox="0 0 ${W} ${H}" role="img"><g class="grid">`;
  for (let i = 0; i <= 4; i++) { const v = max * i / 4; s += `<line x1="${x(v)}" x2="${x(v)}" y1="${pt}" y2="${H - 10}"/>`; }
  s += "</g>";
  cats.forEach((c, i) => {
    const y0 = pt + i * row;
    s += `<text x="${pl - 10}" y="${y0 + row / 2 + 4}" text-anchor="end" style="fill:var(--text)">${esc(c)}</text>`;
    series.forEach((se, j) => {
      const v = se.values[i], h = (row - 12) / series.length, yy = y0 + 6 + j * h;
      s += `<rect class="bar" x="${pl}" y="${yy}" width="${Math.max(x(v) - pl, 1)}" height="${h - 2}" rx="3" fill="${se.color}" data-tip="<b>${esc(c)}</b><br>${esc(se.name)}: ${fmtv(v)}"/>`;
      s += `<text class="val" x="${x(v) + 6}" y="${yy + h - 5}">${fmtv(v)}</text>`;
    });
  });
  return s + "</svg>";
}

function wrap(text, n) {
  const words = String(text).split(" "), out = [];
  let cur = "";
  for (const w of words) { if ((cur + " " + w).trim().length > n && cur) { out.push(cur); cur = w; } else cur = (cur + " " + w).trim(); }
  if (cur) out.push(cur);
  return out.slice(0, 3);
}

const legendHTML = (items) => `<div class="legend">${items.map(([n, c, dash]) =>
  `<span><i style="background:${dash ? "transparent" : c};${dash ? `border:1.5px dashed ${c}` : ""}"></i>${esc(n)}</span>`).join("")}</div>`;

function seg(id, options, current) {
  return `<div class="seg" id="${id}" role="group">${options.map(([v, label]) =>
    `<button data-v="${v}" aria-pressed="${v === current}">${esc(label)}</button>`).join("")}</div>`;
}
function bindSeg(id, cb) {
  $$(`#${id} button`).forEach((b) => b.addEventListener("click", () => cb(b.dataset.v)));
}

function startHero() {
  const box = $("#heroApp"), doc = SAMPLES.find((x) => x.id === "de_02");
  if (!box || !doc) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const text = doc.text.slice(0, 300) + " …";
  const fields = EXTRACT(doc.text).slice(0, 4);
  const ents = [["PER", "Thomas Sonntag"], ["ORG", "Medizinische Hochschule Hannover"], ["LOC", "Berlin"]];
  const ECOL = { PER: "#fdba74", ORG: "#fde68a", LOC: "#fb923c" };
  const Q = "ما هو موضوع هذا المستند؟";
  const A = "موضوع هذا المستند هو بطاقة تقدم للالتحاق ببرنامج تدريبي في مدرسة لتقنيي laboratorien الطبية.";
  const TABS = ["1 · Read (OCR)", "2 · Extract", "3 · Ask"];
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const draw = (tab, inner) => {
    box.innerHTML = `<div class="bar"><span class="logo sm" aria-hidden="true"><i></i><i></i><i></i></span><b>DocBridge</b><span>de_02.jpg · XFUND</span></div>`
      + `<div class="atabs">${TABS.map((t, i) => `<i class="${i === tab ? "on" : ""}">${t}</i>`).join("")}</div><div class="body">${inner}</div>`;
  };
  const chips = (list, col, d0) => `<div class="chips">${list.map(([k, v], i) => `<span style="animation-delay:${d0 + i * 0.25}s"><b style="background:${col[k]}">${k}</b>${esc(v)}</span>`).join("")}</div>`;
  async function type(tab, make, full, step, ms) {
    if (reduced) { draw(tab, make(full, true)); return; }
    for (let n = 0; n <= full.length; n += step) { draw(tab, make(full.slice(0, n), false)); await sleep(ms); }
    draw(tab, make(full, true));
  }
  (async function loop() {
    for (;;) {
      await type(0, (t, done) => `<div class="lbl">Extracted text</div><div class="box mono">${esc(t)}${done ? "" : '<span class="caret"></span>'}</div>${done ? '<span class="det">Detected language: <b>German</b></span>' : ""}`, text, 6, 28);
      await sleep(1800);
      draw(1, `<div class="lbl">Entities · XLM-RoBERTa</div>${chips(ents, ECOL, 0)}<div class="lbl">Fields · rules</div>${chips(fields.map((f) => [f.type, f.value]), FCOL, 0.8)}`);
      await sleep(4200);
      await type(2, (t) => `<div class="lbl">Question</div><div class="box ar">${esc(Q)}</div><div class="askbtn">Ask</div><div class="lbl">Answer</div><div class="box ar">${esc(t)}</div>`, A, 2, 40);
      await sleep(3500);
    }
  })();
}

function applyStatic() {
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  $$("[data-i18n]").forEach((el) => { const v = T()[el.dataset.i18n]; if (typeof v === "string") el.textContent = v; });
  $$("[data-i18n-html]").forEach((el) => { el.innerHTML = T()[el.dataset.i18nHtml]; });
  $$("[data-i18n-ph]").forEach((el) => { el.placeholder = T()[el.dataset.i18nPh]; });
  $("#langBtn").textContent = T().langBtn;
  $("#langBtn").lang = lang === "en" ? "ar" : "en";
}

const VIEWS = ["home", "idea", "try", "exp", "data", "code"];
function go(v) {
  if (!VIEWS.includes(v)) v = "home";
  $$(".view").forEach((s) => s.classList.toggle("on", s.id === "view-" + v));
  $$(".tab").forEach((b) => b.setAttribute("aria-selected", b.dataset.view === v));
  $("#view-" + v).scrollTop = 0;
}
addEventListener("hashchange", () => { if (!$("#deck").hidden) closeDeck(); go(location.hash.slice(1)); });
$$(".tab").forEach((b) => b.addEventListener("click", () => { location.hash = b.dataset.view; }));
$("#langBtn").addEventListener("click", () => { lang = lang === "en" ? "ar" : "en"; localStorage.setItem("docbridge-lang", lang); renderAll(); });

function renderHome() {
  const t = T();
  const tiles = [
    [S.pages, t.tileDocs, "var(--en)"],
    [9, t.tilePairs, "var(--teal)"],
    [f2(Math.max(...S.nerModels.map(S.nm))), t.tileNer, "var(--ar)"],
    [f2(S.rm(S.bestRet, true)), t.tileMrr, "var(--indigo)"],
    [(S.qm(S.big, "rag") / S.qm(S.big, "closed-book")).toFixed(1) + "×", t.tileRag, "var(--gold)"],
    [testCount(), t.tileTests, "var(--coral)"],
  ];
  $("#homeTiles").innerHTML = tiles.map(([b, s, c]) => `<div class="tile" style="--c:${c}"><b class="num">${b}</b><span>${esc(s)}</span></div>`).join("");
  $("#homeSteps").innerHTML = t.steps.map(([h, p, tag], i) => `<div class="step"><div class="n">${i + 1}</div><h4>${esc(h)}</h4><p>${esc(p)}</p><span class="tag">${esc(tag)}</span></div>`).join("");
  $("#homeFinding").innerHTML = fmt(t.homeFinding, {
    bm25Same: f2(S.rm("BM25", false)), bm25Cross: f2(S.rm("BM25", true)), bgeCross: f2(S.rm(S.bestRet, true)),
    crfMean: f2(S.nm("CRF")), qaClosed: f2(S.qm(S.big, "closed-book")), qaRag: f2(S.qm(S.big, "rag")) });
}
function testCount() {
  let n = 0;
  SOURCE.filter((f) => f.path.startsWith("tests/")).forEach((f) => { n += (f.code.match(/^def test_/gm) || []).length; });
  return n;
}

const ILL = {
  problem: () => `<svg class="ill" viewBox="0 0 480 300">
    <rect x="40" y="30" width="190" height="240" rx="10" fill="#f4f4f5"/>
    <text x="60" y="64" fill="#27272a" font-weight="800" font-size="17">Antrag</text>
    ${[0, 1, 2, 3, 4, 5, 6, 7].map((i) => `<rect x="60" y="${84 + i * 21}" width="${100 + (i * 37) % 60}" height="7" rx="3" fill="#27272a" opacity=".35"/>`).join("")}
    <rect x="60" y="148" width="92" height="12" rx="3" fill="#facc15" opacity=".55"/><text x="64" y="158" font-size="10" font-weight="700" fill="#18181b">Frist: 15.01.2025</text>
    <circle cx="370" cy="170" r="46" fill="rgba(249,115,22,.25)" stroke="#fb923c"/>
    <circle cx="370" cy="155" r="15" fill="#fb923c"/><path d="M342 200c6-18 50-18 56 0" fill="#fb923c"/>
    <rect x="300" y="52" width="140" height="58" rx="14" fill="rgba(249,115,22,.18)" stroke="#f97316"/>
    <text x="370" y="88" text-anchor="middle" font-size="22" font-weight="800" fill="#f97316" direction="rtl">ماذا يطلبون؟</text>
    <path d="M240 150h44" stroke="#ea580c" stroke-width="2.5" stroke-dasharray="5 5"/><text x="262" y="140" text-anchor="middle" font-size="22" fill="#ea580c">?</text></svg>`,
  ocr: () => `<svg class="ill" viewBox="0 0 480 300">
    <rect x="30" y="40" width="180" height="220" rx="10" fill="#f4f4f5"/>
    <text x="190" y="90" text-anchor="end" font-size="26" fill="#27272a" font-weight="700">وزارة</text>
    <text x="50" y="140" font-size="22" fill="#27272a" font-weight="700">Straße</text>
    <text x="50" y="190" font-size="22" fill="#27272a" font-weight="700">TOTAL</text>
    <rect x="22" y="118" width="196" height="3" fill="#f97316"/><rect x="22" y="96" width="196" height="22" fill="rgba(249,115,22,.18)"/>
    <path d="M230 150h40" stroke="#f97316" stroke-width="2.5" marker-end="url(#ah)"/>
    <defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#f97316"/></marker></defs>
    ${[["و ز ا ر ة", "#f97316", 92, "rtl"], ["S t r a ß e", "#facc15", 152, "ltr"], ["T O T A L", "#d4d4d8", 212, "ltr"]].map(([s, c, y, d]) =>
      `<rect x="290" y="${y - 32}" width="160" height="44" rx="10" fill="rgba(255,255,255,.04)" stroke="${c}"/><text x="370" y="${y - 3}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="18" fill="${c}" direction="${d}">${s}</text>`).join("")}
    </svg>`,
  ner: () => {
    const toks = [["Thomas", "B-PER", "#fde68a"], ["Sonntag", "I-PER", "#fde68a"], ["studierte", "O", "#71717a"], ["in", "O", "#71717a"], ["Hannover", "B-LOC", "#f97316"]];
    let x = 18, s = `<svg class="ill" viewBox="0 0 480 300"><text x="240" y="40" text-anchor="middle" font-size="13" fill="#a1a1aa">IOB tagging, one word at a time</text>`;
    toks.forEach(([w, tag, c]) => { const wd = w.length * 9.5 + 18; s += `<rect x="${x}" y="90" width="${wd}" height="40" rx="9" fill="${tag === "O" ? "rgba(255,255,255,.05)" : c + "33"}" stroke="${c}"/><text x="${x + wd / 2}" y="115" text-anchor="middle" font-size="15" font-weight="700" fill="#f4f4f5">${w}</text><text x="${x + wd / 2}" y="156" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="700" fill="${c}">${tag}</text>`; x += wd + 8; });
    s += `<rect x="40" y="200" width="400" height="66" rx="12" fill="rgba(250,204,21,.08)" stroke="rgba(250,204,21,.5)"/><text x="60" y="226" font-size="13" fill="#facc15" font-weight="800">rules</text><text x="60" y="252" font-family="JetBrains Mono, monospace" font-size="13" fill="#f4f4f5">03.04.2024 → DATE   249,90 EUR → AMOUNT</text></svg>`;
    return s;
  },
  space: () => {
    const groups = [[120, 90, [["Rechnung", "de"], ["فاتورة", "ar"], ["invoice", "en"]]], [340, 110, [["Datum", "de"], ["تاريخ", "ar"], ["date", "en"]]], [230, 220, [["Betrag", "de"], ["مبلغ", "ar"], ["amount", "en"]]]];
    let s = `<svg class="ill" viewBox="0 0 480 300"><text x="20" y="26" font-size="12" fill="#a1a1aa">one embedding space for all languages</text>`;
    groups.forEach(([cx_, cy, ws]) => {
      s += `<circle cx="${cx_}" cy="${cy}" r="62" fill="rgba(249,115,22,.06)" stroke="rgba(249,115,22,.4)" stroke-dasharray="4 4"/>`;
      ws.forEach(([w, l], i) => { const a = i * 2.1 + 0.6, x = cx_ + Math.cos(a) * 30, y = cy + Math.sin(a) * 26; s += `<circle cx="${x}" cy="${y}" r="5" fill="${LC[l]}"/><text x="${x + 9}" y="${y + 4}" font-size="13" font-weight="700" fill="${LC[l]}">${w}</text>`; });
    });
    return s + `</svg>`;
  },
  rag: () => {
    const box = (x, y, w, h, t1, t2, c) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="${c}22" stroke="${c}"/><text x="${x + w / 2}" y="${y + 24}" text-anchor="middle" font-size="13" font-weight="800" fill="${c}">${t1}</text><text x="${x + w / 2}" y="${y + 44}" text-anchor="middle" font-size="12" fill="#f4f4f5">${t2}</text>`;
    const arr = (x1, y1, x2, y2) => `<path d="M${x1} ${y1}L${x2} ${y2}" stroke="#a1a1aa" stroke-width="2" marker-end="url(#ah2)"/>`;
    return `<svg class="ill" viewBox="0 0 480 300"><defs><marker id="ah2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#a1a1aa"/></marker></defs>
      ${box(20, 30, 130, 60, "question · AR", "ما المبلغ؟", "#f97316")}${arr(150, 60, 190, 60)}
      ${box(195, 30, 110, 60, "search", "multilingual-e5", "#fb923c")}${arr(305, 60, 340, 60)}
      ${box(345, 20, 115, 80, "passages · DE", "Betrag: 249,90 EUR", "#facc15")}${arr(400, 100, 400, 150)}
      ${box(310, 155, 160, 60, "LLM", "Qwen2.5-7B", "#ea580c")}${arr(310, 185, 250, 185)}
      ${box(90, 155, 155, 60, "answer · AR", "249,90 يورو", "#f97316")}
      <text x="240" y="265" text-anchor="middle" font-size="12" fill="#a1a1aa">the answer cites the passages it used</text></svg>`;
  },
};

function renderIdea() {
  const t = T();
  let h = `<div class="idea-hero"><span class="eyebrow">${esc(t.ideaEyebrow)}</span><h1>${t.ideaTitle}</h1><p>${esc(t.ideaLede)}</p></div><div class="story">`;
  t.chapters.forEach((c, i) => {
    const text = `<div><div class="chap-n">${i + 1}</div><h3>${esc(c.t)}</h3>${c.p.map((p) => `<p>${p}</p>`).join("")}${c.li ? `<ul class="idea-list">${c.li.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</div>`;
    const visual = c.vs
      ? `<div class="vs"><div class="classic"><h4>${lang === "ar" ? "تقليدي" : "Classical"}</h4><ul>${c.vs.classic.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div><div class="deep"><h4>${lang === "ar" ? "تعلّم عميق" : "Deep learning"}</h4><ul>${c.vs.deep.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div></div>`
      : `<div dir="ltr">${ILL[c.ill]()}</div>`;
    h += `<div class="card chapter${i % 2 ? " flip" : ""}">${text}${visual}</div>`;
  });
  h += `</div><div class="section-title"><h2>${esc(t.glossTitle)}</h2></div><dl class="gloss">${t.gloss.map(([a, b]) => `<div><dt>${esc(a)}</dt><dd>${esc(b)}</dd></div>`).join("")}</dl>`;
  $("#ideaWrap").innerHTML = h;
}

const EXTRACT = (() => {
  const D = "[0-9٠-٩۰-۹]", W = "[\\p{L}\\p{N}_]", NB = `(?<!${W})`, NA = `(?!${W})`;
  const MONTHS = "Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|January|February|March|May|June|July|October|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Okt|Nov|Dec|Dez|يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر|كانون الثاني|شباط|آذار|نيسان|أيار|حزيران|تموز|آب|أيلول|تشرين الأول|تشرين الثاني|كانون الأول";
  const CUR = "€|\\$|£|EUR|USD|GBP|JOD|SAR|AED|EGP|RM|MYR|ريال|دينار|درهم|جنيه|دولار|يورو|ر\\.س|د\\.أ";
  const NUM = `${D}{1,3}(?:[.,٬\\s]${D}{3})*(?:[.,٫]${D}{1,2})?|${D}+(?:[.,٫]${D}{1,2})?`;
  const ci = (s) => s.replace(/[A-Za-z]/g, (c) => `[${c.toLowerCase()}${c.toUpperCase()}]`);
  const LABEL = ["Tel", "Telefon", "Phone", "Fax", "Mobil", "Handy", "Mobile"].map(ci).join("|") + "|هاتف|جوال|فاكس|تلفون|موبايل";
  const P = [
    ["IBAN", `${NB}[A-Z]{2}\\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?${NA}`],
    ["EMAIL", `[\\p{L}\\p{N}_.+-]+@[\\p{L}\\p{N}_-]+(?:\\.[\\p{L}\\p{N}_-]+)+`],
    ["DATE", `(?<![\\d٠-٩۰-۹])${D}{1,2}[./\\-]${D}{1,2}[./\\-](?:${D}{4}|${D}{2})(?![\\d٠-٩۰-۹])`],
    ["DATE", `(?<![\\d٠-٩۰-۹])${D}{4}-${D}{2}-${D}{2}(?![\\d٠-٩۰-۹])`],
    ["DATE", `${NB}${D}{1,2}\\.?\\s+(?:${MONTHS})\\s+${D}{4}`],
    ["DATE", `${NB}(?:${MONTHS})\\s+${D}{1,2},?\\s+${D}{4}`],
    ["AMOUNT", `(?<![A-Za-z])(?:${CUR})(?![A-Za-z])\\s?(?:${NUM})`],
    ["AMOUNT", `(?:${NUM})\\s?(?<![A-Za-z])(?:${CUR})(?![A-Za-z])`],
    ["PHONE", `(?<!${W})(?:${LABEL})(?!${W})\\.?\\s*:?\\s*(?<v>\\+?[0-9٠-٩][0-9٠-٩\\s\\-/()]{6,30}[0-9٠-٩])`],
    ["PHONE", `(?<![\\p{L}\\p{N}_+])(?<v>\\+\\d{1,3}[\\s\\-]?\\(?\\d{1,4}\\)?(?:[\\s\\-]?\\d{2,5}){1,4})(?!${W})`],
    ["DOC_NUMBER", `${NB}[A-Z]{2,}[-/]?\\d{3,}[A-Z0-9-]*${NA}`],
  ].map(([k, p]) => [k, new RegExp(p, "gdu")]);
  const onlyYears = (v) => { const g = v.trim().split(/[\s\-/]+/); return g.length > 1 && g.every((x) => /^(19|20)\d\d$/.test(x)); };
  return (text) => {
    const found = [], taken = [];
    for (const [kind, rx] of P) {
      rx.lastIndex = 0;
      for (const m of text.matchAll(rx)) {
        const useV = m.indices.groups && m.indices.groups.v;
        let [s, e] = useV ? m.indices.groups.v : m.indices[0];
        const raw = text.slice(s, e), value = raw.replace(/^[ ,;:]+|[ ,;:]+$/g, "");
        if (!value || taken.some(([a, b]) => a < e && s < b)) continue;
        if (kind === "PHONE" && ((value.match(/\d/g) || []).length < 7 || onlyYears(value))) continue;
        const off = raw.indexOf(value);
        taken.push([s, e]);
        const groups = [];
        if (kind === "PHONE") {
          let first = null;
          for (const t of value.matchAll(/[^\s/]+/g)) {
            if (first === null) first = t.index;
            if ((t[0].match(/\d/g) || []).length >= 7) { groups.push([first, t.index + t[0].length]); first = null; }
          }
          if (first !== null && groups.length) groups[groups.length - 1][1] = value.length;
        }
        const seen = new Set();
        if (groups.length >= 2) groups.forEach(([a, b]) => { const v = value.slice(a, b).split(/\s*\/\s*|\s+/).join(" "); if (!seen.has(v)) { seen.add(v); found.push({ type: kind, value: v, start: s + off + a, end: s + off + b }); } });
        else found.push({ type: kind, value, start: s + off, end: s + off + value.length });
      }
    }
    return found.sort((a, b) => a.start - b.start);
  };
})();
const FCOL = { DATE: "#fdba74", AMOUNT: "#fde047", IBAN: "#bef264", EMAIL: "#f9a8d4", PHONE: "#fca5a5", DOC_NUMBER: "#e4e4e7" };

let current = 0, ownMode = false, ownText = "";
function renderTry() {
  const t = T();
  $("#sampleList").innerHTML = SAMPLES.map((s, i) =>
    `<li><button data-i="${i}" aria-pressed="${!ownMode && i === current}"><span class="lang-dot" style="background:${LC[s.lang]}">${s.lang}</span><span><b>${esc(s.id)}</b><small>${esc(s.source)}</small></span></button></li>`).join("");
  $$("#sampleList button").forEach((b) => b.addEventListener("click", () => { ownMode = false; current = +b.dataset.i; renderTry(); }));
  $("#ownBtn").setAttribute("aria-pressed", ownMode);
  $("#fieldLegend").innerHTML = Object.entries(FCOL).map(([k, c]) => `<span><i style="background:${c}"></i>${k}</span>`).join("");
  const box = $("#docText");
  if (ownMode) {
    $("#docTitle").textContent = t.ownTitle; $("#docSource").textContent = "—";
    $("#docImgWrap").innerHTML = `<div class="card" style="height:100%;display:grid;place-items:center;text-align:center;color:var(--muted)"><p style="max-width:260px;line-height:1.7">${esc(t.ownNote)}</p></div>`;
    box.contentEditable = "true"; box.dir = "auto";
    if (!ownText) ownText = t.ownPlaceholder;
    $("#docNote").textContent = t.ownNote;
  } else {
    const s = SAMPLES[current];
    $("#docTitle").textContent = s.id; $("#docSource").textContent = s.source;
    $("#docImgWrap").innerHTML = `<img class="doc-img" src="${s.img}" alt="${esc(s.id)}">`;
    box.contentEditable = "false"; box.dir = s.lang === "ar" ? "rtl" : "ltr";
    $("#docNote").textContent = t.docNote;
  }
  paintFields();
  $("#shotList").innerHTML = t.shots.map(([h, sub], i) => `<button data-i="${i}" aria-pressed="${i === shot}"><b>${esc(h)}</b><small>${esc(sub)}</small></button>`).join("");
  $$("#shotList button").forEach((b) => b.addEventListener("click", () => { shot = +b.dataset.i; renderTry(); }));
  const [, , img, cap] = t.shots[shot];
  $("#shotImg").src = "assets/img/" + img; $("#shotImg").alt = t.shots[shot][0]; $("#shotCap").textContent = cap;
}
let shot = 0;
function paintFields() {
  const t = T(), box = $("#docText");
  const text = ownMode ? ownText : SAMPLES[current].text;
  const f = EXTRACT(text);
  let h = "", pos = 0;
  for (const x of f) { h += esc(text.slice(pos, x.start)) + `<mark class="f" style="background:${FCOL[x.type]}" data-tip="${x.type}">${esc(text.slice(x.start, x.end))}</mark>`; pos = x.end; }
  h += esc(text.slice(pos));
  if (!(ownMode && document.activeElement === box)) box.innerHTML = h;
  $("#fieldTable").innerHTML = f.length
    ? f.map((x) => `<tr><td><span class="chipl" style="background:${FCOL[x.type]}">${x.type}</span></td><td dir="auto">${esc(x.value)}</td></tr>`).join("")
    : `<tr><td colspan="2" class="muted">${esc(t.noFields)}</td></tr>`;
}
$("#ownBtn").addEventListener("click", () => { ownMode = true; renderTry(); $("#docText").focus(); });
$("#docText").addEventListener("input", () => { if (ownMode) { ownText = $("#docText").innerText; paintFields(); } });
$("#docText").addEventListener("blur", () => { if (ownMode) paintFields(); });

let expTab = "ocr";
const EXP_STATE = { ocrMetric: "cer", nerMode: "multi", nerMetric: "f1", retName: null, retMetric: "r1", qaMetric: "f1", qaPair: "all" };
const EXP_ICONS = { ocr: "1", ner: "2", ret: "3", qa: "4" };

function renderExpNav() {
  const t = T().exps;
  $("#expNav").innerHTML = Object.keys(t).map((k) => `<button data-k="${k}" aria-pressed="${k === expTab}"><span class="ic">${EXP_ICONS[k]}</span><span><b>${esc(t[k].nav)}</b><small>${esc(t[k].sub)}</small></span></button>`).join("");
  $$("#expNav button").forEach((b) => b.addEventListener("click", () => { expTab = b.dataset.k; renderExp(); }));
}

function expHead(e, data) {
  return `<div class="exp-head"><div class="card"><span class="eyebrow">${esc(T().deck.exp)} ${EXP_ICONS[expTab]}</span><div class="question">${esc(e.q)}</div><div class="contenders">${e.c.map(([k, s]) => `<div class="contender"><span class="k ${k}">${k === "classic" ? (lang === "ar" ? "تقليدي" : "classical") : (lang === "ar" ? "عميق" : "deep")}</span><span>${esc(s)}</span></div>`).join("")}</div></div>
    <div class="card"><h3>${lang === "ar" ? "البيانات" : "Data"}</h3><p class="lede" style="margin:0">${esc(data)}</p></div></div>`;
}

function renderExp() {
  renderExpNav();
  const e = T().exps[expTab];
  ({ ocr: expOCR, ner: expNER, ret: expRet, qa: expQA })[expTab](e);
}

function expOCR(e) {
  const st = EXP_STATE, engines = [...new Set(R.ocr.map((r) => r.engine))], langs = ["ar", "de", "en"];
  const val = (en, l, m) => { const r = R.ocr.find((x) => x.engine === en && x.lang === l); return r && !(m !== "seconds" && S.failed.has(en + "|" + l)) ? r[m] : null; };
  const best = (l) => engines.filter((en) => val(en, l, "cer") != null).sort((a, b) => val(a, l, "cer") - val(b, l, "cer"))[0];
  const secs = engines.map((en) => ({ en, s: val(en, "en", "seconds") })).filter((x) => x.s != null).sort((a, b) => a.s - b.s);
  const cerOf = (en, l) => R.ocr.find((x) => x.engine === en && x.lang === l).cer;
  const prepDe = `${f2(cerOf("Tesseract (LSTM)", "de"))} → ${f2(cerOf("Tesseract (LSTM) + preprocessing", "de"))}`;
  const failedList = [...S.failed].map((k) => { const [en, l] = k.split("|"); return `${shortEngine(en)} (${L(l)})`; });
  const max = st.ocrMetric === "seconds" ? Math.ceil(Math.max(...R.ocr.map((r) => r.seconds)) / 5) * 5 : (st.ocrMetric === "wer" ? 1 : 0.6);
  const chart = bars({ cats: engines.map(shortEngine), series: langs.map((l) => ({ name: L(l), color: LC[l], values: engines.map((en) => val(en, l, st.ocrMetric)) })),
    max, fmtv: st.ocrMetric === "seconds" ? (v) => v.toFixed(1) : f2, height: 320 });
  const rows = engines.map((en) => `<tr><td>${esc(en)}</td>${langs.map((l) => { const v = val(en, l, "cer"); return v == null ? `<td class="na">n/a</td>` : `<td${best(l) === en ? ' style="color:var(--gold);font-weight:800"' : ""}>${f3(v)}</td>`; }).join("")}<td>${mean(langs.map((l) => val(en, l, "seconds"))).toFixed(1)}</td></tr>`).join("");
  $("#expBody").innerHTML = expHead(e, fmt(e.data, { pages: S.pages })) + `<div class="grid" style="margin-top:18px">
    <div class="card"><div class="controls"><h3 style="margin:0">${esc(e.title)}</h3>${seg("ocrM", Object.entries(e.metrics), st.ocrMetric)}</div>
      ${legendHTML(langs.map((l) => [L(l), LC[l]]))}<div dir="ltr">${chart}</div>
      ${failedList.length ? `<p class="note">${esc(fmt(e.failed, { list: failedList.join(", ") }))}</p>` : ""}</div>
    <div class="grid g2"><div class="card"><h3>CER</h3><table class="tbl"><tr><th>${T().tblEngine}</th>${langs.map((l) => `<th>${L(l)}</th>`).join("")}<th>s / page</th></tr>${rows}</table></div>
      <div class="card finding"><div class="icon"><svg viewBox="0 0 24 24"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z"/></svg></div><div><p>${fmt(e.finding, {
        bestAr: shortEngine(best("ar")), bestDe: shortEngine(best("de")), speedRatio: Math.floor(secs[secs.length - 1].s / secs[0].s),
        fastest: shortEngine(secs[0].en), fastSec: secs[0].s.toFixed(1), slowest: shortEngine(secs[secs.length - 1].en), slowSec: secs[secs.length - 1].s.toFixed(1), prepDe })}</p></div></div></div></div>`;
  bindSeg("ocrM", (v) => { st.ocrMetric = v; renderExp(); });
}

function expNER(e) {
  const st = EXP_STATE, langs = ["ar", "de", "en"], m = st.nerMetric;
  const get = (model, tl, l) => (R.ner.find((r) => r.model === model && r.train_lang === tl && r.test_lang === l) || {})[m];
  const order = ["CRF", "BiLSTM-CRF", "mBERT", "XLM-RoBERTa-base"].filter((x) => S.nerModels.includes(x));
  let chart, legend;
  if (st.nerMode === "multi") {
    chart = bars({ cats: order.map(shortModel), series: langs.map((l) => ({ name: L(l), color: LC[l], values: order.map((md) => get(md, "ar+de+en", l)) })), max: 1, minv: 0.5, height: 320 });
    legend = legendHTML(langs.map((l) => [L(l), LC[l]]));
  } else {
    const ser = [["mBERT", "ar+de+en", "#f97316"], ["mBERT", "en (zero-shot)", "#fed7aa"], ["XLM-RoBERTa-base", "ar+de+en", "#d4d4d8"], ["XLM-RoBERTa-base", "en (zero-shot)", "#71717a"]];
    const nm = (md, tl) => `${shortModel(md)} · ${tl === "ar+de+en" ? "AR+DE+EN" : (lang === "ar" ? "إنجليزي فقط" : "EN only")}`;
    chart = bars({ cats: langs.map(L), series: ser.map(([md, tl, c]) => ({ name: nm(md, tl), color: c, values: langs.map((l) => get(md, tl, l)) })), max: 1, height: 320 });
    legend = legendHTML(ser.map(([md, tl, c]) => [nm(md, tl), c]));
  }
  const multi = (md) => mean(langs.map((l) => get(md, "ar+de+en", l) ?? 0));
  const rows = order.map((md) => `<tr${md === S.bestNer && m === "f1" ? ' class="best"' : ""}><td>${md}</td>${langs.map((l) => `<td>${f3(get(md, "ar+de+en", l))}</td>`).join("")}<td>${f3(multi(md))}</td><td>${Math.round((R.ner.find((r) => r.model === md && r.train_lang === "ar+de+en") || {}).train_seconds / 60)}</td></tr>`).join("");
  const zs = (md) => R.ner.find((r) => r.model === md && r.train_lang.includes("zero") && r.test_lang === "ar").f1;
  const ml = (md) => R.ner.find((r) => r.model === md && r.train_lang === "ar+de+en" && r.test_lang === "ar").f1;
  $("#expBody").innerHTML = expHead(e, e.data) + `<div class="grid" style="margin-top:18px">
    <div class="card"><div class="controls"><div class="left"><h3 style="margin:0">${esc(e.title)}</h3></div><div class="left">${seg("nerMode", [["multi", e.modeMulti], ["zero", e.modeZero]], st.nerMode)}${seg("nerM", Object.entries(e.metrics), m)}</div></div>
      ${legend}<div dir="ltr">${chart}</div></div>
    <div class="grid g2"><div class="card"><h3>${esc(e.modeMulti)} · ${esc(e.metrics[m])}</h3><table class="tbl"><tr><th>${T().tblModel}</th>${langs.map((l) => `<th>${L(l)}</th>`).join("")}<th>${T().tblMean}</th><th>min</th></tr>${rows}</table></div>
      <div class="card finding"><div class="icon"><svg viewBox="0 0 24 24"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z"/></svg></div><div><p>${fmt(e.finding, {
        crf: f3(S.nm("CRF")), bilstm: f3(S.nm("BiLSTM-CRF")), best: f3(S.nm(S.bestNer)), bestName: S.bestNer,
        zsAr: f2(zs("XLM-RoBERTa-base")), mlAr: f2(ml("XLM-RoBERTa-base")), zsMb: f2(zs("mBERT")) })}</p></div></div></div></div>`;
  bindSeg("nerMode", (v) => { st.nerMode = v; renderExp(); });
  bindSeg("nerM", (v) => { st.nerMetric = v; renderExp(); });
}

function expRet(e) {
  const st = EXP_STATE, langs = ["ar", "de", "en"], m = st.retMetric;
  const order = ["Word2Vec CBOW", "Word2Vec Skip-gram", "TF-IDF", "TF-IDF + AR stem + stopwords", "BM25", "BM25 + AR stem", "LaBSE", "multilingual-e5-base", "BGE-M3"].filter((x) => S.retrievers.includes(x));
  if (!st.retName) st.retName = S.bestRet;
  const cell = (q, c) => R.ret.find((r) => r.retriever === st.retName && r.q_lang === q && r.c_lang === c);
  const color = (v) => { const a = Math.max(0, Math.min(1, v / 0.75)); const c1 = [43, 43, 48], c2 = [249, 115, 22]; return `rgb(${c1.map((x, i) => Math.round(x + (c2[i] - x) * a)).join(",")})`; };
  let heat = `<div class="heat" dir="ltr"><div class="h">${esc(e.rowLabel)} ↓ · ${esc(e.colLabel)} →</div>${langs.map((c) => `<div class="h" style="color:${LC[c]}">${L(c)}</div>`).join("")}`;
  langs.forEach((q) => {
    heat += `<div class="h" style="color:${LC[q]}">${L(q)}</div>`;
    langs.forEach((c) => { const r = cell(q, c); heat += `<div class="c" style="background:${color(r[m])};${r[m] < 0.3 ? "color:var(--text)" : ""}" data-tip="<b>${esc(st.retName)}</b><br>${L(q)} → ${L(c)}<br>${esc(e.metrics[m])}: ${f3(r[m])}<br>${r.n_queries} / ${r.n_docs.toLocaleString()}">${f2(r[m])}<small>${q === c ? esc(e.same) : esc(e.cross)}</small></div>`; });
  });
  heat += "</div>";
  const chart = hbars({ cats: order, series: [{ name: e.same, color: "#71717a", values: order.map((r) => S.rm(r, false, m)) }, { name: e.cross, color: "#ea580c", values: order.map((r) => S.rm(r, true, m)) }], max: 0.9 });
  $("#expBody").innerHTML = expHead(e, fmt(e.data, { docsMin: S.docsMin.toLocaleString(), docsMax: S.docsMax.toLocaleString() })) + `<div class="grid g2" style="margin-top:18px">
    <div class="card"><div class="controls"><h3 style="margin:0">${esc(e.heatTitle)}</h3><select class="pick" id="retPick" aria-label="retriever">${order.map((r) => `<option${r === st.retName ? " selected" : ""}>${esc(r)}</option>`).join("")}</select></div>${heat}
      <p class="note">${esc(e.metrics[m])} · ${esc(st.retName)}</p></div>
    <div class="card finding"><div class="icon"><svg viewBox="0 0 24 24"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z"/></svg></div><div><p>${fmt(e.finding, {
      bm25Same: f2(S.rm("BM25", false)), bm25Cross: f2(S.rm("BM25", true)), best: S.bestRet, bestCross: f2(S.rm(S.bestRet, true)), bestSame: f2(S.rm(S.bestRet, false)), e5Cross: f2(S.rm("multilingual-e5-base", true)) })}</p></div></div>
    <div class="card span2"><div class="controls"><h3 style="margin:0">${esc(e.barTitle)}</h3>${seg("retM", Object.entries(e.metrics), m)}</div>${legendHTML([[e.same, "#71717a"], [e.cross, "#ea580c"]])}<div dir="ltr">${chart}</div></div></div>`;
  $("#retPick").addEventListener("change", (ev) => { st.retName = ev.target.value; renderExp(); });
  bindSeg("retM", (v) => { st.retMetric = v; renderExp(); });
}

function expQA(e) {
  const st = EXP_STATE, modes = ["closed-book", "rag", "oracle"], MC = { "closed-book": "#71717a", rag: "#f97316", oracle: "#fed7aa" };
  const pairs = [...new Set(R.qa.map((r) => r.q_lang + "-" + r.c_lang))];
  const rowsFor = (md, mo) => R.qa.filter((r) => r.model === md && r.mode === mo && (st.qaPair === "all" || r.q_lang + "-" + r.c_lang === st.qaPair));
  const v = (md, mo) => mean(rowsFor(md, mo).map((r) => r[st.qaMetric]));
  const chart = bars({ cats: S.models.map(shortModel), series: modes.map((mo) => ({ name: e.modes[mo], color: MC[mo], values: S.models.map((md) => v(md, mo)) })), max: 1, height: 320 });
  const pl = (p) => { const [a, b] = p.split("-"); return `${L(a)} → ${L(b)}`; };
  const hitRows = R.qa.filter((r) => r.mode === "rag" && r.model === S.big && (st.qaPair === "all" || r.q_lang + "-" + r.c_lang === st.qaPair));
  const table = `<table class="tbl"><tr><th>${T().tblModel}</th>${modes.map((mo) => `<th>${esc(e.modes[mo])}</th>`).join("")}</tr>${S.models.map((md) => `<tr><td>${shortModel(md)}</td>${modes.map((mo) => `<td${mo === "rag" ? ' style="color:var(--gold);font-weight:800"' : ""}>${f3(v(md, mo))}</td>`).join("")}</tr>`).join("")}</table>
    <p class="note">${lang === "ar" ? "استُرجعت الفقرة الصحيحة في" : "Gold paragraph retrieved for"} ${pct(mean(hitRows.map((r) => r.hit)))} ${lang === "ar" ? "من الأسئلة" : "of the questions"} · ${st.qaPair === "all" ? esc(e.pairAll) : pl(st.qaPair)}</p>`;
  $("#expBody").innerHTML = expHead(e, fmt(e.data, { qaN: Math.max(...R.qa.map((r) => r.n)) })) + `<div class="grid" style="margin-top:18px">
    <div class="card"><div class="controls"><div class="left"><h3 style="margin:0">${esc(e.title)}</h3></div><div class="left"><select class="pick" id="qaPick" aria-label="language pair"><option value="all">${esc(e.pairAll)}</option>${pairs.map((p) => `<option value="${p}"${p === st.qaPair ? " selected" : ""}>${pl(p)}</option>`).join("")}</select>${seg("qaM", Object.entries(e.metrics), st.qaMetric)}</div></div>
      ${legendHTML(modes.map((mo) => [e.modes[mo], MC[mo]]))}<div dir="ltr">${chart}</div></div>
    <div class="grid g2"><div class="card"><h3>${esc(e.metrics[st.qaMetric])}</h3>${table}</div>
      <div class="card finding"><div class="icon"><svg viewBox="0 0 24 24"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z"/></svg></div><div><p>${fmt(e.finding, {
        closed: f2(S.qm(S.big, "closed-book")), rag: f2(S.qm(S.big, "rag")), ratio: (S.qm(S.big, "rag") / S.qm(S.big, "closed-book")).toFixed(1), hit: pct(S.hit), oracle: f2(S.qm(S.big, "oracle")) })}</p></div></div></div></div>`;
  $("#qaPick").addEventListener("change", (ev) => { st.qaPair = ev.target.value; renderExp(); });
  bindSeg("qaM", (val) => { st.qaMetric = val; renderExp(); });
}

function renderData() {
  const t = T();
  const nerTrain = 20000 * 3;
  $("#dataTiles").innerHTML = [[5, t.dTiles[0], "var(--teal)"], [S.pages, t.dTiles[1], "var(--en)"], [nerTrain.toLocaleString(), t.dTiles[2], "var(--ar)"], [S.nQuestions.toLocaleString(), t.dTiles[3], "var(--de)"]]
    .map(([b, s, c]) => `<div class="tile" style="--c:${c}"><b class="num">${b}</b><span>${esc(s)}</span></div>`).join("");
  $("#dataCards").innerHTML = t.datasets.map((d) => {
    const dots = d.l === "all" ? ["ar", "de", "en"] : [d.l];
    return `<div class="card ds"><div class="top"><h3>${esc(d.n)}</h3><span style="display:flex;gap:4px">${dots.map((l) => `<span class="lang-dot" style="background:${LC[l]};width:26px;height:26px">${l}</span>`).join("")}</span></div><p>${esc(d.d)}</p><div class="facts"><span class="pill">${esc(d.use)}</span></div><span class="cite">${esc(d.c)}</span></div>`;
  }).join("");
  $("#topicsTable").innerHTML = `<tr><th>${esc(t.topicCol)}</th><th>${esc(t.whereCol)}</th></tr>` + t.topics.map(([a, b]) => `<tr><td><b>${esc(a)}</b></td><td>${esc(b)}</td></tr>`).join("");
}

let codeFile = SOURCE.findIndex((f) => f.path === "idp_core/pipeline.py");
if (codeFile < 0) codeFile = 0;
const KW = new Set("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "));
function highlight(code) {
  const rx = /("""[\s\S]*?"""|'''[\s\S]*?'''|[rbfu]{0,2}"(?:\\.|[^"\\\n])*"|[rbfu]{0,2}'(?:\\.|[^'\\\n])*')|(#[^\n]*)|(@[\w.]+)|\b(\d+(?:\.\d+)?)\b|\b([A-Za-z_]\w*)\b/g;
  let out = "", last = 0, prev = "";
  for (const m of code.matchAll(rx)) {
    out += esc(code.slice(last, m.index)); last = m.index + m[0].length;
    const w = esc(m[0]);
    if (m[1]) out += `<span class="tk-s">${w}</span>`;
    else if (m[2]) out += `<span class="tk-c">${w}</span>`;
    else if (m[3]) out += `<span class="tk-d">${w}</span>`;
    else if (m[4]) out += `<span class="tk-n">${w}</span>`;
    else if (KW.has(m[5])) out += `<span class="tk-k">${w}</span>`;
    else if (prev === "def" || prev === "class") out += `<span class="tk-f">${w}</span>`;
    else out += w;
    if (m[5]) prev = m[5];
  }
  out += esc(code.slice(last));
  return out.split("\n").map((l) => `<span class="ln">${l || " "}</span>`).join("");
}
function renderCode() {
  const t = T(), q = ($("#codeSearch").value || "").toLowerCase();
  const total = SOURCE.reduce((s, f) => s + f.lines, 0);
  $("#codeStats").innerHTML = `<span class="pill">${SOURCE.length} ${esc(t.files)}</span><span class="pill">${total.toLocaleString()} ${esc(t.lines)}</span><span class="pill">${testCount()} tests</span>`;
  const groupOf = (p) => (p.includes("/") ? p.split("/")[0] : "app");
  const groups = {};
  SOURCE.forEach((f, i) => { if (q && !f.path.toLowerCase().includes(q) && !f.code.toLowerCase().includes(q)) return; (groups[groupOf(f.path)] ||= []).push(i); });
  $("#codeTree").innerHTML = ["app", "idp_core", "experiments", "scripts", "tests"].filter((g) => groups[g]).map((g) =>
    `<h5>${esc(t.groups[g])}</h5>${groups[g].map((i) => `<button data-i="${i}" aria-pressed="${i === codeFile}" dir="ltr">${esc(SOURCE[i].path.split("/").pop())}<small>${SOURCE[i].lines}</small></button>`).join("")}`).join("");
  $$("#codeTree button").forEach((b) => b.addEventListener("click", () => { codeFile = +b.dataset.i; renderCode(); }));
  const f = SOURCE[codeFile];
  $("#codePath").textContent = f.path; $("#codeLines").textContent = `${f.lines} ${t.lines}`;
  $("#codeDesc").textContent = f.desc || f.path; $("#codeDesc").hidden = !f.desc;
  $("#codeView").innerHTML = highlight(f.code);
}
$("#codeSearch").addEventListener("input", renderCode);
$("#copyBtn").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(SOURCE[codeFile].code); } catch (_) { }
  const sp = $("#copyBtn span"); sp.textContent = T().copied; setTimeout(() => { sp.textContent = T().copy; }, 1400);
});

let deckI = 0;
function deckSlides() {
  const t = T(), d = t.deck, ex = t.exps;
  const stat = (b, s, c = "var(--gold)") => `<div class="stat"><b style="color:${c}">${b}</b><span>${esc(s)}</span></div>`;
  const expSlide = (k, chartFn) => () => `<div class="s"><span class="eyebrow">${esc(d.exp)} ${EXP_ICONS[k]} · ${esc(ex[k].nav)}</span><h2>${esc(ex[k].title)}</h2><div class="two"><div dir="ltr">${chartFn()}</div><div class="finding"><p style="font-size:18px">${deckFinding(k)}</p></div></div></div>`;
  return [
    () => `<div class="s"><span class="eyebrow">OCR · NER · RAG · LLM</span><h1>${d.title}</h1><p class="big">${esc(d.sub)}</p><div class="stat-row">${stat(S.pages, t.tileDocs, "var(--en)")}${stat(9, t.tilePairs, "var(--teal)")}${stat((S.qm(S.big, "rag") / S.qm(S.big, "closed-book")).toFixed(1) + "×", t.tileRag)}</div></div>`,
    () => `<div class="s"><h2>${esc(d.problem)}</h2><div class="stat-row">${d.problemPts.map((p, i) => `<div class="card"><div class="chap-n" style="margin-bottom:14px">${i + 1}</div><p class="big" style="margin:0;color:var(--text)">${esc(p)}</p></div>`).join("")}</div></div>`,
    () => `<div class="s"><h2>${esc(d.pipeline)}</h2><img src="assets/img/architecture_dark.png" alt="" style="width:100%;border-radius:8px;border:1px solid var(--line)"><div class="steps" style="margin-top:18px">${t.steps.map(([h, , tag], i) => `<div class="step"><div class="n">${i + 1}</div><h4>${esc(h)}</h4><span class="tag">${esc(tag)}</span></div>`).join("")}</div></div>`,
    expSlide("ocr", () => { const en = [...new Set(R.ocr.map((r) => r.engine))]; return bars({ cats: en.map(shortEngine), series: ["ar", "de", "en"].map((l) => ({ name: L(l), color: LC[l], values: en.map((e) => S.failed.has(e + "|" + l) ? null : R.ocr.find((r) => r.engine === e && r.lang === l).cer) })), max: 0.6, height: 330 }); }),
    expSlide("ner", () => { const o = ["CRF", "BiLSTM-CRF", "mBERT", "XLM-RoBERTa-base"]; return bars({ cats: o.map(shortModel), series: ["ar", "de", "en"].map((l) => ({ name: L(l), color: LC[l], values: o.map((m) => R.ner.find((r) => r.model === m && r.train_lang === "ar+de+en" && r.test_lang === l).f1) })), max: 1, minv: 0.5, height: 330 }); }),
    expSlide("ret", () => { const o = ["Word2Vec Skip-gram", "TF-IDF", "BM25 + AR stem", "LaBSE", "multilingual-e5-base", "BGE-M3"]; return hbars({ cats: o, series: [{ name: ex.ret.same, color: "#71717a", values: o.map((r) => S.rm(r, false)) }, { name: ex.ret.cross, color: "#ea580c", values: o.map((r) => S.rm(r, true)) }], max: 0.8 }); }),
    expSlide("qa", () => bars({ cats: S.models.map(shortModel), series: ["closed-book", "rag", "oracle"].map((mo, i) => ({ name: ex.qa.modes[mo], color: ["#71717a", "#f97316", "#fed7aa"][i], values: S.models.map((m) => S.qm(m, mo)) })), max: 1, height: 330 })),
    () => `<div class="s"><h2>${esc(d.demo)}</h2><div class="two"><img src="assets/img/demo_3_ask_ar.png" alt="" style="width:100%;border-radius:14px;border:1px solid var(--line)"><p class="big">${esc(t.shots[3][3])}</p></div></div>`,
    () => `<div class="s"><h2>${esc(d.lessons)}</h2><div class="grid g2">${d.lessonPts.map((p, i) => `<div class="card finding"><div class="chap-n">${i + 1}</div><p style="font-size:18px">${esc(p)}</p></div>`).join("")}</div></div>`,
    () => `<div class="s" style="text-align:center"><h1>${esc(d.end)}</h1><p class="big" style="margin:0 auto">${esc(d.endSub)}</p><p class="muted" style="margin-top:30px">github.com/amerharahsha12-ui/NLP_MultiLang · AMNLP</p></div>`,
  ];
}
function deckFinding(k) {
  const holder = document.createElement("div"), prev = expTab, body = $("#expBody").innerHTML;
  expTab = k; renderExp(); holder.innerHTML = $("#expBody .finding p").innerHTML; expTab = prev; renderExp();
  if (!body) $("#expBody").innerHTML = body;
  return holder.innerHTML;
}
function showDeck() {
  const sl = deckSlides();
  deckI = Math.max(0, Math.min(deckI, sl.length - 1));
  $("#deckSlide").innerHTML = sl[deckI]();
  $("#deckCount").textContent = `${deckI + 1} / ${sl.length}`;
  $("#deckProg").style.width = ((deckI + 1) / sl.length * 100) + "%";
}
function openDeck() { $("#deck").hidden = false; deckI = 0; showDeck(); }
function closeDeck() { $("#deck").hidden = true; if (document.fullscreenElement) document.exitFullscreen(); }
$("#presentBtn").addEventListener("click", openDeck);
$("#deckExit").addEventListener("click", closeDeck);
$("#deckNext").addEventListener("click", () => { deckI++; showDeck(); });
$("#deckPrev").addEventListener("click", () => { deckI--; showDeck(); });
$("#deckFull").addEventListener("click", () => { if (!document.fullscreenElement) $("#deck").requestFullscreen?.(); else document.exitFullscreen(); });
addEventListener("keydown", (e) => {
  if ($("#deck").hidden) return;
  const rtl = lang === "ar";
  if (e.key === "Escape") closeDeck();
  else if (e.key === (rtl ? "ArrowLeft" : "ArrowRight") || e.key === " " || e.key === "PageDown") { deckI++; showDeck(); }
  else if (e.key === (rtl ? "ArrowRight" : "ArrowLeft") || e.key === "PageUp") { deckI--; showDeck(); }
  else if (e.key.toLowerCase() === "f") $("#deckFull").click();
});

function renderAll() {
  applyStatic(); renderHome(); renderIdea(); renderTry(); renderExp(); renderData(); renderCode();
  if (!$("#deck").hidden) showDeck();
}
renderAll();
go(location.hash.slice(1) || "home");
startHero();
})();
