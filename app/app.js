// SKIN.AI v2 — on-device triage (research prototype). All computation runs in the browser; no image leaves the phone.
"use strict";
const $ = id => document.getElementById(id);
const S = { cfg: null, edu: null, session: null, demo: false, photos: [], region: null };

const REGION_LABELS = { face: "Face", scalp: "Scalp / hair", neck: "Neck", trunk: "Chest / abdomen / back",
  axilla: "Armpit", groin_genital: "Groin / genitals", buttock_perianal: "Buttocks / anal area", upper_limb: "Arm / elbow",
  hand: "Hand / palm / wrist", lower_limb: "Leg / thigh / knee", foot: "Foot / sole / toes", nail_mucosa: "Nails / mouth / lips" };

function show(id) { document.querySelectorAll(".screen").forEach(s => s.classList.toggle("active", s.id === id)); window.scrollTo(0, 0); }

async function init() {
  S.cfg = await (await fetch("model/config.json")).json();
  S.edu = await (await fetch("edu.json")).json();
  try {
    if (!window.__ortCdn) ort.env.wasm.wasmPaths = new URL("vendor/ort/", location.href).href;  // offline: wasm files served with the app
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
    S.session = await ort.InferenceSession.create("model/" + S.cfg.model_file, { executionProviders: ["wasm"] });
    $("modelBadge").textContent = S.cfg.model_name;
  } catch (e) {
    S.demo = true;
    $("modelBadge").textContent = "DEMO (no model)"; $("modelBadge").classList.add("demo");
    console.warn("model not loaded, demo mode:", e);
  }
  const g = $("sites");
  S.cfg.regions.forEach(r => {
    const b = document.createElement("button"); b.textContent = REGION_LABELS[r] || r;
    b.onclick = () => { S.region = r; [...g.children].forEach(c => c.classList.toggle("sel", c === b)); $("btnAnalyse").disabled = false; };
    g.appendChild(b);
  });
  if ("serviceWorker" in navigator && location.protocol === "https:") navigator.serviceWorker.register("sw.js");
}

// ---------- photos + quality gate ----------
function loadImage(file) {
  return new Promise((res, rej) => {
    const url = URL.createObjectURL(file), im = new Image();
    im.onload = () => res({ im, url }); im.onerror = rej; im.src = url;   // browsers apply EXIF orientation to <img>
  });
}
function quality(im) {
  const q = S.cfg.quality, W = 256, H = Math.round(256 * im.naturalHeight / im.naturalWidth);
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  const x = c.getContext("2d"); x.drawImage(im, 0, 0, W, H);
  const d = x.getImageData(0, 0, W, H).data, g = new Float32Array(W * H);
  let sum = 0, clip = 0;
  for (let i = 0; i < W * H; i++) {
    const v = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
    g[i] = v; sum += v; if (v > 250 || v < 5) clip++;
  }
  let lm = 0, l2 = 0, n = 0;                   // variance of the Laplacian = sharpness
  for (let y = 1; y < H - 1; y++) for (let xx = 1; xx < W - 1; xx++) {
    const i = y * W + xx, L = g[i - 1] + g[i + 1] + g[i - W] + g[i + W] - 4 * g[i];
    lm += L; l2 += L * L; n++;
  }
  const sharp = l2 / n - (lm / n) ** 2, bright = sum / (W * H), clipped = clip / (W * H);
  const issues = [];
  if (sharp < q.sharp_min) issues.push("blurred");
  if (bright < q.bright_min) issues.push("too dark");
  if (bright > q.bright_max) issues.push("too bright");
  if (clipped > q.clip_max) issues.push("glare / over-exposed");
  return { sharp, bright, clipped, ok: issues.length === 0, issues };
}
async function addFiles(files) {
  for (const f of files) {
    if (S.photos.length >= 3) break;
    const { im, url } = await loadImage(f);
    S.photos.push({ im, url, q: quality(im) });
  }
  renderThumbs();
}
function renderThumbs() {
  $("thumbs").innerHTML = "";
  S.photos.forEach((p, i) => {
    const d = document.createElement("div"); d.className = "thumb";
    d.innerHTML = `<img src="${p.url}"><span class="q">${p.q.ok ? "✓ good" : "⚠ " + p.q.issues.join(", ")}</span><span class="x">×</span>`;
    d.querySelector(".x").onclick = () => { S.photos.splice(i, 1); renderThumbs(); };
    $("thumbs").appendChild(d);
  });
  const bad = S.photos.filter(p => !p.q.ok).length;
  $("qualityMsg").textContent = bad ? `${bad} photo(s) may be poor quality — retake if you can (results may be less reliable).` : "";
  $("btnToSite").disabled = S.photos.length === 0;
}

// ---------- model ----------
function tensorFrom(im, flip) {
  const n = S.cfg.input_size, c = document.createElement("canvas"); c.width = n; c.height = n;
  const x = c.getContext("2d"), w = im.naturalWidth, h = im.naturalHeight, s = Math.min(w, h);
  if (flip) { x.translate(n, 0); x.scale(-1, 1); }
  x.drawImage(im, (w - s) / 2, (h - s) / 2, s, s, 0, 0, n, n);          // centre crop, as in training evaluation
  const d = x.getImageData(0, 0, n, n).data, out = new Float32Array(3 * n * n), m = S.cfg.mean, sd = S.cfg.std;
  for (let i = 0; i < n * n; i++) for (let k = 0; k < 3; k++) out[k * n * n + i] = (d[4 * i + k] / 255 - m[k]) / sd[k];
  return new ort.Tensor("float32", out, [1, 3, n, n]);
}
const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
const logs = p => p.map(v => Math.log(Math.max(v, 1e-8)));

async function predictOne(im) {
  const heads = { main: S.cfg.classes.main.length, sub: S.cfg.classes.sub.length, fine: S.cfg.classes.fine.length };
  if (S.demo) {   // clearly labelled demo output: random probabilities, NOT a prediction
    const r = {}; for (const h in heads) r[h] = softmax(Array.from({ length: heads[h] }, () => 3 * Math.random())); return r;
  }
  const acc = { main: null, sub: null, fine: null };
  for (const flip of [false, true]) {
    const out = await S.session.run({ [S.session.inputNames[0]]: tensorFrom(im, flip) });
    for (const h in heads) {
      const p = softmax(Array.from(out[h].data));
      acc[h] = acc[h] ? acc[h].map((v, i) => v + p[i] / 2) : p.map(v => v / 2);
    }
  }
  return acc;
}

async function analyse() {
  $("btnAnalyse").disabled = true; $("btnAnalyse").textContent = "Analysing…";
  const t0 = performance.now();
  const preds = [];
  for (const p of S.photos) preds.push(await predictOne(p.im));
  const ms = performance.now() - t0;
  const P = {};
  for (const h of ["main", "sub", "fine"]) {
    // pool photos of the same lesion: mean log-probability, then body-site prior (Bayes), then renormalise
    const k = preds[0][h].length, lp = new Array(k).fill(0);
    preds.forEach(pr => logs(pr[h]).forEach((v, i) => lp[i] += v / preds.length));
    const prior = S.cfg.site_logprior[h], lam = S.cfg.site_lambda[h], r = S.cfg.regions.indexOf(S.region);
    P[h] = softmax(lp.map((v, i) => v + lam * prior[i][r]));
  }
  render(P, ms);
  $("btnAnalyse").disabled = false; $("btnAnalyse").textContent = "Analyse";
  show("s-result");
}

function argmax(a) { return a.reduce((b, v, i) => v > a[b] ? i : b, 0); }
function render(P, ms) {
  const C = S.cfg.classes, t = S.cfg.thresholds, other = C.fine.length - 1;
  const f = argmax(P.fine), s = argmax(P.sub), m = argmax(P.main);
  let level, label, conf, eduKey;
  if (P.fine[f] >= t.fine && f !== other) { level = "Most likely condition"; label = C.fine[f]; conf = P.fine[f]; eduKey = C.fine_parent[f]; }
  else if (P.sub[s] >= t.sub) { level = "Likely group (exact condition uncertain)"; label = C.sub_display[s]; conf = P.sub[s]; eduKey = C.sub[s]; }
  else { level = "Broad category only (uncertain)"; label = C.main_display[m]; conf = P.main[m]; eduKey = null; }
  $("resMain").innerHTML = `<span class="lvl">${level}</span><b>${label}</b> <span class="small">(${Math.round(100 * conf)}%)</span>`;
  const top = P.fine.map((p, i) => [p, i]).filter(x => x[1] !== other).sort((a, b) => b[0] - a[0]).slice(0, 3);
  $("resTop").innerHTML = "Other possibilities: " + top.map(([p, i]) => `${C.fine[i]} ${Math.round(100 * p)}%`).join(" · ");
  const e = (eduKey && S.edu.sub[eduKey]) || S.edu.general;
  $("resEdu").innerHTML = `<b>About this</b><br>${e}<br><br><b>Important</b><br>${S.edu.always}`;
  if (S.demo) $("resMain").innerHTML = `<span class="lvl" style="color:#c2410c">DEMO MODE — random output, no model loaded</span>` + $("resMain").innerHTML;
  $("btnMaps").href = "https://www.google.com/maps/search/?api=1&query=" + encodeURIComponent("dermatologist near me");
  $("resDebug").textContent = JSON.stringify({ model: S.demo ? "demo" : S.cfg.model_name, photos: S.photos.length, region: S.region,
    inference_ms: Math.round(ms), quality: S.photos.map(p => p.q), thresholds: t,
    // multithreaded WASM needs cross-origin isolation (COOP/COEP headers); without it ORT Web runs on 1 thread
    cross_origin_isolated: self.crossOriginIsolated === true, wasm_threads_requested: ort.env.wasm.numThreads,
    user_agent: navigator.userAgent }, null, 1);
}

// ---------- wiring ----------
$("agree").onchange = e => $("btnStart").disabled = !e.target.checked;
$("btnStart").onclick = () => show("s-photo");
$("cam").onchange = e => addFiles(e.target.files);
$("gal").onchange = e => addFiles(e.target.files);
$("btnToSite").onclick = () => show("s-site");
$("btnAnalyse").onclick = analyse;
$("btnNew").onclick = () => { S.photos = []; S.region = null; renderThumbs(); [...$("sites").children].forEach(c => c.classList.remove("sel")); $("btnAnalyse").disabled = true; show("s-photo"); };
document.querySelectorAll("[data-back]").forEach(b => b.onclick = () => show(b.dataset.back));
init();
