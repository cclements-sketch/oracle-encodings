// Two-graft dashboard page.  Talks to server.py (same origin) only; no outside requests, no libraries.
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n) => Number(n).toLocaleString("en-US");
const pct = (p) => `${+(p * 100).toFixed(2)}%`;
const say = (id, text, cls = "") => { const el = $(id); el.textContent = text; el.className = "msg" + (cls ? " " + cls : ""); };

const ARM_NAMES = { both: "Both grafts", rot: "Rotation only", oracle: "Oracle only", none: "No graft" };
const CONDS = [
  ["offset_0", "Offset 0"], ["offset_train", "Trained offsets"],
  ["offset_heldout", "Held-out offsets"], ["offset_extrap", "Past training"],
];

let pods = [], slot = 0, state = null, unlocked = new Set(), lastPlan = null, ownPods = true;

// ------------------------------------------------------------------------------------------ server calls
async function request(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.error || `request failed (${res.status})`);
    err.needPassphrase = data.need === "passphrase";
    err.pod = data.pod;
    throw err;
  }
  return data;
}

// Any call can come back "the ssh key is locked".  Then ask for that pod's passphrase and run the call again.
function askPassphrase(why, at) {
  const dlg = $("unlock");
  if (dlg.open) return Promise.reject(new Error("Waiting for the passphrase."));
  $("unlock-title").textContent = `SSH key passphrase for pod ${at + 1}`;
  $("unlock-why").textContent = why;
  $("unlock-pass").value = "";
  $("unlock-msg").textContent = "";
  dlg.showModal();
  return new Promise((resolve, reject) => {
    const form = $("unlock-form");
    const cancel = () => { cleanup(); reject(new Error("The ssh key needs its passphrase.")); };
    const submit = async (ev) => {
      ev.preventDefault();
      if (ev.submitter && ev.submitter.value === "cancel") { dlg.close(); return; }
      $("unlock-ok").disabled = true;
      try {
        unlocked = new Set((await request("/api/passphrase", { passphrase: $("unlock-pass").value, pod: at })).unlocked);
        cleanup(); dlg.close(); resolve();
      } catch (e) { $("unlock-msg").textContent = e.message; }
      $("unlock-ok").disabled = false;
    };
    const cleanup = () => { form.removeEventListener("submit", submit); dlg.removeEventListener("close", cancel); };
    form.addEventListener("submit", submit);
    dlg.addEventListener("close", cancel);
  });
}

async function api(path, body, quiet = false) {
  for (let tries = 0; tries < 6; tries++) {
    try { return await request(path, body); } catch (e) {
      if (!e.needPassphrase || quiet) throw e;
      await askPassphrase(e.message, e.pod ?? slot);
    }
  }
  throw new Error("The ssh key could not be unlocked.");
}

// ------------------------------------------------------------------------------------------ tabs
const TABS = ["pod", "experiment", "runs", "results", "attention"];
function showTab(name) {
  for (const t of TABS) {
    $("tab-" + t).setAttribute("aria-selected", String(t === name));
    $("panel-" + t).hidden = t !== name;
  }
  localStorage.setItem("mtg-dashboard-tab", name);
  if (name === "runs" || name === "results" || name === "attention") refresh(true);
  if (name === "experiment") updatePlan();
}
TABS.forEach((t) => $("tab-" + t).addEventListener("click", () => showTab(t)));

// ------------------------------------------------------------------------------------------ Pod tab
function drawSlots() {
  const info = new Map((state?.pods || []).map((p) => [p.pod, p]));
  $("podpick").innerHTML = pods.map((p, i) => {
    const s = info.get(i);
    const cls = !p.host ? "empty" : !s ? "" : !s.reachable ? "bad" : (s.running || s.training.length) ? "busy" : "ok";
    return `<button class="slot ${cls}" data-slot="${i}" aria-pressed="${i === slot}"><span class="dot"></span>Pod ${i + 1}</button>`;
  }).join("");
  $("podpick").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => pickSlot(+b.dataset.slot)));
  $("borrowed").hidden = ownPods || !pods.some((p) => p.host);
}

function pickSlot(i) {
  slot = i;
  const p = pods[i] || {};
  $("host").value = p.host || ""; $("port").value = p.port || ""; $("user").value = p.user || "root"; $("key").value = p.key || "";
  $("paste").value = "";
  $("btn-remove").hidden = !p.host;
  $("btn-forget").hidden = !unlocked.has(i);
  $("btn-forget").textContent = `Forget pod ${i + 1}'s passphrase`;
  $("btn-setup-one").hidden = !p.host;
  $("btn-setup-one").textContent = `Set up pod ${i + 1} only`;
  say("pod-msg", "");
  drawSlots();
}

$("paste").addEventListener("input", () => {
  const tok = $("paste").value.trim().match(/"[^"]*"|\S+/g) || [];
  for (let i = 0; i < tok.length; i++) {
    const t = tok[i].replace(/^"|"$/g, "");
    if (t === "-p" && tok[i + 1]) $("port").value = tok[++i];
    else if (t === "-i" && tok[i + 1]) $("key").value = tok[++i].replace(/^"|"$/g, "");
    else if (t.includes("@") && !t.startsWith("-")) { const [u, h] = t.split("@"); $("user").value = u; $("host").value = h; }
  }
});

async function savePod(cfg, test) {
  const out = await api("/api/config", { pod: slot, ...cfg });
  pods = out.pods; unlocked = new Set(out.unlocked); ownPods = true;
  pickSlot(slot);
  if (!test) return;
  say("pod-msg", "Saved. Testing the connection…");
  const t = await api("/api/test", { pod: slot });
  say("pod-msg", `Connected to ${t.hostname}${t.gpu.length ? " · " + t.gpu.join("; ") : ""}. ${t.setup ? "Already set up." : "Not set up yet: use Set up the pods."}`, "ok");
  $("btn-forget").hidden = !unlocked.has(slot);
  refresh(true);
}
$("btn-save").addEventListener("click", async () => {
  try { await savePod({ host: $("host").value, port: $("port").value, user: $("user").value, key: $("key").value }, true); }
  catch (e) { say("pod-msg", e.message, "bad"); }
});
$("btn-remove").addEventListener("click", async () => {
  try { await savePod({ host: "" }, false); say("pod-msg", `Pod ${slot + 1} removed from this dashboard. The pod itself was not touched.`); refresh(true); }
  catch (e) { say("pod-msg", e.message, "bad"); }
});
$("btn-forget").addEventListener("click", async () => {
  try { unlocked = new Set((await request("/api/passphrase", { pod: slot })).unlocked); } catch (e) { say("pod-msg", e.message, "bad"); return; }
  pickSlot(slot);
  say("pod-msg", `Pod ${slot + 1}'s passphrase forgotten.`);
});

let taskTimer = null;
async function pollTask() {
  const t = await request("/api/task").catch(() => null);
  if (!t) return;
  const log = $("setup-log");
  log.hidden = !t.lines.length;
  log.textContent = t.lines.join("\n");
  log.scrollTop = log.scrollHeight;
  if (t.running) { say("setup-msg", "Setting up…"); taskTimer = setTimeout(pollTask, 1200); return; }
  taskTimer = null;
  if (t.ok === true) say("setup-msg", "Setup complete.", "ok");
  else if (t.ok === false) say("setup-msg", "Setup failed: see the log.", "bad");
  $("btn-setup").disabled = $("btn-setup-one").disabled = false;
  if (t.ok !== null) refresh(true);
}
async function setup(which) {
  $("btn-setup").disabled = $("btn-setup-one").disabled = true;
  try {
    await api("/api/setup", { wandb_key: $("wandb").value, ...(which === undefined ? {} : { pods: [which] }) });
    $("wandb").value = ""; ownPods = true;
    pollTask();
  } catch (e) { say("setup-msg", e.message, "bad"); $("btn-setup").disabled = $("btn-setup-one").disabled = false; }
}
$("btn-setup").addEventListener("click", () => setup());
$("btn-setup-one").addEventListener("click", () => setup(slot));

// ------------------------------------------------------------------------------------------ Experiment tab
const FIELDS = ["ks", "n_ans", "seeds", "shares", "size", "L", "seq_weight", "steps", "batch", "offset_max", "spo", "holdout_every", "parallel"];
function settings() {
  const s = {};
  for (const f of FIELDS) s[f] = $(f).value;
  s.arms = [...document.querySelectorAll(".arm:checked")].map((c) => c.value);
  s.offset_mode = document.querySelector('input[name="offset_mode"]:checked').value;
  s.wandb = $("wandb-log").checked;
  s.anchor = $("anchor").checked;
  s.ckpt = $("ckpt").checked;
  return s;
}
function restoreSettings() {
  let s = null;
  try { s = JSON.parse(localStorage.getItem("mtg-dashboard-settings") || "null"); } catch (e) { /* first visit */ }
  if (!s) return;
  for (const f of FIELDS) if (s[f] !== undefined) $(f).value = s[f];
  if (Array.isArray(s.arms)) document.querySelectorAll(".arm").forEach((c) => { c.checked = s.arms.includes(c.value); });
  const r = document.querySelector(`input[name="offset_mode"][value="${s.offset_mode}"]`);
  if (r) r.checked = true;
  $("wandb-log").checked = !!s.wandb;
  if (s.anchor !== undefined) $("anchor").checked = !!s.anchor;
  $("ckpt").checked = !!s.ckpt;
}
// a saved model is only uploaded when the run logs to W&B, so asking for one switches the logging on (it can be unticked)
$("ckpt").addEventListener("change", () => { if ($("ckpt").checked) $("wandb-log").checked = true; });

function runWhat(r) {
  const share = r.arm === "both" || r.arm === "rot";
  return `${ARM_NAMES[r.arm]} · order ${r.k} · ${r.n_ans} answers · seed ${r.seed}`
    + (share ? ` · ${pct(r.offset_p)} offset sequences` : "") + (r.anchor ? " · anchor on |" : "");
}
function runOffsets(r) {
  if (r.samples_per_offset == null) return "";
  if (r.offset_p === 0) return `scored on offsets 1 to ${fmt(r.offset_max)}`;
  const spo = r.samples_per_offset;
  return `offsets 1 to ${fmt(r.offset_max)}: ${fmt(r.n_train_offsets)} trained, ${spo >= 10 ? fmt(Math.round(spo)) : +spo.toPrecision(2)} samples each`;
}

let planTimer = null, planSeq = 0;
function updatePlan() {
  localStorage.setItem("mtg-dashboard-settings", JSON.stringify(settings()));
  const seqs = (+$("steps").value || 0) * (+$("batch").value || 0);
  $("seq-note").textContent = seqs ? `${fmt(seqs)} training sequences per run, each freshly sampled.` : "";
  clearTimeout(planTimer);
  planTimer = setTimeout(async () => {
    const mine = ++planSeq;
    try {
      const p = await request("/api/plan", settings());
      if (mine !== planSeq) return;
      lastPlan = p;
      drawPlan();
    } catch (e) {
      if (mine !== planSeq) return;
      lastPlan = null;
      $("plan").innerHTML = "";
      $("plan-notes").innerHTML = "";
      $("plan-count").textContent = "";
      say("launch-msg", e.message, "bad");
      $("btn-launch").disabled = true;
    }
  }, 250);
}

function drawPlan() {
  if (!lastPlan) return;
  const jobs = state?.jobs || {};
  let fresh = 0;
  $("plan").innerHTML = lastPlan.runs.map((r) => {
    const j = jobs[r.id];
    let verdict = "will run", skip = false;
    const ran = r.saved || (j && j.state === "done"), measured = r.measured || !!(j && j.attention);
    if (j && j.state === "training") { verdict = `training on pod ${j.pod + 1}`; skip = true; }
    else if (j && j.state === "queued") { verdict = `queued on pod ${j.pod + 1}`; skip = true; }
    else if (ran && r.ckpt && !measured) verdict = "trained without a saved model: will train again";
    else if (ran) { verdict = r.ckpt ? "already run, model saved" : "already run"; skip = true; }
    else if (j && j.state.startsWith("failed")) verdict = "failed before: will run again";
    if (!skip) fresh++;
    const off = runOffsets(r);
    return `<li><span class="what${skip ? " skip" : ""}">${esc(runWhat(r))}${off ? `<span class="sub"> · ${esc(off)}</span>` : ""}<span class="id">${esc(r.id)}</span></span><span class="verdict">${esc(verdict)}</span></li>`;
  }).join("");
  $("plan-notes").innerHTML = lastPlan.notes.map((n) => `<li>${esc(n)}</li>`).join("");
  $("plan-count").textContent = `${lastPlan.runs.length} run${lastPlan.runs.length === 1 ? "" : "s"}, ${fresh} to queue`;
  $("btn-launch").disabled = fresh === 0;
  $("btn-launch").textContent = fresh ? `Queue ${fresh} run${fresh === 1 ? "" : "s"} on the pods` : "Nothing new to queue";
  if ($("launch-msg").classList.contains("bad")) say("launch-msg", "");
}
document.querySelectorAll("#panel-experiment input, #panel-experiment select").forEach((el) => el.addEventListener("input", updatePlan));

$("btn-launch").addEventListener("click", async () => {
  $("btn-launch").disabled = true;
  say("launch-msg", "Queueing…");
  try {
    const out = await api("/api/launch", settings());
    const where = out.pods.map((i) => `pod ${i + 1}`).join(", ");
    say("launch-msg", out.queued.length ? `Queued ${out.queued.length} run${out.queued.length === 1 ? "" : "s"} on ${where}.`
      + (out.skipped.length ? ` ${out.skipped.length} already run or under way.` : "") : "Nothing to queue: every run is done or under way.", "ok");
    await refresh(true);
  } catch (e) { say("launch-msg", e.message, "bad"); }
  drawPlan();
});

// ------------------------------------------------------------------------------------------ Runs tab + polling
let refreshing = false, timer = null;
async function refresh(force = false) {
  if (refreshing) return;
  if (!pods.some((p) => p.host)) { drawAll(); return; }
  refreshing = true;
  try {
    state = await api("/api/sync", {}, !force);
    $("sync-time").textContent = `updated ${state.time}`;
    say("runs-msg", state.error || "", state.error ? "bad" : "");
  } catch (e) { say("runs-msg", e.message, "bad"); }
  refreshing = false;
  drawAll();
}
function schedule() {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const visible = !$("panel-runs").hidden || !$("panel-results").hidden || !$("panel-experiment").hidden || !$("panel-attention").hidden;
    const busy = state && (state.running || Object.values(state.jobs).some((j) => j.state === "training" || j.state === "queued"));
    if (visible && !document.hidden && !$("unlock").open) await refresh(false);
    schedule(busy ? 5000 : 20000);
  }, arguments[0] || 5000);
}

function drawAll() {
  drawSlots(); drawPodState(); drawRuns(); drawResults(); drawAttention();
  if (!$("panel-experiment").hidden) drawPlan();
}

function drawPodState() {
  const el = $("podstate"), have = pods.filter((p) => p.host).length;
  let cls = "", text = have ? "Pods not checked" : "No pod yet";
  if (state && state.pods.length) {
    const up = state.pods.filter((p) => p.reachable), training = up.reduce((n, p) => n + p.training.length, 0);
    if (!up.length) { cls = "bad"; text = "No pod reachable"; }
    else if (training || state.running) { cls = "busy"; text = `${training} run${training === 1 ? "" : "s"} training on ${up.length} pod${up.length === 1 ? "" : "s"}`; }
    else { cls = "ok"; text = `${up.length} of ${state.pods.length} pod${state.pods.length === 1 ? "" : "s"} reachable`; }
  }
  el.className = "podstate" + (cls ? " " + cls : "");
  $("podstate-text").textContent = text;
}

const RANK = (s) => (s === "training" ? 0 : s === "queued" ? 1 : s.startsWith("failed") ? 2 : 3);
function drawRuns() {
  const jobs = Object.entries(state?.jobs || {}).filter(([, j]) => j.pod != null)
    .sort((a, b) => RANK(a[1].state) - RANK(b[1].state) || a[0].localeCompare(b[0]));
  $("jobs-empty").hidden = jobs.length > 0;
  $("jobs").hidden = jobs.length === 0;
  $("jobs").querySelector("tbody").innerHTML = jobs.map(([id, j]) => {
    const m = j.meta, cls = j.state === "done" ? "done" : j.state === "training" ? "active" : j.state.startsWith("failed") ? "failed" : "";
    let prog = "";
    if (j.state === "training") prog = `<progress max="${j.steps}" value="${j.step || 0}"></progress> ${j.step ? `step ${fmt(j.step)} of ${fmt(j.steps)}` : "starting (data generation, compile)"}`;
    else if (j.state === "done" && j.final?.offset_0) prog = `accuracy ${j.final.offset_0.acc.toFixed(2)} at offset 0`
      + (j.final.offset_heldout ? `, ${j.final.offset_heldout.acc.toFixed(2)} held-out` : "") + (j.attention ? " · model saved" : "");
    else if (j.state.startsWith("failed")) prog = esc(j.error || "");
    return `<tr><td>Pod ${j.pod + 1}</td><td>${esc(id)}</td><td>${esc(runWhat({ ...m, offset_p: m.offset_p }))}</td><td><span class="state ${cls}">${esc(j.state)}</span></td><td>${prog}</td></tr>`;
  }).join("");
  const ps = state?.pods || [];
  $("gpu").textContent = ps.filter((p) => p.gpu).map((p) => `pod ${p.pod + 1}: ${p.gpu}`).join(" | ");
  $("status-log").textContent = ps.map((p) => `--- pod ${p.pod + 1}${p.reachable ? (p.setup ? "" : " (not set up)") : " (unreachable: " + p.error + ")"}\n${p.status.join("\n")}`).join("\n\n");
  $("btn-resume").hidden = !(state && state.stalled);
  if (state?.finish) {
    if (document.activeElement !== $("finish-mode")) $("finish-mode").value = state.finish.mode;
    if (state.finish.message) say("finish-msg", state.finish.message, state.finish.phase === "failed" ? "bad" : state.finish.phase === "done" ? "ok" : "");
    $("btn-save-now").disabled = $("btn-stop-pod").disabled = state.finish.busy;
  }
}
$("btn-refresh").addEventListener("click", () => refresh(true));
$("btn-stop").addEventListener("click", async () => {
  if (!confirm("Cancel every queued and training run on every pod? Finished runs are kept.")) return;
  try { const out = await api("/api/stop", {}); say("runs-msg", `Runs cancelled on ${out.stopped.map((i) => `pod ${i + 1}`).join(", ")}.`); }
  catch (e) { say("runs-msg", e.message, "bad"); }
  refresh(true);
});
$("btn-resume").addEventListener("click", async () => {
  try { await api("/api/resume", {}); } catch (e) { say("runs-msg", e.message, "bad"); }
  refresh(true);
});
$("finish-mode").addEventListener("change", async () => {
  try {
    const f = await api("/api/finish", { mode: $("finish-mode").value });
    say("finish-msg", f.mode === "stop" ? "Each pod will be stopped once its queue has drained and its results are here." : "Pods will be left running.");
  } catch (e) { say("finish-msg", e.message, "bad"); }
});
async function finishNow(stop) {
  if (stop && !confirm("Copy the results, then stop every reachable pod? Runs still training are lost.")) return;
  try { await api("/api/finish/now", { stop, force: stop }); say("finish-msg", "Working…"); setTimeout(() => refresh(true), 2500); }
  catch (e) { say("finish-msg", e.message, "bad"); }
}
$("btn-save-now").addEventListener("click", () => finishNow(false));
$("btn-stop-pod").addEventListener("click", () => finishNow(true));

// ------------------------------------------------------------------------------------------ Results tab
const dark = () => matchMedia("(prefers-color-scheme: dark)").matches;
// one blue ramp, light to dark: the offset share is a magnitude.  Each mode keeps to the steps that stand off its surface.
const RAMP = { light: ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"],
               dark: ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1757ac"] };
function ramp(n) {
  const r = RAMP[dark() ? "dark" : "light"];
  return Array.from({ length: n }, (_, i) => r[n === 1 ? 4 : Math.round(i * (r.length - 1) / (n - 1))]);
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;

function tip(ev, html) {
  const t = $("tooltip");
  if (!html) { t.hidden = true; return; }
  t.innerHTML = html; t.hidden = false;
  const w = t.offsetWidth, h = t.offsetHeight;
  t.style.left = Math.min(innerWidth - w - 8, ev.clientX + 14) + "px";
  t.style.top = Math.max(8, ev.clientY - h - 10) + "px";
}

function seriesOf(runs) {
  // runs of one arm in one setup -> one series per (offset share, offset range), each with its seeds
  const map = new Map();
  for (const [id, j] of runs) {
    const key = `${j.meta.offset_p}|${j.meta.offset_max}`;
    if (!map.has(key)) map.set(key, { key, p: j.meta.offset_p, o: j.meta.offset_max, runs: [] });
    map.get(key).runs.push([id, j]);
  }
  const list = [...map.values()].sort((a, b) => a.p - b.p || a.o - b.o);
  const ranges = new Set(list.map((s) => s.o));
  for (const s of list) s.label = pct(s.p) + (ranges.size > 1 ? ` · offsets 1 to ${fmt(s.o)}` : "");
  return list;
}

function barChart(series, chance) {
  const W = 920, H = 344, L = 44, R = 58, T = 28, B = 46, pw = W - L - R, ph = H - T - B;
  const conds = CONDS.filter(([c]) => series.some((s) => s.runs.some(([, j]) => j.final && j.final[c])));
  const colors = ramp(series.length), gw = pw / conds.length, bw = Math.min(46, (gw - 28) / series.length - 2);
  const y = (v) => T + ph * (1 - v);
  let g = "";
  for (let t = 0; t <= 4; t++) g += `<line class="gridline" x1="${L}" x2="${W - R}" y1="${y(t / 4)}" y2="${y(t / 4)}"/><text x="${L - 8}" y="${y(t / 4) + 4}" text-anchor="end">${(t / 4).toFixed(2)}</text>`;
  let bars = "", hits = [];
  conds.forEach(([c, label], ci) => {
    const x0 = L + ci * gw + (gw - series.length * (bw + 2)) / 2;
    const first = series.find((s) => s.runs.some(([, j]) => j.conds && j.conds[c]));
    const which = first ? first.runs.find(([, j]) => j.conds && j.conds[c])[1].conds[c] : "";
    g += `<text x="${L + ci * gw + gw / 2}" y="${H - B + 18}" text-anchor="middle" style="fill:var(--text);font-size:12px">${esc(label)}</text>`
      + (series.length === 1 && which.length < 40 ? `<text x="${L + ci * gw + gw / 2}" y="${H - B + 33}" text-anchor="middle">${esc(which)}</text>` : "");
    series.forEach((s, si) => {
      const vals = s.runs.filter(([, j]) => j.final && j.final[c]).map(([, j]) => [j.meta.seed, j.final[c].acc]);
      if (!vals.length) return;
      const m = mean(vals.map((v) => v[1])), x = x0 + si * (bw + 2), top = y(m), h = Math.max(1, T + ph - top), r = Math.min(4, h, bw / 2);
      bars += `<path class="bar" data-hit="${hits.length}" fill="${colors[si]}" d="M${x},${T + ph} V${top + r} Q${x},${top} ${x + r},${top} H${x + bw - r} Q${x + bw},${top} ${x + bw},${top + r} V${T + ph} Z"/>`;
      vals.forEach(([, v], k) => { bars += `<circle class="seed" cx="${x + bw / 2 + (k - (vals.length - 1) / 2) * Math.min(9, bw / vals.length)}" cy="${y(v)}" r="3.2"/>`; });
      if (bw >= 26) bars += `<text x="${x + bw / 2}" y="${y(Math.max(...vals.map((v) => v[1]))) - 7}" text-anchor="middle">${m.toFixed(2)}</text>`;
      hits.push(`<div class="tt-head">${esc(label)}${which ? " · " + esc(which) : ""}</div><div class="tt-row"><span class="swatch" style="background:${colors[si]}"></span><b>${m.toFixed(3)}</b><span>${esc(s.label)} offset share, mean of ${vals.length} seed${vals.length === 1 ? "" : "s"}</span></div>`
        + vals.map(([seed, v]) => `<div class="tt-row"><span class="swatch"></span><b>${v.toFixed(3)}</b><span>seed ${seed}</span></div>`).join(""));
    });
  });
  const ch = `<line class="chance" x1="${L}" x2="${W - R}" y1="${y(chance)}" y2="${y(chance)}"/><text x="${W - R + 6}" y="${y(chance) + 4}">chance</text>`;
  const legend = series.length > 1 ? `<div class="legend"><span class="muted">Offset share in training:</span>${series.map((s, i) => `<span><span class="swatch" style="background:${colors[i]}"></span>${esc(s.label)}</span>`).join("")}</div>` : "";
  return { html: `${legend}<div class="plot"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Answer accuracy by evaluation offsets">${g}<line class="axis" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/>${ch}${bars}</svg></div>`, hits };
}

function lineChart(s, chance) {
  // accuracy against training step, one line per evaluation condition, mean over the series' seeds
  const W = 920, H = 300, L = 44, R = 150, T = 14, B = 30, pw = W - L - R, ph = H - T - B;
  const steps = [...new Set(s.runs.flatMap(([, j]) => j.curve.map((c) => c.step)))].sort((a, b) => a - b);
  if (!steps.length) return null;
  const xmax = Math.max(...s.runs.map(([, j]) => j.steps || 0), steps[steps.length - 1]);
  const x = (v) => L + pw * v / xmax, y = (v) => T + ph * (1 - v);
  let g = "";
  for (let t = 0; t <= 4; t++) g += `<line class="gridline" x1="${L}" x2="${W - R}" y1="${y(t / 4)}" y2="${y(t / 4)}"/><text x="${L - 8}" y="${y(t / 4) + 4}" text-anchor="end">${(t / 4).toFixed(2)}</text>`;
  for (let t = 0; t <= 4; t++) g += `<text x="${x(xmax * t / 4)}" y="${H - B + 18}" text-anchor="middle">${fmt(Math.round(xmax * t / 4))}</text>`;
  const lines = [];
  CONDS.forEach(([c, label], ci) => {
    const pts = steps.map((st) => {
      const vals = s.runs.map(([, j]) => j.curve.find((p) => p.step === st)).filter((p) => p && p[c] != null).map((p) => p[c]);
      return vals.length ? [st, mean(vals)] : null;
    }).filter(Boolean);
    if (pts.length) lines.push({ c, label, cls: "s" + (ci + 1), pts });
  });
  // end labels: keep them from overlapping
  const ends = lines.map((l) => ({ l, y: y(l.pts[l.pts.length - 1][1]) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
  const over = ends.length ? ends[ends.length - 1].y - (T + ph - 2) : 0;
  if (over > 0) for (const e of ends) e.y -= over;
  let marks = "";
  for (const l of lines) {
    marks += `<path class="line ${l.cls}" d="${l.pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(" ")}"/>`;
    const last = l.pts[l.pts.length - 1];
    marks += `<circle class="${l.cls}" cx="${x(last[0])}" cy="${y(last[1])}" r="4"/>`;
  }
  for (const e of ends) marks += `<text class="endlabel" x="${x(e.l.pts[e.l.pts.length - 1][0]) + 10}" y="${e.y + 4}">${e.l.pts[e.l.pts.length - 1][1].toFixed(2)} ${esc(e.l.label)}</text>`;
  const ch = `<line class="chance" x1="${L}" x2="${W - R}" y1="${y(chance)}" y2="${y(chance)}"/>`;
  const legend = `<div class="legend">${lines.map((l) => `<span><span class="key ${l.cls}"></span>${esc(l.label)}</span>`).join("")}</div>`;
  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Answer accuracy against training step">${g}<line class="axis" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/>${ch}${marks}<line class="cross" x1="0" x2="0" y1="${T}" y2="${T + ph}" visibility="hidden"/><rect class="hover" x="${L}" y="${T}" width="${pw}" height="${ph}" fill="transparent"/></svg>`;
  return { html: `${legend}<div class="plot">${svg}</div>`, lines, steps, x, L, pw, xmax, W };
}

function table(runs) {
  const f = (v, d = 2) => (v == null ? "" : v.toFixed(d));
  const rows = runs.slice().sort((a, b) => a[1].meta.arm.localeCompare(b[1].meta.arm) || a[1].meta.offset_p - b[1].meta.offset_p || a[1].meta.offset_max - b[1].meta.offset_max || a[1].meta.seed - b[1].meta.seed)
    .map(([id, j]) => {
      const fi = j.final || {}, a = (c) => `<td class="num">${f(fi[c]?.acc)}</td>`;
      return `<tr><td>${esc(id)}</td><td>${esc(ARM_NAMES[j.meta.arm])}</td><td class="num">${pct(j.meta.offset_p)}</td><td class="num">${fmt(j.meta.offset_max)}</td><td class="num">${j.samples_per_offset == null ? "" : fmt(+j.samples_per_offset.toPrecision(3))}</td><td class="num">${j.meta.seed}</td>${CONDS.map(([c]) => a(c)).join("")}<td class="num">${f(fi.offset_0?.loss, 3)}</td><td class="num">${f(fi.offset_0?.seq_loss, 3)}${j.ref?.seq_bayes ? ` / ${j.ref.seq_bayes.toFixed(3)}` : ""}</td><td class="num">${f(fi.offset_heldout?.swap)}</td><td>${esc(j.state)}</td></tr>`;
    }).join("");
  return `<details><summary class="sub" style="cursor:pointer;margin-top:10px">Table of runs</summary><div class="tablewrap" style="max-height:420px"><table class="results-table"><thead><tr><th>Run</th><th>Arm</th><th class="num">Offset share</th><th class="num">Largest offset</th><th class="num">Samples per offset</th><th class="num">Seed</th>${CONDS.map(([, l]) => `<th class="num">${l}</th>`).join("")}<th class="num">Answer loss (offset 0)</th><th class="num">Markov loss / best possible</th><th class="num">Swap rate (held-out)</th><th>State</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
}

let curvePick = "";
function drawResults() {
  const all = Object.entries(state?.jobs || {}).filter(([, j]) => j.final || (j.curve && j.curve.length));
  $("results-empty").hidden = all.length > 0;
  $("charts").hidden = all.length === 0;
  if (!all.length) { $("group").innerHTML = ""; $("arm").innerHTML = ""; $("results-note").textContent = ""; return; }
  const groups = [...new Set(all.map(([, j]) => j.group))].sort();
  const keepG = groups.includes($("group").value) ? $("group").value : (localStorage.getItem("mtg-dashboard-group") || groups[0]);
  $("group").innerHTML = groups.map((g) => `<option${g === keepG ? " selected" : ""}>${esc(g)}</option>`).join("");
  const inGroup = all.filter(([, j]) => j.group === $("group").value);
  const arms = ["both", "rot", "oracle", "none"].filter((a) => inGroup.some(([, j]) => j.meta.arm === a));
  const keepA = arms.includes($("arm").value) ? $("arm").value : arms[0];
  $("arm").innerHTML = arms.map((a) => `<option value="${a}"${a === keepA ? " selected" : ""}>${ARM_NAMES[a]}</option>`).join("");
  const runs = inGroup.filter(([, j]) => j.meta.arm === $("arm").value);
  const series = seriesOf(runs), chance = 1 / (runs[0]?.[1].meta.A || 8);
  const done = runs.filter(([, j]) => j.final).length;
  $("results-note").textContent = `${done} finished run${done === 1 ? "" : "s"}` + (runs.length > done ? `, ${runs.length - done} training` : "");

  const finals = series.map((s) => ({ ...s, runs: s.runs.filter(([, j]) => j.final) })).filter((s) => s.runs.length);
  const bar = finals.length ? barChart(finals, chance) : null;
  const withCurve = series.filter((s) => s.runs.some(([, j]) => j.curve.length));
  if (!withCurve.some((s) => s.key === curvePick)) curvePick = withCurve.length ? withCurve[withCurve.length - 1].key : "";
  const cs = withCurve.find((s) => s.key === curvePick);
  const line = cs ? lineChart(cs, chance) : null;
  const condNote = runs.find(([, j]) => j.conds)?.[1].conds;
  $("charts").innerHTML =
    `<figure class="card chart"><header><h3>Answer accuracy by evaluation offsets</h3><span class="variant">${esc(ARM_NAMES[$("arm").value])}, end of training</span></header>`
    + `<p class="sub">Bars: mean over seeds. Dots: individual seeds. A model that reads the rotation as "one turn further" scores the same in all four groups.</p>`
    + (bar ? bar.html : `<p class="pending">No run of this arm has finished yet.</p>`)
    + (condNote && finals.length > 1 && new Set(finals.map((s) => s.o)).size === 1 ? `<p class="sub">Trained offsets: ${esc(condNote.offset_train || "")}. Held-out: ${esc(condNote.offset_heldout || "none")}. Past training: ${esc(condNote.offset_extrap || "")}.</p>` : "")
    + table(runs) + `</figure>`
    + `<figure class="card chart"><header><h3>Answer accuracy during training</h3><span class="variant">mean over seeds</span><span class="spacer"></span>`
    + (withCurve.length > 1 ? `<label class="sub">Offset share <select id="curve-pick" style="width:auto;padding:3px 6px">${withCurve.map((s) => `<option value="${esc(s.key)}"${s.key === curvePick ? " selected" : ""}>${esc(s.label)}</option>`).join("")}</select></label>` : cs ? `<span class="variant">${esc(cs.label)} offset share</span>` : "")
    + `</header>` + (line ? line.html : `<p class="pending">No evaluation reported yet.</p>`) + `</figure>`;

  if (bar) $("charts").querySelectorAll(".bar").forEach((el) => {
    el.addEventListener("mousemove", (ev) => tip(ev, bar.hits[+el.dataset.hit]));
    el.addEventListener("mouseleave", (ev) => tip(ev, ""));
  });
  const pick = $("curve-pick");
  if (pick) pick.addEventListener("change", () => { curvePick = pick.value; drawResults(); });
  if (line) {
    const svg = $("charts").querySelectorAll("svg")[bar ? 1 : 0], cross = svg.querySelector(".cross"), hover = svg.querySelector(".hover");
    hover.addEventListener("mousemove", (ev) => {
      const box = svg.getBoundingClientRect(), vx = (ev.clientX - box.left) * line.W / box.width;
      const want = (vx - line.L) / line.pw * line.xmax;
      const st = line.steps.reduce((a, b) => (Math.abs(b - want) < Math.abs(a - want) ? b : a));
      cross.setAttribute("x1", line.x(st)); cross.setAttribute("x2", line.x(st)); cross.setAttribute("visibility", "visible");
      tip(ev, `<div class="tt-head">step ${fmt(st)}</div>` + line.lines.map((l) => {
        const p = l.pts.find((q) => q[0] === st);
        return p ? `<div class="tt-row"><span class="key ${l.cls}"></span><b>${p[1].toFixed(3)}</b><span>${esc(l.label)}</span></div>` : "";
      }).join(""));
    });
    hover.addEventListener("mouseleave", (ev) => { cross.setAttribute("visibility", "hidden"); tip(ev, ""); });
  }
}
$("group").addEventListener("change", () => { localStorage.setItem("mtg-dashboard-group", $("group").value); drawResults(); });
$("arm").addEventListener("change", drawResults);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawResults);

// ------------------------------------------------------------------------------------------ Attention tab
// One table per run: heads down, answers across, each cell the attention that head gives the correct marked token
// from the position that predicts that answer.  Cell colour is one hue from the surface (0) to full (1).
const ROLE_NAMES = {
  correct: "Correct marked token", prev_mark: "Marked token of the previous answer", next_mark: "Marked token of the next answer",
  other_marks: "Other marked tokens", self: "The position itself", sep: "Separator |", answers: "Earlier answer tokens",
  recent: "Last Markov tokens", markov: "Other Markov tokens",
};
const attCache = new Map(), attHead = new Map();     // run id -> attention file (or a Promise of it); run id -> "layer,head"
function attData(id) {
  if (!attCache.has(id)) {
    attCache.set(id, request(`/api/attention?id=${encodeURIComponent(id)}`).then((d) => { attCache.set(id, d); drawAttention(); return d; })
      .catch((e) => { attCache.set(id, { error: e.message }); drawAttention(); }));
  }
  const d = attCache.get(id);
  return d instanceof Promise ? null : d;
}
const heat = (v) => `background:color-mix(in oklab, var(--heat) ${(Math.max(0, Math.min(1, v)) * 100).toFixed(1)}%, var(--surface-2))`;
const cell = (v, hit, extra = "") => `<td class="heat${v > 0.55 ? " hot" : ""}${v < 0.05 ? " faint" : ""}" style="${heat(v)}"${hit == null ? "" : ` data-hit="${hit}"`}${extra}>${v.toFixed(2)}</td>`;

function attCard(id, cond, measure) {
  const j = state.jobs[id], d = attData(id), what = runWhat(j.meta);
  const head = `<figure class="card chart"><header><h3>${esc(what)}</h3></header><p class="sub mono">${esc(id)}</p>`;
  if (!d) return { html: head + `<p class="pending">Loading…</p></figure>`, hits: [] };
  const c = d.conds && d.conds[cond];
  if (d.error || !c) return { html: head + `<p class="pending">${esc(d.error || "This run was not measured at these offsets.")}</p></figure>`, hits: [] };
  const grid = measure === "top" ? c.top : c.share.correct, nL = grid.length, nH = grid[0].length, J = grid[0][0].length;
  const hits = [];
  // the head whose roles are listed underneath: the one picked by a click, else the one that looks at the correct token most
  let pick = attHead.get(id);
  if (!pick) {
    let best = -1;
    for (let l = 0; l < nL; l++) for (let h = 0; h < nH; h++) { const m = mean(c.share.correct[l][h]); if (m > best) { best = m; pick = `${l},${h}`; } }
  }
  const [pl, ph] = pick.split(",").map(Number);
  const cols = Array.from({ length: J }, (_, a) => `<th class="num">${a + 1}</th>`).join("");
  let rows = `<tr class="accrow"><th>Answer accuracy</th>${c.acc_by_index.map((v) => `<td class="num">${v.toFixed(2)}</td>`).join("")}</tr>`;
  for (let l = 0; l < nL; l++) for (let h = 0; h < nH; h++) {
    rows += `<tr class="headrow${l === pl && h === ph ? " picked" : ""}${h === 0 && l ? " newlayer" : ""}" data-head="${l},${h}" tabindex="0"><th>Layer ${l + 1} · head ${h + 1}</th>`
      + grid[l][h].map((v, a) => {
        const rest = d.roles.filter((r) => r !== "correct").map((r) => [r, c.share[r][l][h][a]]).sort((x, y) => y[1] - x[1]).slice(0, 3);
        hits.push(`<div class="tt-head">Layer ${l + 1} · head ${h + 1}, predicting answer ${a + 1}</div>`
          + `<div class="tt-row"><b>${c.share.correct[l][h][a].toFixed(3)}</b><span>of its attention is on the correct marked token</span></div>`
          + `<div class="tt-row"><b>${c.top[l][h][a].toFixed(3)}</b><span>of sequences: the correct token gets the most attention</span></div>`
          + rest.filter(([, v2]) => v2 >= 0.005).map(([r, v2]) => `<div class="tt-row"><b>${v2.toFixed(3)}</b><span>${esc(roleName(r, d))}</span></div>`).join(""));
        return cell(v, hits.length - 1);
      }).join("") + `</tr>`;
  }
  const roleRows = d.roles.map((r) => `<tr><th>${esc(roleName(r, d))}</th>${c.share[r][pl][ph].map((v) => cell(v)).join("")}</tr>`).join("");
  const ck = d.checkpoint || {}, even = 1 / (d.L + 1 + (J - 1) / 2);
  const where = ck.wandb_artifact ? `Model on W&B: <code>${esc(ck.wandb_artifact)}</code>.`
    : `Model not uploaded to W&B${ck.wandb_error ? ` (${esc(ck.wandb_error)})` : ""}; saved where it was trained, at <code>${esc(ck.file || "")}</code>.`;
  return { hits, html: head
    + `<p class="sub">${measure === "top" ? "Share of sequences in which the correct marked token gets the head's largest attention weight" : "Mean share of the head's attention that is on the correct marked token"}, from the position that predicts each answer. A head that spread its attention evenly would give any one token about ${even.toFixed(3)}.</p>`
    + `<div class="tablewrap heatwrap"><table class="heatmap"><thead><tr><th>Answer</th>${cols}</tr></thead><tbody>${rows}</tbody></table></div>`
    + `<p class="panel">Layer ${pl + 1} · head ${ph + 1}: where its attention goes</p><p class="sub">Mean share by kind of token; each column adds to 1. Click a head above to list another.</p>`
    + `<div class="tablewrap heatwrap"><table class="heatmap roles"><thead><tr><th>Answer</th>${cols}</tr></thead><tbody>${roleRows}</tbody></table></div>`
    + `<p class="sub">${fmt(d.n_seq)} sequences. ${where}</p></figure>` };
}
function roleName(r, d) {
  if (r === "recent") return `Last ${d.k} Markov tokens`;
  if (r === "self") return "The position itself (| or the previous answer)";
  return ROLE_NAMES[r] || r;
}

function drawAttention() {
  if (!state) return;
  const runs = Object.entries(state.jobs).filter(([, j]) => j.attention)
    .sort((a, b) => a[1].group.localeCompare(b[1].group) || a[1].meta.arm.localeCompare(b[1].meta.arm) || a[1].meta.offset_p - b[1].meta.offset_p || a[1].meta.seed - b[1].meta.seed);
  $("att-empty").hidden = runs.length > 0;
  $("att-charts").hidden = runs.length === 0;
  document.querySelector("#panel-attention .filters").hidden = runs.length === 0;
  if (!runs.length) return;
  const ids = runs.map(([id]) => id);
  const label = ([id, j]) => `${runWhat(j.meta)} · ${j.meta.steps.toLocaleString("en-US")} steps` + (j.meta.offset_p > 0 ? ` · offsets 1 to ${fmt(j.meta.offset_max)}` : "");
  const fill = (el, first, keep) => { el.innerHTML = first + runs.map((r) => `<option value="${esc(r[0])}"${r[0] === keep ? " selected" : ""}>${esc(label(r))}</option>`).join(""); };
  const run = ids.includes($("att-run").value) ? $("att-run").value : (ids.includes(localStorage.getItem("mtg-dashboard-att-run")) ? localStorage.getItem("mtg-dashboard-att-run") : ids[0]);
  fill($("att-run"), "", run);
  const other = ids.includes($("att-other").value) && $("att-other").value !== run ? $("att-other").value : "";
  fill($("att-other"), `<option value="">Nothing</option>`, other);
  const shown = [run, other].filter(Boolean);
  const conds = CONDS.filter(([c]) => shown.some((id) => state.jobs[id].attention.conds.includes(c)));
  const cond = conds.some(([c]) => c === $("att-cond").value) ? $("att-cond").value : conds[0][0];
  $("att-cond").innerHTML = conds.map(([c, l]) => `<option value="${c}"${c === cond ? " selected" : ""}>${l}</option>`).join("");
  const cards = shown.map((id) => attCard(id, cond, $("att-measure").value));
  $("att-charts").className = "charts" + (shown.length === 1 ? " one" : "");
  $("att-charts").innerHTML = cards.map((c) => c.html).join("");
  $("att-charts").querySelectorAll("figure").forEach((fig, i) => {
    fig.querySelectorAll("td[data-hit]").forEach((el) => {
      el.addEventListener("mousemove", (ev) => tip(ev, cards[i].hits[+el.dataset.hit]));
      el.addEventListener("mouseleave", (ev) => tip(ev, ""));
    });
    fig.querySelectorAll("tr.headrow").forEach((tr) => {
      const choose = () => { attHead.set(shown[i], tr.dataset.head); tip(null, ""); drawAttention(); };
      tr.addEventListener("click", choose);
      tr.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); choose(); } });
    });
  });
}
$("att-run").addEventListener("change", () => { localStorage.setItem("mtg-dashboard-att-run", $("att-run").value); drawAttention(); });
["att-other", "att-cond", "att-measure"].forEach((id) => $(id).addEventListener("change", drawAttention));

// ------------------------------------------------------------------------------------------ start
(async function start() {
  restoreSettings();
  try {
    const s = await request("/api/state");
    pods = s.pods; unlocked = new Set(s.unlocked); ownPods = s.own_pods;
    state = { pods: [], jobs: s.jobs, finish: s.finish, running: false, stalled: false, error: "", time: "" };
    if (s.task.running) pollTask();
  } catch (e) { say("pod-msg", "The dashboard server is not answering: " + e.message, "bad"); }
  pickSlot(Math.max(0, pods.findIndex((p) => p.host)));
  const tab = localStorage.getItem("mtg-dashboard-tab");
  showTab(TABS.includes(tab) ? tab : (pods.some((p) => p.host) ? "experiment" : "pod"));
  drawAll();
  schedule();
})();
