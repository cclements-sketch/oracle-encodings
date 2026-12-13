// Maze graft dashboard: page logic.  No dependencies; talks to server.py on the same origin.
"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const ACTIVE = ["testing", "dataset", "training", "evaluating"];
const STATE_LABEL = {
  queued: "Queued", testing: "Checking code", dataset: "Building dataset", training: "Training",
  evaluating: "Scoring checkpoints", done: "Done",
};
const START_LABEL = { ae: "<ADJLIST_END>", oe: "<ORIGIN_END>", as: "<ADJLIST_START>" };
// The model's positional embedding (train.py --pos_emb), as server.py names it: what a run id carries for it
// (nothing for the standard model) and how the page calls it.
const POS_SHORT = { standard: "", rope1d: "rope1d", rope2d: "rope2d", "rope2d-seq": "rope2dseq" };
const POS_LABEL = { standard: "learned absolute positions", rope1d: "1D RoPE (sequence index)", rope2d: "2D RoPE (row, column)", "rope2d-seq": "2D RoPE + sequence index" };
const posNote = (pos) => (pos && pos !== "standard" ? `, ${POS_LABEL[pos] || pos}` : "");

let codes = [];        // experiments found in maze/core/codes_*.py
let jobs = {};         // id -> job view from the server
let pod = null;        // last /api/sync answer: .pods has one entry per pod with an address, the rest is all of them together
let podsCfg = [];      // the pod slots (server.py load_pods): one {host, port, user, key} per slot, host "" = unused
let slot = 0;          // the slot shown on the Pod tab
const slotKind = {};   // slot -> "ok" | "bad" | "busy": the colour of its dot
const hasPods = () => podsCfg.some((p) => p.host);
const podLabel = (i) => `Pod ${i + 1}`;
const podList = (ps) => ps.map((p) => podLabel(p.pod)).join(", ");
const readyPods = () => (pod && pod.pods ? pod.pods.filter((p) => p.reachable && p.setup) : []);
let pollTimer = null;
let datasets = [];     // server.py dataset_check(): per training setup, the dataset fingerprints of its runs

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}
function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}
async function request(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  let res;
  try { res = await fetch(path, opt); } catch (e) {
    throw new Error("The dashboard server is not answering. Is server.py still running?");
  }
  const data = await res.json();
  if (!res.ok) {
    const err = new Error(data.error || "Request failed");
    err.needPassphrase = data.need === "passphrase";
    err.pod = data.pod;        // whose key is locked
    throw err;
  }
  return data;
}
// Any call can come back "the ssh key is locked".  Then ask for the passphrase and run the call again.
// quiet: for automatic refreshes after the user has already said Cancel -- do not ask again.
// Each pod has its own passphrase (pods that use the same key file share one), so one call may ask several times.
let declined = false;
let unlocked = new Set();      // pods whose passphrase the server holds
async function api(path, body, { quiet = false } = {}) {
  for (let asked = 0; ; asked++) {
    try { return await request(path, body); } catch (e) {
      if (!e.needPassphrase || (quiet && declined) || asked >= 2 * podsCfg.length) throw e;
      await unlock(e.message, e.pod);
    }
  }
}
function unlock(why, forPod) {
  const at = Number.isInteger(forPod) ? forPod : slot;
  $("unlock-title").textContent = `SSH key passphrase for pod ${at + 1}`;
  const dlg = $("unlock");
  if (dlg.open) return Promise.reject(new Error("Waiting for the passphrase."));
  $("unlock-why").textContent = why;
  $("unlock-pass").value = "";
  say("unlock-msg", "");
  dlg.showModal();
  $("unlock-pass").focus();
  return new Promise((resolve, reject) => {
    const form = $("unlock-form"), cancel = $("unlock-cancel");
    const done = (fn, arg) => {
      form.removeEventListener("submit", submit); cancel.removeEventListener("click", stop);
      dlg.removeEventListener("cancel", stop); dlg.close(); fn(arg);
    };
    const stop = () => {
      declined = true; setPodState("bad", "SSH key locked");
      const err = new Error("The ssh key needs its passphrase. Use Refresh, or Save and test on the Pod tab, to enter it.");
      err.needPassphrase = true;
      done(reject, err);
    };
    const submit = async (ev) => {
      ev.preventDefault();
      $("unlock-ok").disabled = true;
      say("unlock-msg", "Checking…");
      try {
        unlocked = new Set((await request("/api/passphrase", { passphrase: $("unlock-pass").value, pod: at })).unlocked);
        declined = false; renderSlots();
        done(resolve);
      } catch (e) {
        say("unlock-msg", e.message, "bad");
        $("unlock-pass").select();
      }
      $("unlock-ok").disabled = false;
    };
    form.addEventListener("submit", submit); cancel.addEventListener("click", stop); dlg.addEventListener("cancel", stop);
  });
}
function say(id, text, kind = "") { const m = $(id); m.textContent = text; m.className = "msg " + kind; }
const pct = (v) => (v * 100).toFixed(1) + "%";
const num = (v) => Number(v).toLocaleString("en-US");

// ------------------------------------------------------------------------------------- tabs
const TABS = ["pod", "select", "runs", "results"];
function showTab(name) {
  for (const t of TABS) {
    $("tab-" + t).setAttribute("aria-selected", String(t === name));
    $("panel-" + t).hidden = t !== name;
  }
  history.replaceState(null, "", "#" + name);
  if (name === "results") renderResults();      // charts measure nothing, but keep them fresh
  if (name === "select") renderSelect();
  if (name !== "pod") sync();
}
for (const t of TABS) $("tab-" + t).addEventListener("click", () => showTab(t));

// ------------------------------------------------------------------------------------- pod tab
function setPodState(kind, text) {
  $("podstate").className = "podstate " + kind;
  $("podstate-text").textContent = text;
}
function fillConfig(cfg) {
  for (const k of ["host", "port", "user", "key"]) $(k).value = cfg[k] || "";
}
// one button per pod slot; the form below it edits the slot that is pressed
function renderSlots() {
  const box = $("podpick");
  box.replaceChildren();
  podsCfg.forEach((p, i) => {
    const b = el("button", {
      type: "button", class: "slot " + (p.host ? (slotKind[i] || "") : "empty"), "aria-pressed": String(i === slot),
      title: p.host ? `${p.user ? p.user + "@" : ""}${p.host}${p.port ? " port " + p.port : ""}` : "No address yet",
    }, el("span", { class: "dot" }), el("span", { text: podLabel(i) }));
    b.addEventListener("click", () => showSlot(i));
    box.append(b);
  });
  const used = !!(podsCfg[slot] && podsCfg[slot].host);
  $("btn-save").textContent = `Save and test pod ${slot + 1}`;
  $("btn-remove").hidden = !used;
  $("btn-forget").hidden = !unlocked.has(slot);
  $("btn-forget").textContent = `Forget pod ${slot + 1}'s passphrase`;
  $("btn-setup-one").textContent = `Set up pod ${slot + 1} only`;
  $("btn-setup-one").hidden = !used || podsCfg.filter((p) => p.host).length < 2;
}
function showSlot(i) {
  slot = i;
  fillConfig(podsCfg[i] || {});
  $("paste").value = "";
  say("pod-msg", "");
  renderSlots();
}
$("paste").addEventListener("input", () => {
  // "ssh root@1.2.3.4 -p 22045 -i ~/.ssh/id_ed25519" -> the four fields
  const tok = $("paste").value.trim().match(/"[^"]*"|\S+/g) || [];
  for (let i = 0; i < tok.length; i++) {
    const t = tok[i].replace(/^"|"$/g, "");
    if (t === "-p" && tok[i + 1]) $("port").value = tok[++i];
    else if (t === "-i" && tok[i + 1]) $("key").value = tok[++i].replace(/^"|"$/g, "");
    else if (t.startsWith("-") || t === "ssh") continue;
    else if (t.includes("@")) { [$("user").value, $("host").value] = t.split("@"); }
    else if (i > 0 && !tok[i - 1].startsWith("-")) $("host").value = t;
  }
});
$("btn-save").addEventListener("click", async () => {
  const at = slot;
  const cfg = { pod: at, host: $("host").value, port: $("port").value, user: $("user").value, key: $("key").value };
  if (!cfg.host.trim()) { say("pod-msg", "Fill in the host first.", "bad"); return; }
  say("pod-msg", "Connecting…");
  setPodState("busy", "Connecting…");
  let saved = false;
  try {
    const r = await api("/api/config", cfg);
    podsCfg = r.pods; unlocked = new Set(r.unlocked);
    saved = true;
    slotKind[at] = "busy"; renderSlots();
    const t = await api("/api/test", { pod: at });
    const gpu = t.gpu.join(", ") || "no GPU reported";
    say("pod-msg", `${podLabel(at)} is connected: ${t.hostname} (${gpu}). ` +
      (t.setup ? "It is set up." : "Next: set it up."), "ok");
    slotKind[at] = "ok";
  } catch (e) {
    say("pod-msg", e.message, "bad");
    if (saved) slotKind[at] = "bad";
  }
  renderSlots();
  sync();     // the header counts every pod
});
$("btn-remove").addEventListener("click", async () => {
  if (!confirm(`Forget pod ${slot + 1}'s address? The pod itself is not touched: anything running on it keeps running.`)) return;
  try {
    const r = await api("/api/config", { pod: slot, host: "" });
    podsCfg = r.pods; unlocked = new Set(r.unlocked);
    delete slotKind[slot];
    showSlot(slot);
    say("pod-msg", `${podLabel(slot)} removed.`);
    sync();
  } catch (e) { say("pod-msg", e.message, "bad"); }
});
$("btn-forget").addEventListener("click", async () => {
  try { unlocked = new Set((await request("/api/passphrase", { pod: slot })).unlocked); } catch (e) { say("pod-msg", e.message, "bad"); return; }
  renderSlots();
  say("pod-msg", `Pod ${slot + 1}'s passphrase forgotten. You will be asked again next time that pod is contacted.`);
});
async function setUp(only) {       // only: one slot, or undefined for every pod with an address
  try {
    await api("/api/setup", { wandb_key: $("wandb").value, ...(only === undefined ? {} : { pods: [only] }) });
    $("wandb").value = "";
    watchTask();
  } catch (e) { say("setup-msg", e.message, "bad"); }
}
$("btn-setup").addEventListener("click", () => setUp());
$("btn-setup-one").addEventListener("click", () => setUp(slot));
async function watchTask() {
  let t;
  try { t = await api("/api/task"); } catch (e) { say("setup-msg", e.message, "bad"); return; }
  renderTask(t);
  if (t.running) setTimeout(watchTask, 1500);
  else sync();
}
function renderTask(t) {
  if (!t.name) return;
  const log = $("setup-log");
  log.hidden = false;
  log.textContent = t.lines.join("\n");
  log.scrollTop = log.scrollHeight;
  $("btn-setup").disabled = $("btn-setup-one").disabled = t.running;
  if (t.running) say("setup-msg", "Setting up…");
  else say("setup-msg", t.ok ? "Setup finished. Go to Select." : "Setup failed. See the log below.", t.ok ? "ok" : "bad");
}

// ------------------------------------------------------------------------------------- select tab
// Which experiments are ticked, and the settings, are remembered in this browser between visits.
const SETTING_IDS = ["grid", "seed", "epochs", "n_mazes", "ckpt_every", "mode", "path_len", "pos"];
let picked = new Set();
let starts = {};       // code name -> "Graft starts at" choice made in its row (ae | oe | as)
function remember() {
  try {
    const keep = { picked: [...picked], baseline: $("baseline").checked, starts };
    for (const id of SETTING_IDS) keep[id] = $(id).value;
    localStorage.setItem("maze-dashboard-selection", JSON.stringify(keep));
  } catch (e) { /* storage unavailable: the selection just lasts until the page is closed */ }
}
function recall() {
  try {
    const keep = JSON.parse(localStorage.getItem("maze-dashboard-selection") || "null");
    if (!keep) return;
    const runnable = new Set(codes.filter((c) => c.wired).map((c) => c.name));
    picked = new Set((keep.picked || []).filter((n) => runnable.has(n)));
    if (keep.starts && typeof keep.starts === "object") starts = { ...keep.starts };
    for (const id of SETTING_IDS) if (keep[id] !== undefined && keep[id] !== "") $(id).value = keep[id];
    $("baseline").checked = keep.baseline !== false;
  } catch (e) { /* ignore a damaged entry */ }
}
// the starts a code can be run with (server.py discover_codes: ["ae", "oe"], solpath / solmem ["as"]) and the one chosen in its row
const startsFor = (code) => (codes.find((c) => c.name === code) || {}).starts || ["ae", "oe"];
const startOf = (code) => startsFor(code).includes(starts[code]) ? starts[code] : startsFor(code)[0];
function settings() {
  return {
    codes: codes.filter((c) => picked.has(c.name)).map((c) => c.name),
    grid: +$("grid").value, seed: +$("seed").value, epochs: +$("epochs").value,
    n_mazes: +$("n_mazes").value, ckpt_every: +$("ckpt_every").value,
    mode: $("mode").value, baseline: $("baseline").checked,
    path_len: Math.max(0, Math.floor(+$("path_len").value || 0)),    // L of the length-generalisation experiment; 0 = off
    pos: POS_SHORT[$("pos").value] === undefined ? "standard" : $("pos").value,   // positional embedding of every run
    starts: Object.fromEntries(codes.map((c) => [c.name, startOf(c.name)])),
  };
}
// run ids, as server.py builds them
const groupOf = (s) => `g${s.grid}-s${s.seed}-n${s.n_mazes}-e${s.epochs}` + (s.path_len ? `-L${s.path_len}` : "")
  + (POS_SHORT[s.pos] ? `-${POS_SHORT[s.pos]}` : "");
const shortOnly = (L) => (L ? `, solutions shorter than ${L} cells` : "");
const runId = (s, code) => code === "base" ? `${groupOf(s)}-base` : `${groupOf(s)}-${code}-${s.mode}-${s.starts[code]}`;
// a run known only from this computer's saved results counts if it finished; anything else there is stale
const kindOf = (j) => !j || (!j.on_pod && j.state !== "done") ? "none"
  : ACTIVE.includes(j.state) ? "active" : j.state.startsWith("failed") ? "failed" : j.state;
function statusBadge(j) {
  const k = kindOf(j);
  if (k === "none") return el("span", { class: "muted", text: "Not run" });
  const label = k === "failed" ? "Failed" : (STATE_LABEL[j.state] || j.state);
  return el("span", { class: "state " + k, text: label });
}
const willSkip = (j) => ["done", "active", "queued"].includes(kindOf(j));      // same rule as launch() in server.py

function renderSelect() {
  const s = settings();
  const body = $("codes").tBodies[0];
  body.replaceChildren();
  for (const c of codes) {
    const box = el("input", { type: "checkbox", "aria-label": "Select " + c.name });
    box.checked = picked.has(c.name);
    box.disabled = !c.wired;
    const toggle = (on) => { on ? picked.add(c.name) : picked.delete(c.name); remember(); renderSelect(); };
    box.addEventListener("change", () => toggle(box.checked));
    const startSel = el("select", { "aria-label": "Graft starts at, for " + c.name });
    for (const st of startsFor(c.name)) startSel.append(el("option", { value: st, text: START_LABEL[st] }));
    startSel.value = startOf(c.name);
    startSel.disabled = !c.wired;
    startSel.addEventListener("change", () => { starts[c.name] = startSel.value; remember(); renderSelect(); });
    const row = el("tr", { class: (c.wired ? "" : "off") + (picked.has(c.name) ? " picked" : "") },
      el("td", {}, box),
      el("td", {}, el("span", { class: "name", text: c.name })),
      el("td", { class: "desc", text: c.wired ? c.summary
        : "Not listed in GRAFT_CODES in maze/core/train.py, so the trainer will not accept it yet." }),
      el("td", { class: "file", text: c.file.replace("maze/core/", "") }),
      el("td", { class: "start" }, startSel),
      el("td", {}, c.wired ? statusBadge(jobs[runId(s, c.name)]) : el("span", { class: "muted", text: "Unavailable" })));
    if (c.wired) row.addEventListener("click", (ev) => { if (ev.target !== box && !startSel.contains(ev.target)) toggle(!picked.has(c.name)); });
    body.append(row);
  }
  $("codes").hidden = !codes.length;
  $("codes-empty").hidden = !!codes.length;
  const runnable = codes.filter((c) => c.wired);
  $("pick-count").textContent = `${picked.size} of ${runnable.length} selected`;
  $("pick-toggle").checked = runnable.length > 0 && picked.size === runnable.length;
  $("pick-toggle").indeterminate = picked.size > 0 && picked.size < runnable.length;

  // run plan: what Run would queue, and what the pod already has
  const base = jobs[runId(s, "base")];
  $("baseline-status").textContent = kindOf(base) === "none" ? "not trained yet"
    : willSkip(base) ? `already ${kindOf(base) === "done" ? "trained" : "under way"}, will be reused` : "will be retrained";
  const rows = [];
  if (s.baseline) rows.push({ what: "Ungrafted baseline" + shortOnly(s.path_len) + posNote(s.pos), j: base });
  for (const name of s.codes) rows.push({ what: `${name}, ${s.mode}, from ${START_LABEL[s.starts[name]]}` + shortOnly(s.path_len) + posNote(s.pos), j: jobs[runId(s, name)] });
  const plan = $("plan");
  plan.replaceChildren();
  let toRun = 0;
  for (const r of rows) {
    const skip = willSkip(r.j), k = kindOf(r.j);
    if (!skip) toRun++;
    const verdict = skip ? (k === "done" ? "already done, skipped" : "already under way, skipped")
      : k === "failed" ? "failed before, will retry" : "will run";
    plan.append(el("li", { class: skip ? "skip" : "" }, el("span", { class: "what", text: r.what }), el("span", { class: "verdict", text: verdict })));
  }
  if (!rows.length) plan.append(el("li", { class: "skip", text: "Nothing selected. Tick one or more experiments above." }));
  const perEpoch = Math.max(0, Math.floor((s.n_mazes - 100) / 256));   // train.py: val_size 100, batch 256, drop_last
  const nReady = readyPods().length;
  $("steps-hint").textContent = (s.path_len
    ? `At most ${num(perEpoch * s.epochs)} training steps per run (batch size 256), and in fact fewer: only the mazes with a solution shorter than ${s.path_len} cells are trained on (the run's train.log says how many). Raise Training mazes or Epochs to make up for it. `
    : `${num(perEpoch * s.epochs)} training steps per run (batch size 256). `)
    + (s.pos !== "standard" ? `Every run uses ${POS_LABEL[s.pos]} instead of learned absolute positions, the baseline included; these runs have run ids and a baseline of their own. ` : "")
    + (nReady > 1
    ? `The runs are spread over the ${nReady} pods that are set up: one run per pod, a second one only when there are more runs than pods. A pod trains its runs one after another.`
    : "Runs train one after another.");
  $("btn-launch").textContent = toRun ? `Run ${toRun} on pod` : "Run selected on pod";
  $("btn-launch").disabled = toRun === 0;
}
function pick(names) { picked = new Set(names); remember(); renderSelect(); }
const runnableNames = () => codes.filter((c) => c.wired).map((c) => c.name);
$("btn-pick-all").addEventListener("click", () => pick(runnableNames()));
$("btn-pick-none").addEventListener("click", () => pick([]));
$("btn-pick-new").addEventListener("click", () => {
  const s = settings();
  pick(runnableNames().filter((n) => !willSkip(jobs[runId(s, n)])));
});
$("pick-toggle").addEventListener("change", () => pick($("pick-toggle").checked ? runnableNames() : []));
for (const id of [...SETTING_IDS, "baseline"]) $(id).addEventListener("input", () => { remember(); renderSelect(); });

$("btn-launch").addEventListener("click", async () => {
  $("btn-launch").disabled = true;
  say("launch-msg", "Queueing…");
  try {
    const r = await api("/api/launch", settings());
    const parts = [];
    if (r.queued.length) parts.push(`Queued ${r.queued.length} run${r.queued.length === 1 ? "" : "s"} on ${r.pods.length === 1 ? podLabel(r.pods[0]).toLowerCase() : r.pods.length + " pods"}.`);
    if (r.skipped.length) parts.push(`${r.skipped.length} already done or in progress.`);
    say("launch-msg", "");
    say("runs-msg", parts.join(" ") || "Nothing to queue.", "ok");
    showTab("runs");
  } catch (e) { say("launch-msg", e.message, "bad"); renderSelect(); }
});

// ------------------------------------------------------------------------------------- runs tab
$("btn-refresh").addEventListener("click", () => sync(false));
$("btn-stop").addEventListener("click", async () => {
  if (!confirm("Cancel the runs in progress and clear the queue on every pod? Finished runs are kept, and the pods stay on.")) return;
  try { await api("/api/stop", {}); say("runs-msg", ""); } catch (e) { say("runs-msg", e.message, "bad"); }
  sync();
});
$("btn-resume").addEventListener("click", async () => {
  try { await api("/api/resume", {}); } catch (e) { say("runs-msg", e.message, "bad"); }
  sync();
});

// "When the runs finish".  download-stop is done by server.py, upload-terminate by the pod itself.
let finish = null;
const FINISH_EXPLAIN = {
  "none": () => "The pods keep running (and billing) until you stop them.",
  "download-stop": (f) => `Each pod is saved and stopped as soon as its own runs have finished. Saved to ${f.dir}, one folder per run. server.py on this computer does this, so keep it running and the computer awake; the page itself can be closed. The pod is stopped, not deleted: /workspace is kept (RunPod still bills its storage), installed packages are not, so run Set up pod again after restarting it.`,
  "upload-terminate": () => "Each pod does this itself when its own runs have finished, so your computer can be off. Each finished run is uploaded to your W&B project maze-dashboard-results and read back to check it. Only then is the pod terminated, which deletes the pod and everything on it, including the generated maze dataset. If the upload fails or cannot be checked, the pod is stopped instead and the results stay on /workspace. Afterwards use Get results from W&B below. The free W&B plan has a storage limit, so leave the model files out if you run many experiments.",
};
function renderFinish(f) {
  if (!f) return;
  finish = f;
  $("finish-mode").value = f.mode;
  $("finish-models").checked = f.models;
  $("finish-online").checked = f.train_online;
  for (const n of document.querySelectorAll(".finish-dir")) n.textContent = f.dir;
  $("finish-explain").textContent = FINISH_EXPLAIN[f.mode](f);
  $("btn-save-now").disabled = $("btn-stop-pod").disabled = $("btn-wandb-fetch").disabled = f.busy;
  // the pod can only upload with a key, and only shuts itself down if it was told to
  let warn = "";
  if (f.mode === "upload-terminate") {
    const ready = readyPods();
    const noKey = ready.filter((p) => !p.wandb_key), unsent = ready.filter((p) => !p.pod_conf.includes("MODE=upload-terminate"));
    if (noKey.length) warn = `${podList(noKey)} ${noKey.length === 1 ? "has" : "have"} no W&B key, so ${noKey.length === 1 ? "it" : "they"} cannot upload and would stop instead of terminating. Run Set up on the Pod tab with your key.`;
    else if (unsent.length) warn = `${podList(unsent)} ${unsent.length === 1 ? "has" : "have"} not received this setting yet. Change it again or start runs to send it.`;
  }
  if (f.push_error) warn = "Saved here, but " + f.push_error + ". It is sent again when you start runs.";
  $("finish-warn").textContent = warn;
  $("finish-warn").hidden = !warn;
  let text = f.message, kind = f.phase === "error" ? "bad" : (f.phase === "stopped" || f.phase === "saved") ? "ok" : "";
  if (!f.busy && (f.phase === "idle" || f.phase === "waiting")) {
    kind = "";
    text = f.mode !== "download-stop" ? "" : f.armed ? (f.message || "Waiting for the runs to finish.")
      : "Nothing is running. This takes effect for the next runs you start.";
  }
  say("finish-msg", text, kind);
}
async function setFinish() {
  const mode = $("finish-mode").value;
  if (mode === "upload-terminate" && (!finish || finish.mode !== mode) && !confirm(
    "When its runs finish, each pod will upload its results to Weights & Biases and then TERMINATE itself. " +
    "Terminating deletes the pod and everything on it. Continue?")) { renderFinish(finish); return; }
  try {
    renderFinish(await api("/api/finish", { mode, models: $("finish-models").checked, train_online: $("finish-online").checked }));
    sync();
  } catch (e) { renderFinish(finish); say("finish-msg", e.message, "bad"); }
}
for (const id of ["finish-mode", "finish-models", "finish-online"]) $(id).addEventListener("change", setFinish);
async function finishNow(stop) {
  const going = pod && (pod.running || pod.queue.length);
  if (stop && !confirm(going
    ? "Runs are still going. Stopping every pod now ends them; unfinished runs are lost. Save what is finished and stop every pod?"
    : "Save the results to Downloads and stop every pod?")) return;
  try {
    renderFinish(await api("/api/finish/now", { stop, force: stop }));
    sync();
  } catch (e) { say("finish-msg", e.message, "bad"); }
}
$("btn-save-now").addEventListener("click", () => finishNow(false));
$("btn-stop-pod").addEventListener("click", () => finishNow(true));
$("btn-wandb-fetch").addEventListener("click", async () => {
  try {
    renderFinish(await api("/api/wandb/fetch", { key: $("wandb-fetch-key").value }));
    $("wandb-fetch-key").value = "";
    watchFinish();
  } catch (e) { say("finish-msg", e.message, "bad"); }
});
async function watchFinish() {      // the pod may be gone, so poll the server directly rather than sync()
  let s;
  try { s = await api("/api/state"); } catch (e) { return; }
  renderFinish(s.finish);
  if (s.finish.busy) { setTimeout(watchFinish, 2000); return; }
  if (!pod) datasets = s.datasets || [];
  jobs = { ...s.jobs, ...Object.fromEntries(Object.entries(jobs).filter(([, j]) => j.on_pod)) };
  renderSelect(); renderResults();
}

// Runs are only comparable if they trained on the same mazes.  Every pod builds its own copy of the dataset,
// so the fingerprints the pods report are compared here: one line per training setup.
function renderDataCheck() {
  const box = $("data-check");
  const where = (runs) => runs.map((r) => (r.pod === null || r.pod === undefined ? "" : podLabel(r.pod) + " ") + r.id.replace(/^g\d+-s\d+-n\d+-e\d+-(L\d+-)?/, "")).join(", ");
  const lines = datasets.map((d) => d.same
    ? `Same mazes: the ${d.sets[0].runs.length} run${d.sets[0].runs.length === 1 ? "" : "s"} of ${groupLabel(d.group)} report dataset ${d.sets[0].sha.slice(0, 12)}.`
    : `DIFFERENT MAZES in ${groupLabel(d.group)}: ` + d.sets.map((s) => `dataset ${s.sha.slice(0, 12)} (${where(s.runs)})`).join(" vs ") + ". These runs are not comparable.");
  box.replaceChildren(...lines.map((t) => el("span", { text: t })));
  box.className = "msg datacheck " + (datasets.some((d) => !d.same) ? "bad" : "ok");
  box.hidden = !lines.length;
}
function describe(j) {
  if (j.code === "base") return "ungrafted baseline";
  return `${j.code}, ${j.mode}, from ${START_LABEL[j.start]}`;
}
function renderJobs() {
  const body = $("jobs").tBodies[0];
  body.replaceChildren();
  const order = { active: 0, queued: 1, failed: 2, done: 3 };
  const kind = kindOf;
  const list = Object.values(jobs).filter((j) => j.on_pod)
    .sort((a, b) => (order[kind(a)] - order[kind(b)]) || a.id.localeCompare(b.id));
  for (const j of list) {
    const k = kind(j);
    const label = k === "failed" ? "Failed" : (STATE_LABEL[j.state] || j.state);
    let progress = j.progress;
    if (k === "failed") progress = j.state.replace(/^failed: /, "").replace(/^[^:]+: /, "");
    if (k === "done") progress = `${j.series.length} checkpoints scored` + (pod && pod.uploaded.includes(j.id) ? ", uploaded to W&B" : "");
    body.append(el("tr", {},
      el("td", { text: j.pod === undefined ? "" : podLabel(j.pod) }),
      el("td", { text: j.id }),
      el("td", { text: describe(j) }),
      el("td", { text: `${j.grid}×${j.grid} grid, seed ${j.seed}, ${num(j.n_mazes)} mazes, ${j.epochs} epoch${j.epochs === 1 ? "" : "s"}` + shortOnly(j.path_len) + posNote(j.pos) }),
      el("td", {}, el("span", { class: "state " + k, text: label })),
      el("td", { text: progress })));
  }
  $("jobs").hidden = !list.length;
  $("jobs-empty").hidden = !!list.length;
}

async function sync(quiet = true) {
  if (!hasPods()) { pod = null; setPodState("", "No pod yet"); renderSlots(); renderJobs(); renderSelect(); renderResults(); return; }
  try {
    pod = await api("/api/sync", {}, { quiet });
  } catch (e) {
    setPodState("bad", e.needPassphrase ? "SSH key locked" : e.message);
    $("jobs-empty").textContent = e.message;
    return;
  }
  jobs = pod.jobs; datasets = pod.datasets || [];
  renderFinish(pod.finish);
  const all = pod.pods, one = all.length === 1;
  const up = all.filter((p) => p.reachable), ready = up.filter((p) => p.setup), busy = up.filter((p) => p.running);
  for (const p of all) slotKind[p.pod] = !p.reachable ? "bad" : p.running ? "busy" : "ok";
  renderSlots();
  const stopped = pod.finish.phase === "stopped" && !pod.reachable;
  if (stopped) {
    setPodState("", one ? "Pod stopped" : "Pods stopped");
    $("jobs-empty").textContent = (one ? "The pod is stopped. " : "The pods are stopped. ") + pod.finish.message;
  } else if (!pod.reachable) {
    setPodState("bad", !one ? "Pods unreachable" : pod.error.includes("the status script") ? "Pod status unavailable" : "Pod unreachable");
    $("jobs-empty").textContent = "Could not get the status. " + pod.error +
      (pod.finish.mode === "upload-terminate" ? " If its runs had finished, a pod has uploaded the results and terminated itself: check the RunPod console, then use Get results from W&B." : "");
  } else if (!ready.length) {
    setPodState("ok", one ? "Pod connected, not set up" : `${up.length} of ${all.length} pods connected, none set up`);
    $("jobs-empty").textContent = (one ? "The pod is not set up yet." : "No pod is set up yet.") + " Use the Pod tab first.";
  } else {
    let text = one ? (busy.length ? "Pod running experiments" : "Pod connected")
      : `${up.length} of ${all.length} pods connected` + (busy.length ? `, ${busy.length} running` : "");
    if (!one && ready.length < up.length) text += `, ${up.length - ready.length} not set up`;
    if (!one && up.length < all.length) text += `, ${all.length - up.length} unreachable`;
    setPodState(busy.length ? "busy" : "ok", text);
    $("jobs-empty").textContent = "Nothing has been queued yet.";
  }
  $("gpu").textContent = one && up.length && up[0].gpu ? up[0].gpu.split("\n")[0] : "";     // several pods: in the pod logs
  $("sync-time").textContent = pod.reachable ? "Updated " + pod.time : "";
  $("status-log").textContent = all.map((p) => (one ? "" : `── ${podLabel(p.pod)}${p.gpu ? " · " + p.gpu.split("\n")[0] : ""} ──\n`)
    + (p.reachable ? (p.status.join("\n") || "(empty)") : "unreachable: " + p.error)).join("\n\n");
  $("btn-resume").hidden = !pod.stalled;
  renderJobs();
  renderDataCheck();
  renderSelect();
  renderResults();
  clearTimeout(pollTimer);
  const f = pod.finish;
  if (pod.running || f.busy || (f.mode === "download-stop" && f.armed && !stopped)) pollTimer = setTimeout(() => { if (!document.hidden) sync(); else pollTimer = setTimeout(sync, 15000); }, 15000);
}

// ------------------------------------------------------------------------------------- results tab
function groupLabel(g) {
  const m = g.match(/^g(\d+)-s(\d+)-n(\d+)-e(\d+)(?:-L(\d+))?(?:-(rope1d|rope2d|rope2dseq))?$/);
  if (!m) return g;
  const pos = Object.keys(POS_SHORT).find((k) => POS_SHORT[k] === (m[6] || ""));
  return `${m[1]}×${m[1]} grid · seed ${m[2]} · ${num(m[3])} mazes · ${m[4]} epoch${m[4] === "1" ? "" : "s"}`
    + (m[5] ? ` · trained on solutions shorter than ${m[5]} cells` : "")
    + (m[6] ? ` · ${POS_LABEL[pos]}` : "");
}
function renderResults() {
  const grafted = Object.values(jobs).filter((j) => j.code !== "base");
  const groups = [...new Set(grafted.map((j) => j.group))].sort();
  const sel = $("group");
  const keep = sel.value;
  sel.replaceChildren(...groups.map((g) => el("option", { value: g, text: groupLabel(g) })));
  if (groups.includes(keep)) sel.value = keep;
  else {   // default: the setup with the most scored runs
    const score = (g) => grafted.filter((j) => j.group === g && j.series.length).length;
    if (groups.length) sel.value = groups.reduce((a, b) => (score(b) > score(a) ? b : a));
  }
  const box = $("charts");
  box.replaceChildren();
  const shown = grafted.filter((j) => j.group === sel.value).sort((a, b) => a.id.localeCompare(b.id));
  const base = jobs[sel.value + "-base"];
  for (const j of shown) box.append(chartCard(j, base));
  $("results-empty").hidden = shown.length > 0;
  document.querySelector(".filters").hidden = !shown.length;
  const cachedOnly = shown.length && shown.every((j) => !j.on_pod);
  const mixed = datasets.some((d) => d.group === sel.value && !d.same);
  $("results-note").textContent = mixed ? "These runs trained on DIFFERENT mazes (see the Runs tab): the curves are not comparable"
    : cachedOnly ? "Showing results saved on this computer" : "";
  $("results-note").className = mixed ? "msg bad" : "muted";
}
for (const id of ["group", "xscale", "show-table"]) $(id).addEventListener("change", renderResults);

function pendingText(who, j) {
  if (!j) return `${who}: not run yet for this setup.`;
  if (j.series.length && j.state !== "evaluating") return "";
  if (j.state.startsWith("failed")) return `${who}: failed (${j.state.replace(/^failed: /, "")}).`;
  const label = (STATE_LABEL[j.state] || j.state).toLowerCase();
  return `${who}: ${label}${j.progress ? " (" + j.progress + ")" : ""}.`;
}

// what a chart's subtitle says about the model when it is not the standard one (both curves are that model)
const posVariant = (job) => (job.pos && job.pos !== "standard" ? ` · both models: ${POS_LABEL[job.pos] || job.pos}` : "");

function chartCard(job, base) {
  if (job.path_len) return lengthCard(job, base);
  const card = el("figure", { class: "card chart" });
  const head = el("header", {}, el("h3", { text: job.code }),
    el("span", { class: "variant", text: `${job.mode} directions · graft from ${START_LABEL[job.start]}` + posVariant(job) }));
  const nEval = job.n_eval_mazes || (base && base.n_eval_mazes);
  card.append(head, el("p", { class: "sub", text:
    `Solve rate during training${nEval ? ` · share of ${num(nEval)} held-out mazes solved by greedy rollout` : ""}` }));
  const series = [
    { key: "grafted", label: "Grafted", pts: job.series },
    { key: "ungrafted", label: "Ungrafted", pts: base ? base.series : [] },
  ];
  const legend = el("div", { class: "legend" });
  for (const s of series) legend.append(el("span", {}, el("i", { class: "key " + s.key }), s.label));
  card.append(legend);
  if (series.some((s) => s.pts.length)) card.append(plot(series));
  for (const [who, j] of [["Grafted model", job], ["Ungrafted baseline", base]]) {
    const t = pendingText(who, j);
    if (t) card.append(el("div", { class: "pending", text: t }));
  }
  if ($("show-table").checked && series.some((s) => s.pts.length)) card.append(dataTable(series));
  card.append(...shiftPanel(job));
  return card;
}

// Rotation offset test (solpath; server.py shift_profile): the final checkpoint scored with every rotated vector
// of the graft turned s extra steps, on the held-out mazes whose turned steps were all seen in training, next to
// the same mazes without the turn.  -> the nodes to add to the run's card ([] when the run has no such scores).
function shiftPanel(job) {
  const rows = (job.shift || []).filter((r) => r.n_seen >= MIN_MAZES_PER_STEP && r.solved_seen !== null && r.solved_ref !== null);
  if (!rows.length) return [];
  const series = [
    { key: "grafted", label: "Vectors turned s steps", pts: rows.map((r) => [r.offset, r.solved_seen]) },
    { key: "ref", label: "Same mazes, not turned", pts: rows.map((r) => [r.offset, r.solved_ref]) }];
  const n = new Map(rows.map((r) => [r.offset, r.n_seen]));
  const legend = el("div", { class: "legend" });
  for (const s of series) legend.append(el("span", {}, el("i", { class: "key " + s.key }), s.label));
  const out = [
    el("p", { class: "panel", text: "Rotation offset test (final checkpoint)" }),
    el("p", { class: "sub", text: `Every rotated vector of the graft is turned s extra steps, so step k carries the vector of step k+s; ` +
      `mazes, prompts and token positions are the ordinary ones. Solve rate over the held-out mazes whose turned steps were all seen in training ` +
      `(steps 0 to ${rows[0].max_seen_step}), next to the same mazes without the turn. Level with the dashed line: the model reads the rotation. ` +
      `Far below it: it tied each vector to a step number or a position.` }),
    legend,
    plot(series, { log: false, xLabel: "extra turns of every rotated vector (s)", column: "Offset s",
      head: (s) => `Offset ${s}` + (n.has(s) ? ` · ${num(n.get(s))} mazes` : ""),
      aria: "Line chart: solve rate against the rotation offset, with and without the offset on the same mazes. Use the left and right arrow keys to read values." })];
  if ($("show-table").checked) out.push(dataTable(series, "Offset s"));
  return out;
}

// Length generalisation: a run trained only on mazes whose solution has fewer than L cells (job.path_len).
// Three panels, grafted vs ungrafted in each: the solve rate on held-out mazes with LONGER solutions (the
// test), on shorter ones (the lengths trained on), and the accuracy along the longer solutions step by step
// at the last scored checkpoint (server.py step_profile).
const MIN_MAZES_PER_STEP = 20;      // a step fewer held-out mazes reach is too noisy to draw
function lengthCard(job, base) {
  const L = job.path_len;
  const card = el("figure", { class: "card chart" });
  card.append(el("header", {}, el("h3", { text: job.code }), el("span", { class: "variant",
    text: `${job.mode} directions · graft from ${START_LABEL[job.start]} · trained on solutions shorter than ${L} cells` + posVariant(job) })));
  const both = (grafted, ungrafted) => [
    { key: "grafted", label: "Grafted", pts: grafted }, { key: "ungrafted", label: "Ungrafted", pts: ungrafted }];
  const legend = el("div", { class: "legend" });
  for (const s of both([], [])) legend.append(el("span", {}, el("i", { class: "key " + s.key }), s.label));
  card.append(legend);
  const panel = (title, sub, series, opts) => {
    card.append(el("p", { class: "panel", text: title }), el("p", { class: "sub", text: sub }));
    if (!series.some((s) => s.pts.length)) { card.append(el("div", { class: "pending", text: "Not scored yet." })); return; }
    card.append(plot(series, opts));
    if ($("show-table").checked) card.append(dataTable(series, opts && opts.column));
  };

  const part = (j, w) => (j && j.split && j.split[w]) || { series: [], n_mazes: null };
  for (const [w, title] of [["long", `Solutions longer than ${L} cells: never trained on`],
                            ["short", `Solutions shorter than ${L} cells: the lengths trained on`]]) {
    const n = part(job, w).n_mazes || part(base, w).n_mazes;
    panel(title, `Solve rate during training${n ? ` · share of ${num(n)} held-out mazes solved by greedy rollout` : ""}`,
      both(part(job, w).series, part(base, w).series));
  }

  const prof = (j) => (j && j.steps) || null;
  const pts = (j) => (prof(j) ? prof(j).p.map((v, k) => [k, v]).filter(([k, v]) => v !== null && (prof(j).n[k] || 0) >= MIN_MAZES_PER_STEP) : []);
  const counts = (prof(job) || prof(base) || { n: [] }).n;
  const final = [job, base].every((j) => !prof(j) || prof(j).iteration === -1);
  panel(`Along the longer solutions, step by step (${final ? "final checkpoint" : "last scored checkpoint"})`,
    `Chance that the model names a correct next step when it is given the correct path up to step k (step 0 is the origin). ` +
    `Training solutions ended by step ${L - 2}, so right of the dotted line the model has to go on where training always stopped` +
    (job.code === "solpath" ? `, towards rotated vectors it never saw (steps ${L - 1} and up)` : "") +
    `. Steps that fewer than ${MIN_MAZES_PER_STEP} held-out mazes reach are left out.`,
    both(pts(job), pts(base)), {
      log: false, xLabel: "step of the solution (k)", column: "Step k",
      head: (k) => `Step ${k} of the solution` + (counts[k] ? ` · ${num(counts[k])} mazes` : ""),
      marker: { x: L - 2.5, label: "beyond training", labelLeft: "as in training" },
      aria: "Line chart: chance of a correct next step against the step of the solution, grafted and ungrafted, on held-out mazes with solutions longer than trained on. Use the left and right arrow keys to read values.",
    });

  card.append(...shiftPanel(job));
  for (const [who, j] of [["Grafted model", job], ["Ungrafted baseline", base]]) {
    const t = pendingText(who, j);
    if (t) card.append(el("div", { class: "pending", text: t }));
  }
  return card;
}

function dataTable(series, column = "Step") {
  const steps = [...new Set(series.flatMap((s) => s.pts.map((p) => p[0])))].sort((a, b) => a - b);
  const maps = series.map((s) => new Map(s.pts));
  const table = el("table", {}, el("thead", {}, el("tr", {}, el("th", { class: "num", text: column }),
    ...series.map((s) => el("th", { class: "num", text: s.label })))));
  const body = el("tbody");
  for (const st of steps) {
    body.append(el("tr", {}, el("td", { class: "num", text: num(st) }),
      ...maps.map((m) => el("td", { class: "num", text: m.has(st) ? pct(m.get(st)) : "–" }))));
  }
  table.append(body);
  return el("div", { class: "tablewrap" }, table);
}

function niceTicks(max, n = 5) {
  const raw = max / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = 0; v <= max + 1e-9; v += step) out.push(Math.round(v));
  return out;
}

// series: [{key, label, pts: [[x, y in 0..1]]}].  opts (all optional): log (default: the Step axis select),
// xLabel, head(x) -> tooltip heading, aria, marker {x, label, labelLeft}: a dotted vertical line, labelled on the side with room.
function plot(series, opts = {}) {
  const W = 560, H = 296, m = { l: 44, r: 62, t: opts.marker ? 26 : 12, b: 40 };     // a marker's label sits above the plot
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const steps = [...new Set(series.flatMap((s) => s.pts.map((p) => p[0])))].sort((a, b) => a - b);
  const xmax = Math.max(1, steps[steps.length - 1]);
  const log = opts.log === undefined ? $("xscale").value === "log" : opts.log;
  const head = opts.head || ((st) => "Step " + num(st));
  const f = log ? (v) => Math.log(1 + v / 50) : (v) => v;       // symmetric log: step 0 stays on the axis
  const x = (v) => m.l + (f(v) / f(xmax)) * iw;
  const y = (v) => m.t + (1 - v) * ih;
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0",
    "aria-label": opts.aria || "Line chart: solve rate against training step, grafted and ungrafted. Use the left and right arrow keys to read values." });

  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    root.append(svg("line", { class: v === 0 ? "axis" : "gridline", x1: m.l, x2: m.l + iw, y1: y(v), y2: y(v) }));
    root.append(svg("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, `${v * 100}%`));
  }
  let ticks = niceTicks(xmax);
  if (log) { ticks = [0]; for (let v = 100; v <= xmax; v *= 2) ticks.push(v); }
  let lastX = -1e9;
  for (const t of ticks) {
    if (x(t) - lastX < 34) continue;
    lastX = x(t);
    root.append(svg("line", { class: "axis", x1: x(t), x2: x(t), y1: m.t + ih, y2: m.t + ih + 4 }));
    root.append(svg("text", { x: x(t), y: m.t + ih + 17, "text-anchor": "middle" }, num(t)));
  }
  root.append(svg("text", { x: m.l + iw / 2, y: H - 2, "text-anchor": "middle" }, opts.xLabel || "training step"));
  if (opts.marker && opts.marker.x > 0 && opts.marker.x < xmax) {
    const mx = x(opts.marker.x), right = mx < m.l + iw * 0.6;      // label on the side with more room
    root.append(svg("line", { class: "marker", x1: mx, x2: mx, y1: m.t - 18, y2: m.t + ih }));
    root.append(svg("text", { x: mx + (right ? 5 : -5), y: m.t - 9, "text-anchor": right ? "start" : "end" },
      right ? opts.marker.label + " →" : "← " + (opts.marker.labelLeft || "")));
  }

  const ends = [];
  for (const s of series) {
    if (!s.pts.length) continue;
    root.append(svg("path", { class: "line " + s.key, d: s.pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}` ).join("") }));
    const last = s.pts[s.pts.length - 1];
    root.append(svg("circle", { class: s.key, cx: x(last[0]), cy: y(last[1]), r: 4 }));
    ends.push({ x: x(last[0]) + 9, y: y(last[1]) + 4, text: pct(last[1]) });
  }
  if (ends.length === 2 && Math.abs(ends[0].y - ends[1].y) < 14) {     // keep the two end labels apart
    const [hi, lo] = ends[0].y <= ends[1].y ? ends : [ends[1], ends[0]];
    const mid = (hi.y + lo.y) / 2;
    hi.y = mid - 7; lo.y = mid + 7;
  }
  for (const e of ends) root.append(svg("text", { class: "endlabel", x: e.x, y: e.y }, e.text));

  // hover / keyboard: a hairline snaps to the nearest scored step and the tooltip lists both models
  const cross = svg("line", { class: "cross", y1: m.t, y2: m.t + ih, visibility: "hidden" });
  const dots = series.map((s) => svg("circle", { class: s.key, r: 4.5, visibility: "hidden" }));
  root.append(cross, ...dots);
  const maps = series.map((s) => new Map(s.pts));
  const tip = $("tooltip");
  let idx = -1;
  function show(i, clientX, clientY) {
    idx = i;
    const st = steps[i];
    cross.setAttribute("x1", x(st)); cross.setAttribute("x2", x(st)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", { class: "tt-head", text: head(st) }));
    series.forEach((s, k) => {
      const has = maps[k].has(st);
      dots[k].setAttribute("visibility", has ? "visible" : "hidden");
      if (has) { dots[k].setAttribute("cx", x(st)); dots[k].setAttribute("cy", y(maps[k].get(st))); }
      if (s.pts.length) tip.append(el("div", { class: "tt-row" }, el("i", { class: "key " + s.key }),
        el("b", { text: has ? pct(maps[k].get(st)) : "–" }), el("span", { text: s.label })));
    });
    tip.hidden = false;
    const box = root.getBoundingClientRect();
    const px = clientX ?? box.left + (x(st) / W) * box.width;
    const py = clientY ?? box.top + box.height * 0.3;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = Math.max(8, px + 14 + tw > innerWidth ? px - tw - 14 : px + 14) + "px";
    tip.style.top = Math.max(8, Math.min(innerHeight - th - 8, py - th / 2)) + "px";
  }
  function hide() {
    idx = -1; tip.hidden = true; cross.setAttribute("visibility", "hidden");
    dots.forEach((d) => d.setAttribute("visibility", "hidden"));
  }
  root.addEventListener("pointermove", (ev) => {
    const box = root.getBoundingClientRect();
    const sx = ((ev.clientX - box.left) / box.width) * W;
    let best = 0;
    steps.forEach((st, i) => { if (Math.abs(x(st) - sx) < Math.abs(x(steps[best]) - sx)) best = i; });
    show(best, ev.clientX, ev.clientY);
  });
  root.addEventListener("pointerleave", hide);
  root.addEventListener("blur", hide);
  root.addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
    ev.preventDefault();
    const next = idx < 0 ? steps.length - 1 : idx + (ev.key === "ArrowRight" ? 1 : -1);
    show(Math.max(0, Math.min(steps.length - 1, next)));
  });
  return el("div", { class: "plot" }, root);
}

// ------------------------------------------------------------------------------------- start
(async function init() {
  try {
    const s = await api("/api/state");
    codes = s.codes; jobs = s.jobs; podsCfg = s.pods; datasets = s.datasets || [];
    unlocked = new Set(s.unlocked);
    renderFinish(s.finish);
    showSlot(Math.max(0, podsCfg.findIndex((p) => p.host)));
    recall(); renderSelect(); renderTask(s.task);
    if (s.task.running) watchTask();
    const want = location.hash.slice(1).replace(/^experiments$/, "select");   // old bookmark
    showTab(TABS.includes(want) ? want : (hasPods() ? "select" : "pod"));
    if ($("panel-pod").hidden === false && hasPods()) sync();
  } catch (e) { setPodState("bad", e.message); }
})();
