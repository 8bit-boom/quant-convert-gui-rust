"use strict";

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
let options = {};

// ---------------------------------------------------------------- markdown
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function inline(text) {
  // code spans are set aside so their contents are not formatted
  const codes = [];
  let s = text.replace(/`([^`]*)`/g, (_, c) => "\u0000" + (codes.push(c) - 1) + "\u0000");
  s = escapeHtml(s)
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/(^|[\s(])_([^_]+)_(?=[\s).,]|$)/g, "$1<i>$2</i>");
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => "<code>" + escapeHtml(codes[i]) + "</code>");
}

function markdown(text) {
  const out = [];
  const lines = String(text || "").split("\n");
  const cells = (l) => l.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((c) => inline(c.trim().replace(/\\\|/g, "|")));
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if (line.startsWith("```")) {
      const code = [];
      for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
      out.push("<pre><code>" + escapeHtml(code.join("\n")) + "</code></pre>");
      i++;
    } else if ((m = line.match(/^(#{1,6})\s+(.*)/))) {
      const level = Math.min(m[1].length + 2, 6);
      out.push(`<h${level}>${inline(m[2])}</h${level}>`);
      i++;
    } else if (line.trim().startsWith("|")) {
      const rows = [];
      for (; i < lines.length && lines[i].trim().startsWith("|"); i++) {
        if (!/^\s*\|[\s:|-]+\|\s*$/.test(lines[i])) rows.push(cells(lines[i]));
      }
      out.push('<div class="scroll"><table>' + rows.map((r, n) => "<tr>" + r.map((c) => (n ? `<td>${c}</td>` : `<th>${c}</th>`)).join("") + "</tr>").join("") + "</table></div>");
    } else if (/^\s*[-*] /.test(line)) {
      const items = [];
      for (; i < lines.length && /^\s*[-*] /.test(lines[i]); i++) items.push("<li>" + inline(lines[i].replace(/^\s*[-*] /, "")) + "</li>");
      out.push("<ul>" + items.join("") + "</ul>");
    } else if (line.trim() === "") {
      i++;
    } else {
      const para = [];
      for (; i < lines.length && lines[i].trim() && !/^(```|#|\s*\||\s*[-*] )/.test(lines[i]); i++) para.push(inline(lines[i]));
      if (!para.length) para.push(inline(lines[i++]));
      out.push("<p>" + para.join("<br>") + "</p>");
    }
  }
  return out.join("");
}

// ---------------------------------------------------------------- requests
async function post(url, body = {}) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({ error: res.statusText }));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
const call = (name, body) => post("/api/call/" + name, body);

/** Every named input on the page. */
function formValues() {
  const values = {};
  for (const el of $$("[name]")) {
    if (el.type === "radio") { if (el.checked) values[el.name] = el.value; }
    else if (el.type === "checkbox") values[el.name] = el.checked;
    else values[el.name] = el.value;
  }
  return values;
}
const field = (name) => $(`[name="${name}"]`);
function setField(name, value) {
  const el = field(name);
  if (!el) return;
  el.value = value;
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

// ---------------------------------------------------------------- jobs
const lanes = {};   // lane -> {id, from, timer}

function panelParts(lane) {
  const roots = $$(`div[data-panel="${lane}"], p[data-panel="${lane}"]`);
  const find = (sel) => roots.map((r) => $(sel, r)).find(Boolean);
  return { log: find(".log"), bar: find(".bar"), result: find(".result"), status: find(".status") };
}

function say(lane, text) {
  const { status, log } = panelParts(lane);
  if (status) status.textContent = text;
  else if (log) { log.classList.remove("hidden"); log.textContent += text + "\n"; }
}

function follow(lane, id) {
  clearTimeout(lanes[lane]?.timer);
  const state = (lanes[lane] = { id, from: 0 });
  const parts = panelParts(lane);
  if (parts.log) { parts.log.textContent = ""; parts.log.classList.remove("hidden"); }
  if (parts.bar) parts.bar.innerHTML = "";
  if (parts.result) parts.result.innerHTML = "";
  if (parts.status) parts.status.textContent = "";

  const poll = async () => {
    let job;
    try {
      const res = await fetch(`/api/job/${id}?from=${state.from}`);
      if (res.status === 404) return;
      job = await res.json();
    } catch {
      state.timer = setTimeout(poll, 2000);
      return;
    }
    if (lanes[lane] !== state) return;
    state.from = job.next;
    if (parts.log && job.log) {
      const atEnd = parts.log.scrollHeight - parts.log.scrollTop - parts.log.clientHeight < 40;
      parts.log.append(job.log);
      if (atEnd) parts.log.scrollTop = parts.log.scrollHeight;
    }
    if (parts.bar && job.progress) {
      parts.bar.innerHTML = `<span>${escapeHtml(job.progress.text)}</span><div><i style="width:${(job.progress.fraction * 100).toFixed(1)}%"></i></div>`;
    }
    if (parts.result && job.result) {
      parts.result.innerHTML = `<p>Output: <a href="/api/file?path=${encodeURIComponent(job.result)}" download>${escapeHtml(job.result)}</a></p>`;
    }
    for (const [name, value] of Object.entries(job.fill)) {
      if (field(name)?.value !== value) setField(name, value);
    }
    if (!job.done) state.timer = setTimeout(poll, 500);
    else finished(lane);
  };
  poll();
}

function finished(lane) {
  if (lane === "convert" || lane === "download" || lane === "llm") refreshLists();
  if (lane === "setup" || lane === "llm") refreshStatus();
  if (lane === "install") {
    refreshEnv(false);
    checkPerfFlags();
  }
  if (lane === "download") resolveInput("hf");
}

async function run(action, lane, extra = {}) {
  try {
    const { id } = await post("/api/run/" + action, { ...formValues(), ...extra });
    follow(lane, id);
  } catch (e) {
    say(lane, "❌ " + e.message);
  }
}

// ---------------------------------------------------------------- page state
function fillSelect(el, items, keep = el.value) {
  el.replaceChildren(...items.map(([value, label]) => new Option(label, value)));
  if (items.some(([v]) => v === keep)) el.value = keep;
}

async function refreshLists() {
  const lists = await call("lists");
  const models = lists.local_models.map(([label, path]) => [path, label]);
  fillSelect($("#local_models"), [["", models.length ? `(${models.length} found - pick one)` : "(none yet)"], ...models]);
  fillSelect($("#checkpoints"), [["", lists.checkpoints.length ? "(pick a saved run)" : "(none)"], ...lists.checkpoints.map(([id, text]) => [id, text])]);
  fillSelect($("#llm_models"), [["", "(downloaded and cached models)"], ...lists.llm_models.map((p) => [p, p])]);
}

async function refreshStatus() {
  $("#llm_status").innerHTML = markdown((await call("llm-status")).markdown);
}

async function refreshEnv(first) {
  $("#env_report").textContent = "Checking…";
  const env = await call("env");
  $("#env_report").innerHTML = markdown(env.markdown);
  if (first && options.gpus.some((g) => g.id === env.gpu)) {
    $("#gpu").value = env.gpu;
    onGpu();
  }
}

async function refreshHistory() {
  const { headers, rows } = await call("history");
  const row = (cells, tag) => "<tr>" + cells.map((c) => `<${tag}>${escapeHtml(c ?? "")}</${tag}>`).join("") + "</tr>";
  $("#history_table").innerHTML = "<table>" + row(headers, "th") + rows.map((r) => row(r, "td")).join("") + "</table>" + (rows.length ? "" : "<p>No runs yet.</p>");
}

const currentFormat = () => field("fmt")?.checked !== undefined ? $('[name="fmt"]:checked').value : "int8_convrot";

function onFormat() {
  const fmt = currentFormat();
  $("#fmt_help").textContent = options.formats.find((f) => f.id === fmt).help;
  for (const box of $$(".fmt-only")) box.classList.toggle("hidden", !box.dataset.fmt.split(" ").includes(fmt));
}

function onGpu() {
  $("#gpu_note").innerHTML = markdown(options.gpus.find((g) => g.id === $("#gpu").value).note);
}

// what a mix fills in; changing any of these by hand drops back to "none"
const MIX_FIELDS = ["fmt", "quality_mode", "preset", "exclude_layers", "custom_layers", "custom_type", "custom_scaling_mode",
  "custom_convrot", "custom_convrot_group_size", "custom_simple", "fallback", "dynamic_convrot"];

function applyMix() {
  const mix = options.mixes.find((m) => m.id === $("#mix").value);
  if (!mix) return;
  $(`[name="fmt"][value="${mix.format}"]`).checked = true;
  onFormat();
  $('[name="quality_mode"][value="simple"]').checked = true;
  setField("preset", "krea2");
  setField("exclude_layers", mix.exclude);
  setField("custom_layers", mix.int8);
  setField("custom_type", mix.int8 ? "int8" : "none");
  setField("custom_scaling_mode", mix.int8 ? "row" : "none");
  setField("custom_convrot_group_size", "256");
  setField("fallback", "none");
  field("custom_convrot").checked = !!mix.int8;
  field("custom_simple").checked = true;
  // the measured all-INT8 file used the largest group size per layer
  field("dynamic_convrot").checked = mix.format === "int8_convrot";
}

function onPreset() {
  const preset = $("#preset").value;
  // "Smallest" sets the preset to none; leave the buttons so there is a way back
  if (preset !== "none") $("#krea2_sizes").classList.toggle("hidden", preset !== "krea2");
}

let previewTimer;
function schedulePreview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    $("#command_preview").value = (await call("preview", formValues())).command;
  }, 200);
}

async function resolveInput(source) {
  const v = formValues();
  const body = source === "local" ? { path: v.input_local } : { path: v.input_hf_local, url: v.input_hf_url };
  const found = await call("resolve", { ...body, preset: v.preset });
  $("#resolved_hint").innerHTML = markdown(found.markdown);
  if (found.preset) setField("preset", found.preset);
}

let editor = null;   // the loaded GGUF

async function loadEditor() {
  const out = $("#edit_summary");
  out.textContent = "Loading…";
  $("#edit_table").innerHTML = "";
  editor = null;
  try {
    editor = await call("editor-load", formValues());
  } catch (e) {
    out.textContent = e.message;
    return;
  }
  out.innerHTML = markdown(editor.summary);
  const table = document.createElement("table");
  table.innerHTML = "<tr><th>Delete</th><th>Key</th><th>Type</th><th>Value</th></tr>";
  editor.rows.forEach((r, i) => {
    const tr = table.insertRow();
    tr.innerHTML = `<td><input type="checkbox" data-del="${i}"></td><td><code></code></td><td></td><td><textarea data-row="${i}" rows="1"></textarea></td>`;
    $("code", tr).textContent = r.key;
    tr.cells[2].textContent = r.type;
    const box = $("textarea", tr);
    box.value = r.value;
    box.readOnly = !r.editable;
  });
  $("#edit_table").replaceChildren(table);
}

function saveEditor() {
  if (!editor) return say("editor", "Load a GGUF first.");
  const edits = $$("[data-row]")
    .map((box) => ({ box, row: editor.rows[box.dataset.row] }))
    // a textarea normalizes line endings, so compare the same way
    .filter(({ box, row }) => row.editable && box.value !== row.value.replace(/\r\n?/g, "\n"))
    .map(({ box, row }) => ({ key: row.key, value: box.value }));
  const remove = $$("[data-del]").filter((c) => c.checked).map((c) => editor.rows[c.dataset.del].key);
  run("editor-save", "editor", { path: editor.path, edits, delete: remove });
}

// ---------------------------------------------------------------- start
async function start() {
  options = await call("init");

  fillSelect($("#gpu"), options.gpus.map((g) => [g.id, g.label]));
  fillSelect($("#preset"), options.presets.map((p) => [p.id, p.label]), "none");
  $("#preset").value = "none";
  for (const m of options.mixes) $("#mix").add(new Option(m.label, m.id));
  fillSelect($("#family"), [["", "(not listed / pick the preset above directly)"], ...options.families.map((f) => [f.id, f.label])]);
  fillSelect($("#recipes"), options.recipes.map((r) => [r.id, r.label]));
  fillSelect($("#smart_target"), [...options.bpw_families, "Custom"].map((v) => [v, v]), "~4 bpw");
  $("#smart_target").value = "~4 bpw";
  for (const el of $$("select[data-options]")) {
    fillSelect(el, options[el.dataset.options].map((v) => [v, v]));
    el.value = el.dataset.default;
  }
  $("#formats").replaceChildren(...options.formats.map((f, i) => {
    const label = document.createElement("label");
    label.className = "radio";
    label.innerHTML = `<input type="radio" name="fmt" value="${f.id}"${i ? "" : " checked"}> <span></span>`;
    $("span", label).textContent = f.label;
    return label;
  }));
  $("#comparison").innerHTML = markdown(options.comparison);
  $("#arches").textContent = options.gguf_arches;
  field("input_hf_url").value = options.default_url;
  field("card_enable").checked = options.card_enabled;
  field("gpu_enable").checked = options.gpu_enabled;

  onFormat();
  onGpu();

  // tabs
  for (const b of $$("nav button")) b.onclick = () => {
    $$("nav button").forEach((x) => x.classList.toggle("active", x === b));
    $$(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
    if (b.dataset.tab === "history") refreshHistory();
    if (b.dataset.tab === "llm") { refreshStatus(); refreshLists(); }
  };

  // generic buttons
  for (const b of $$("[data-run]")) b.onclick = () => run(b.dataset.run, b.dataset.panel, JSON.parse(b.dataset.extra || "{}"));
  for (const b of $$("[data-control]")) b.onclick = async () => {
    const lane = b.dataset.panel;
    if (!lanes[lane]) return say(lane, "Nothing is running.");
    say(lane, (await post(`/api/job/${lanes[lane].id}/${b.dataset.control}`)).message);
  };
  for (const b of $$("[data-set]")) b.onclick = () => setField(b.dataset.set, b.dataset.value);
  // buttons that fill these fields leave the mix too
  $("#tab-convert").addEventListener("click", (e) => {
    if (e.target.matches("[data-set], [data-krea], #dit_template, #potatoforge, #custom_clear, #use_recommended"))
      $("#mix").value = "custom";
  });
  for (const b of $$("[data-show]")) b.onclick = async () => {
    const out = $("#" + b.dataset.out);
    out.textContent = "Working…";
    out.innerHTML = markdown((await call(b.dataset.show, formValues())).markdown);
  };

  // Convert tab
  $("#tab-convert").addEventListener("change", (e) => {
    const name = e.target.name;
    if (name === "fmt") onFormat();
    if (name === "preset") onPreset();
    if (name === "mix") applyMix();
    else if (e.isTrusted && MIX_FIELDS.includes(name)) $("#mix").value = "custom";
    if (name === "source") {
      const local = e.target.value === "local";
      $("#source_local").classList.toggle("hidden", !local);
      $("#source_hf").classList.toggle("hidden", local);
      refreshLists();
    }
    if (name === "input_local") resolveInput("local");
    if (name === "auto_output") field("output_name").disabled = e.target.checked;
    if (["fast_math", "compile_loop", "loss_sync_batch", "snapshot_interval", "python_exe"].includes(name)) checkPerfFlags();
    schedulePreview();
  });
  $("#tab-convert").addEventListener("input", schedulePreview);
  $("#local_models").onchange = (e) => e.target.value && setField("input_local", e.target.value);
  $("#refresh_lists").onclick = refreshLists;
  $("#use_recommended").onclick = () => {
    const format = options.gpus.find((g) => g.id === $("#gpu").value).format;
    $(`[name="fmt"][value="${format}"]`).checked = true;
    onFormat();
    schedulePreview();
  };
  $("#gpu").onchange = onGpu;
  $("#family").onchange = (e) => {
    const family = options.families.find((f) => f.id === e.target.value);
    $("#family_note").innerHTML = markdown(family?.note);
    if (family) setField("preset", family.preset);
  };
  for (const b of $$("[data-krea]")) b.onclick = () => {
    const compact = b.dataset.krea === "compact";
    setField("custom_layers", compact ? options.krea2_compact_regex : "");
    setField("custom_type", compact ? "int8" : "none");
    setField("custom_scaling_mode", compact ? "row" : "none");
    field("custom_convrot").checked = false;
    setField("preset", b.dataset.krea === "smallest" ? "none" : "krea2");
  };
  $("#dit_template").onclick = () => setField("exclude_layers", options.generic_dit_regex);
  $("#potatoforge").onclick = () => {
    setField("custom_layers", "attn\\.(wk|wv)\\.weight");
    setField("custom_type", "int8");
    setField("custom_scaling_mode", "tensor");
    field("custom_convrot").checked = false;
  };
  $("#custom_clear").onclick = () => {
    setField("custom_layers", "");
    setField("custom_type", "none");
    setField("custom_scaling_mode", "none");
    field("custom_convrot").checked = false;
  };
  $("#estimate").onclick = async () => {
    $("#estimate_out").textContent = "Estimating…";
    $("#estimate_out").innerHTML = markdown((await call("estimate", formValues())).markdown);
  };
  $("#delete_checkpoint").onclick = async () => {
    await call("delete-checkpoint", formValues());
    say("convert", "Deleted.");
    refreshLists();
  };
  field("card_enable").onchange = () => call("card-enabled", formValues());
  field("gpu_enable").onchange = async () => {
    await call("gpu-enabled", formValues());
    refreshEnv(false);
  };

  // other tabs
  $("#tab-llm").addEventListener("change", (e) => {
    if (e.target.name === "llm_source") {
      $("#llm_hf").classList.toggle("hidden", e.target.value !== "hf");
      $("#llm_local").classList.toggle("hidden", e.target.value !== "local");
    }
    if (e.target.name === "llm_calib_mode") $("#calib_file").classList.toggle("hidden", e.target.value !== "custom");
  });
  $("#llm_models").onchange = (e) => e.target.value && setField("llm_model_dir", e.target.value);
  $("#llm_status_refresh").onclick = refreshStatus;
  $("#env_refresh").onclick = () => refreshEnv(false);
  $("#history_refresh").onclick = refreshHistory;
  $("#edit_load").onclick = loadEditor;
  $("#edit_save").onclick = saveEditor;

  refreshLists();
  refreshEnv(true);
  schedulePreview();
  // reattach to jobs that are still running after a reload
  for (const [id, lane] of await call("running")) follow(lane, id);
}

async function checkPerfFlags() {
  const v = formValues();
  const on = v.fast_math || v.compile_loop || v.loss_sync_batch !== "1" || v.snapshot_interval !== "1";
  const supported = !on || (await call("perf-flags", v)).supported;
  $("#perf_notice").classList.toggle("hidden", supported);
}

start().catch((e) => {
  document.body.prepend("Could not start the page: " + e.message);
});
