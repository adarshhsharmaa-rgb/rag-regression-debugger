"use strict";
const $ = id => document.getElementById(id);
const paths = {
  path: "M6 6h10a4 4 0 0 1 0 8H8a3 3 0 0 0 0 6h9 M6 6a2 2 0 1 0-4 0 2 2 0 0 0 4 0 M21 20a2 2 0 1 0-4 0 2 2 0 0 0 4 0",
  chart: "M4 3v17h17 M9 15V9 M14 15V5 M19 15v-3",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  upload: "M12 15V3m-5 5 5-5 5 5M4 15v5h16v-5",
  plus: "M12 5v14M5 12h14", close: "m6 6 12 12M18 6 6 18",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6",
  down: "m6 9 6 6 6-6", right: "m9 6 6 6-6 6", play: "m7 4 12 8-12 8Z",
  check: "m5 12 4 4L19 6", alert: "M12 7v6m0 4v.2M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0",
  doc: "M6 2h8l5 5v15H5V2h1m8 0v6h5M9 12h6m-6 4h5",
  list: "M8 6h13M8 12h13M8 18h13M3 6h.1M3 12h.1M3 18h.1",
  edit: "M14 5 19 10M4 20l5-1L21 7l-4-4L5 15Z",
  corpus: "M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12c0 4 16 4 16 0V6M4 12c0 4 16 4 16 0",
  chunking: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  embedding: "M7 6a2 2 0 1 0-4 0 2 2 0 0 0 4 0m14 1a2 2 0 1 0-4 0 2 2 0 0 0 4 0M13 19a2 2 0 1 0-4 0 2 2 0 0 0 4 0M7 6l10 1M6 8l4 9m8-8-6 8",
  retrieval: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6",
  reranking: "M4 5h10M4 10h7M4 15h4M17 9v12m-4-4 4 4 4-4",
  generation: "M4 4h16v13H9l-5 4ZM8 9h8m-8 4h5",
  restore: "M4 10a8.5 8.5 0 1 1 1.8 8M4 4v6h6M12 8v5l3 2",
  arrow: "M4 12h16m-6-6 6 6-6 6",
};
const icon = name => '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + paths[name] + '"/></svg>';
document.querySelectorAll("[data-icon]").forEach(el => { el.outerHTML = icon(el.dataset.icon); });
const esc = str => String(str).replace(/[&<>"']/g, m => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
})[m]);
const stages = ["corpus", "chunking", "embedding", "retrieval", "reranking", "generation"];
const names = ["Corpus", "Chunking", "Embedding", "Retrieval", "Reranking", "Generation"];
const policies = {guided: "Guided", ordered: "Fixed order", learned: "Neural ranker", exhaustive: "Exhaustive", ollama: "Ollama"};
const label = key => names[stages.indexOf(key)];
const num = n => String(n).padStart(2, "0");
const unit = (n, word) => n + " " + word + (n === 1 ? "" : "s");
const groupName = stages => stages.map(label).join(" + ");
const badge = (text, type) => '<span class="badge ' + type + '">' + text + '</span>';
const statuses = {
  regression: ["Regression", "red"], updated: ["Valid update", "green"],
  invalid_baseline: ["Invalid baseline", "amber"], healthy: ["Healthy", "green"],
};
let cases = [], index = 0, current, report, selected, results, requestId = 0, benchId = 0;
let localModel = null;
let release = null, releaseStart = 0;
const benchmarking = () => location.hash === "#benchmark";
const viewingRelease = () => release !== null && location.hash === "#release";

async function request(url, params) {
  const body = params && JSON.stringify(params);
  if (body && new Blob([body]).size > 2000000) throw Error("Case exceeds the 2 MB request limit.");
  const response = await fetch(url, params && {
    method: "POST", headers: {"Content-Type": "application/json"}, body
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Request failed");
  return data;
}
function showError(error, id = "error") {
  $(id).hidden = !error;
  $(id).textContent = error ? error.message : "";
}
function download(data, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type:"application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = name.replace(/[^a-z0-9_.-]/gi, "-") + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function refreshCases() {
  const q = $("query").value.trim().toLowerCase();
  $("total").textContent = cases.length;
  $("cases").innerHTML = cases.map((c, i) => {
    if (![c.title, c.question, c.id].join(" ").toLowerCase().includes(q)) return "";
    return '<button data-index="' + i + '" aria-current="' + (i === index && !benchmarking() && !viewingRelease()) + '">' +
      '<span>' + num(i+1) + '</span><b>' + esc(c.title || "Custom case") + '</b>' + icon("right") + '</button>';
  }).join("") || '<p class="empty">No matching cases</p>';
}
function strategyControls() {
  const all = $("strategy").value === "exhaustive";
  $("budget").parentNode.hidden = all;
}
async function withModel(message, operation) {
  $("progress").textContent = message;
  $("progress").hidden = false;
  $("main").setAttribute("aria-busy", "true");
  $("main").scrollTop = 0;
  const controls = document.querySelectorAll(".shell button:enabled,.shell select:enabled,#generate,#export");
  controls.forEach(el => { el.disabled = true; });
  try { return await operation(); }
  finally {
    $("progress").hidden = true;
    $("main").setAttribute("aria-busy", "false");
    controls.forEach(el => { el.disabled = false; });
  }
}
function evaluateCase(input) {
  const strategy = $("strategy").value;
  const generate = $("generate").checked;
  const replay = () => request("/api/diagnose", {case: input, strategy, generate,
    budget: strategy === "exhaustive" ? null : Number($("budget").value)});
  return generate || strategy === "ollama" ? withModel("Running " + localModel + " locally…", replay) : replay();
}
async function investigate(i, loaded = null) {
  const token = ++requestId;
  $("sidebar").classList.remove("open");
  $("run").disabled = true;
  showError(null);
  try {
    const data = loaded || await evaluateCase(cases[i]);
    if (token !== requestId) return;
    index = i;
    current = cases[i];
    report = data;
    selected = report.repairs[0]?.[0] || report.changed[0] || "corpus";
    refreshCases();
    render();
    $("main").scrollTop = 0;
    $("report").classList.remove("fresh");
    requestAnimationFrame(() => $("report").classList.add("fresh"));
  } catch (error) {
    if (token === requestId) {
      showError(error);
      if (report) {
        $("strategy").value = report.strategy;
        $("generate").checked = Boolean(report.generator_model);
        if (report.strategy !== "exhaustive") $("budget").value = String(report.budget);
        strategyControls();
      }
    }
  } finally {
    if (token === requestId) $("run").disabled = false;
  }
}
function grade(trace) {
  if (trace.passed) return "Passed";
  if (!trace.answer_ok && !trace.citation_ok) return "Text and source differ";
  return trace.answer_ok ? "Source differs" : "Text differs";
}
function answerPanel(key) {
  const trace = report[key], ok = trace.passed;
  return '<section class="answer"><div class="row"><span class="answer-label">' +
    '<i class="state ' + (ok ? "green" : "red") + '">' + icon(ok ? "check" : "close") + "</i>" +
    (key === "baseline" ? "Baseline" : "Candidate") + '</span>' +
    '<span class="verdict ' + (ok ? "ok" : "bad") + '">' + grade(trace) + "</span></div>" +
    '<p>' + esc(trace.answer || "No answer returned") + '</p>' +
    '<div class="source">' + icon("doc") + esc(trace.citation || "No citation") + "</div></section>";
}
function verdict() {
  const n = report.replays, count = '<span class="count">' + unit(n, "replay") + '</span>';
  const alternatives = report.repairs.map(groupName);
  let title, detail, type = "good";
  if (report.outcome === "recovered") {
    title = alternatives.length > 1 ? "Multiple minimum repairs verified" :
      "Verified repair · Restore " + alternatives[0].toLowerCase();
    detail = alternatives.length > 1 ? alternatives.join(" or ") + " recovered both the answer and the citation." :
      "The answer and citation match the current requirements after this rollback.";
  } else if (report.outcome === "unresolved") {
    title = "No rollback recovered the expected result";
    detail = "Check the current documents and answer key. Every changed-stage combination was tested.";
    type = "warn";
  } else if (report.outcome === "budget_exhausted") {
    title = "Replay budget reached";
    detail = "No repair verified yet. Increase the budget or run exhaustive search.";
    type = "warn";
  } else if (report.status === "invalid_baseline") {
    title = "Baseline failed its own check";
    detail = "Correct the reference release or its answer key before investigating.";
    type = "warn";
  } else {
    title = report.status === "updated" ? "The change is expected" : "Both releases passed";
    detail = "Each answer matches its release requirements. No rollback needed.";
  }
  const actions = report.repairs.map((group, i) =>
    '<button data-fix="' + i + '">' + icon("check") + 'Test ' +
    (alternatives.length > 1 ? groupName(group) : "repair") + '</button>').join("");
  return '<div class="finding ' + type + '">' + icon(type === "warn" ? "alert" : "restore") +
    '<div><strong>' + title + '</strong><p>' + detail + '</p></div>' + count +
    (actions ? '<div class="fix-actions">' + actions + '</div>' : "") + '</div>';
}
function pipeline() {
  const repaired = report.repairs.flat();
  return stages.map(key => {
    const isRepair = repaired.includes(key), changed = report.changed.includes(key);
    const caption = isRepair ? "Verified" : changed ? "Changed" : "Unchanged";
    return '<button data-stage="' + key + '" aria-pressed="' + (key === selected) + '" class="stage ' +
      (isRepair ? "repair" : changed ? "changed" : "") + '"><span>' + icon(key) + '</span>' +
      '<strong>' + label(key) + '</strong><small>' + caption + '</small></button>';
  }).join("");
}
function config(key, version) {
  const value = current[version][key];
  if (key === "corpus") return unit(value.length, "document");
  return Object.values(value).map((v, i) => {
    const name = Object.keys(value)[i];
    return name === "mode" ? esc(v) : name + " " + v;
  }).join(" · ");
}
function evidence(key, version) {
  const trace = report[version];
  const heading = version === "baseline" ? "Baseline" : "Candidate";
  const keyConfig = config(key, version);
  let body;
  if (key === "generation") {
    body = '<p class="excerpt">' + esc(trace.answer || "No answer") + '</p>';
  } else {
    const field = key === "reranking" ? "ranked" : ["corpus","chunking"].includes(key) ? "chunks" : "retrieved";
    const rows = trace[field];
    body = rows.slice(0, 6).map((item, i) => {
      const score = field === "retrieved" ? '<code>' + item.score.toFixed(4) + '</code>' : "";
      return '<details class="passage"><summary><span>' + (i + 1) + '</span><b>' + esc(item.title) +
        '</b>' + score + icon("down") + '</summary><p>' + esc(item.text) + '</p><code>' +
        esc(item.id) + '</code></details>';
    }).join("") || '<p>No matching passages</p>';
    if (rows.length > 6) body += '<small>Showing 6 of ' + rows.length + '. Export for the full trace.</small>';
  }
  return '<div class="evidence"><div class="row"><span>' + heading + '</span><code>' + keyConfig + '</code></div>' + body + '</div>';
}
function stageDetail() {
  const captions = ["Indexed passages", "Chunk boundaries", "Retrieval scores", "Top results", "Context order", "Generated answer"];
  $("flow").innerHTML = pipeline();
  $("detail").innerHTML = '<div class="detail-title">' + label(selected) + ' <span>/</span> ' +
    captions[stages.indexOf(selected)] + '</div><div class="pair">' +
    evidence(selected, "baseline") + evidence(selected, "candidate") + "</div>";
}
function logTable() {
  const rows = report.history.map((r, i) => '<tr><td>' + num(i+1) + '</td><td>' + groupName(r.stages) +
    '</td><td>' + esc(r.answer || "No answer") + '<code class="block">' + esc(r.citation || "No citation") +
    '</code></td><td>' + badge(grade(r), r.passed ? "green" : "red") + '</td></tr>').join("");
  const note = !report.minimum_sets_complete && report.repairs.length ?
    "Other rollbacks of the same size remain untested. Run exhaustive search to check for ties." : "";
  return '<div class="card log"><div class="row panel-title"><h2>Replay log</h2><span class="subtle">' +
    policies[report.strategy] + " · " + unit(report.pipeline_runs, "pipeline run") +
    (report.planner_calls ? " · " + unit(report.planner_calls, "planner call") : "") +
    (report.generator_calls ? " · " + unit(report.generator_calls, "generation call") : "") + '</span></div>' +
    (rows ? '<div class="table-wrap"><table><thead><tr><th>#</th><th>Restored</th><th>Output</th><th>Check</th></tr></thead>' +
    '<tbody>' + rows + '</tbody></table></div>' : "") +
    '<div class="notes">' + report.observations.map(s => '<p>' + esc(s) + '</p>').join("") +
    (note ? '<p>' + note + '</p>' : "") + '</div></div>';
}
function render() {
  $("eyebrow").textContent = "Case " + num(index + 1);
  $("status").innerHTML = badge(...statuses[report.status]);
  $("question").textContent = report.question;
  const gold = report.expected.candidate;
  $("report").innerHTML = '<div class="card pair compare">' + answerPanel("baseline") + answerPanel("candidate") +
    '</div><div class="card pipeline"><div class="row panel-title"><h2>Pipeline comparison</h2>' +
    '<button class="plain" id="edit">' + icon("edit") + 'Edit case</button></div>' +
    '<div id="flow"></div>' + verdict() + '<div id="detail"></div></div>' +
    '<div class="target"><b>Expected now</b><span>' + esc(gold.answer || "No answer") +
    '</span><code>' + esc(gold.citation || "No citation") + '</code></div>' + logTable();
  stageDetail();
  $("edit").onclick = editCase;
  $("report").querySelectorAll("[data-fix]").forEach(btn => {
    btn.onclick = () => {
      const next = structuredClone(current);
      next.title = ((next.title || "Custom case").slice(0, 242) + " (repaired)");
      for (const stage of report.repairs[Number(btn.dataset.fix)]) {
        next.candidate[stage] = next.baseline[stage];
      }
      addCase(next).catch(error => showError(error));
    };
  });
  $("flow").onclick = event => {
    const btn = event.target.closest("[data-stage]");
    if (btn) {
      selected = btn.dataset.stage;
      stageDetail();
      $("flow").querySelector('[aria-pressed="true"]').focus({preventScroll: true});
    }
  };
}

function rollbackName(item) {
  return item.stages.map(stage => stage === "corpus" ? item.document || "Whole corpus" : label(stage)).join(" + ");
}
function renderRelease(selected = 0) {
  const {checks, impact} = release;
  const passed = checks.filter(c => c.candidate_passed).length;
  const pick = impact[selected];
  const options = impact.map((trial, i) => {
    const summary = trial.infeasible ? esc(trial.infeasible) :
      trial.fixed.length + ' fixed · ' + trial.broken.length + ' newly broken';
    const result = trial.infeasible ? badge("Skipped", "gray") :
      trial.all_checks_pass ? badge("All pass", "green") : badge("Checks fail", "amber");
    return '<button data-impact="' + i + '" aria-pressed="' + (i === selected) + '">' +
      '<span><strong>' + esc(rollbackName(trial)) + '</strong><small>' + summary + '</small></span>' +
      result + '</button>';
  }).join("");
  const fixed = new Set(pick?.fixed), broken = new Set(pick?.broken);
  const rows = checks.map((check, i) => {
    let after = "";
    if (pick) {
      const result = pick.infeasible ? badge("Skipped", "gray") :
        broken.has(check.id) ? badge("New failure", "red") :
        fixed.has(check.id) ? badge("Fixed", "green") :
        check.candidate_passed ? badge("Still passes", "gray") : badge("Still fails", "red");
      after = '<td>' + result + '</td>';
    }
    return '<tr><td><button class="plain" data-index="' + (releaseStart + i) + '">' +
      esc(check.question) + icon("right") + '</button><code class="block">' + esc(check.id) + '</code></td>' +
      '<td>' + badge(...statuses[check.status]) + '</td>' + after + '</tr>';
  }).join("");
  $("release").innerHTML = '<div class="meta"><span class="kicker">Release checks</span>' +
    (release.passed ? badge("Passed", "green") : badge("Review needed", "red")) + '</div>' +
    '<h1>' + passed + ' of ' + checks.length + ' candidate checks passed</h1>' +
    '<p class="intro">Guided search · ' + unit(release.replays, "replay") + ' · ' +
    unit(release.impact_checks, "impact check") + ' · ' + unit(release.pipeline_runs, "pipeline run") + '</p>' +
    (pick ? '<h2>Compare rollbacks</h2><div class="proposals">' + options + '</div>' : '') +
    '<div class="card log"><div class="row panel-title"><h2>Questions</h2>' +
    (pick ? '<span class="subtle">Restoring ' + esc(rollbackName(pick)) + '</span>' : '') +
    '</div><div class="table-wrap"><table><thead><tr><th>Open investigation</th><th>Original diagnosis</th>' +
    (pick ? '<th>After rollback</th>' : '') + '</tr></thead><tbody>' + rows + '</tbody></table></div></div>' +
    '<p class="intro">Each rollback is tested against the current requirements for every question. ' +
    'The source files stay unchanged.</p>';
}

function renderBenchmark() {
  const guided = results[0], all = results.find(r => r.strategy === "exhaustive");
  const chart = results.map(r =>
    '<div class="bar"><strong>' + policies[r.strategy] + '</strong>' +
    '<progress value="' + r.replays + '" max="' + all.replays + '">' + r.replays +
    '</progress><b>' + r.replays + '</b></div>').join("");
  const summary = results.map(r => '<tr><td><b>' + policies[r.strategy] + '</b></td>' +
    '<td>' + r.localized + ' / ' + r.recoverable + '</td><td>' + r.false_alarms + ' / ' +
    r.controls + '</td><td>' + r.pipeline_runs + '</td><td>' + r.planner_calls + '</td><td>' +
    (r.recoveries_per_replay ?? "–") + '</td></tr>').join("");
  const rows = guided.rows.map((row, i) => {
    const idx = cases.findIndex(c => c.id === row.id);
    const cell = r => {
      const result = r.rows[i];
      const outcome = result.outcome;
      const text = {skipped: "Skipped", recovered: unit(result.replays, "replay"),
        budget_exhausted: "Budget reached", unresolved: "No repair"}[outcome];
      return '<td>' + badge(text, {skipped:"gray", recovered:"green", budget_exhausted:"amber", unresolved:"red"}[outcome]) + '</td>';
    };
    return '<tr><td><button class="plain" data-index="' + idx + '">' + esc(cases[idx].title) + icon("right") +
      '</button></td>' + results.map(cell).join("") + '</tr>';
  }).join("");
  $("results").innerHTML = '<p class="intro">' + guided.cases + ' synthetic cases · ' + guided.recoverable +
    ' with verified repairs · ' + guided.controls + ' healthy or updated controls · ' +
    all.outcomes.unresolved + ' without a repair</p>' +
    '<div class="card chart"><h2>Counterfactual replays</h2>' + chart +
    '<p>Bounded searches stop at the first verified repair, with a limit of ' +
    unit(guided.budget, "replay") + ' per case. Exhaustive search checks every nonempty combination.</p></div>' +
    '<div class="card table-wrap"><table><thead><tr><th>Policy</th><th>Localized</th><th>False alarms</th>' +
    '<th>Pipeline runs</th><th>Model calls</th><th>Recoveries / replay</th></tr></thead><tbody>' + summary + '</tbody></table></div>' +
    '<p class="intro">Pipeline runs include both reference runs for every case. Model calls count local planning decisions. ' +
    (results.some(r => r.strategy === "ollama") ? 'The Ollama planner used ' + esc(localModel) + '. ' : '') +
    'All policies use deterministic answer extraction.</p>' +
    '<div class="card log"><div class="row panel-title"><h2>Case results</h2><span class="subtle">' +
    guided.cases + ' cases</span></div><div class="table-wrap"><table><thead><tr><th>Test case</th>' +
    results.map(r => '<th>' + policies[r.strategy] + '</th>').join("") +
    '</tr></thead><tbody>' + rows + '</tbody></table></div></div>';
}
async function compare(live = false) {
  const token = ++benchId;
  $("compare").disabled = true;
  showError(null);
  try {
    const budget = Number($("compareBudget").value);
    const data = live ? await withModel("Comparing " + localModel + " across 40 cases…",
      () => request("/api/benchmark", {budget})) : await request("/api/benchmark?budget=" + budget);
    if (token !== benchId) return;
    results = data;
    renderBenchmark();
  } catch (error) { showError(error); }
  finally { if (token === benchId) $("compare").disabled = false; }
}
function navigate() {
  const bench = benchmarking(), checking = viewingRelease();
  $("inspect").hidden = bench || checking;
  $("release").hidden = !checking;
  $("benchmark").hidden = !bench;
  $("benchNav").setAttribute("aria-current", String(bench));
  $("releaseNav").setAttribute("aria-current", String(checking));
  $("inspectNav").setAttribute("aria-current", String(!bench && !checking));
  $("main").scrollTop = 0;
  refreshCases();
  if (bench && !results) compare();
}
function selectCase(event) {
  const btn = event.target.closest("[data-index]");
  if (!btn) return;
  if (benchmarking() || viewingRelease()) {
    $("budget").value = viewingRelease() ? "3" : $("compareBudget").value;
    $("strategy").value = "guided";
    $("generate").checked = false;
    strategyControls();
    location.hash = "inspect";
  }
  investigate(Number(btn.dataset.index));
}
function editCase() {
  if (!current) return;
  $("sidebar").classList.remove("open");
  showError(null, "invalid");
  $("json").value = JSON.stringify(current, null, 2);
  $("editor").showModal();
  $("json").scrollTop = 0;
}
async function addCase(input) {
  const data = await evaluateCase(input);
  input.title = input.title || data.title;
  cases.push(input);
  $("editor").close();
  $("query").value = "";
  location.hash = "inspect";
  await investigate(cases.length - 1, data);
  $("cases").scrollTop = $("cases").scrollHeight;
}
$("submit").onclick = async () => {
  $("submit").disabled = true;
  try {
    const input = JSON.parse($("json").value);
    await addCase(input?.case && input?.report ? input.case : input);
  } catch (error) { showError(error, "invalid"); }
  finally { $("submit").disabled = false; }
};
$("file").onclick = () => $("choose").click();
$("choose").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 64000000) {
    showError(Error("File exceeds 64 MB. Open just the case instead of a full report."), "invalid");
  } else {
    const text = await file.text();
    try {
      const data = JSON.parse(text);
      $("json").value = data?.case && data?.report ? JSON.stringify(data.case, null, 2) : text;
      showError(null, "invalid");
    } catch (error) {
      $("json").value = text;
      showError(error, "invalid");
    }
  }
  event.target.value = "";
};
$("saveCase").onclick = () => {
  try { download(JSON.parse($("json").value), "case"); }
  catch (error) { showError(error, "invalid"); }
};
$("close").onclick = () => $("editor").close();
$("new").onclick = $("import").onclick = editCase;
$("cases").onclick = $("results").onclick = selectCase;
$("release").onclick = event => {
  const proposal = event.target.closest("[data-impact]");
  if (!proposal) return selectCase(event);
  renderRelease(Number(proposal.dataset.impact));
  $("release").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
};
$("query").oninput = refreshCases;
$("openCases").onclick = () => $("sidebar").classList.add("open");
$("closeCases").onclick = () => $("sidebar").classList.remove("open");
$("strategy").onchange = () => { strategyControls(); investigate(index); };
$("generate").onchange = $("budget").onchange = $("run").onclick = () => investigate(index);
$("compareBudget").onchange = $("compare").onclick = () => compare();
$("liveCompare").onclick = () => compare(true);
$("export").onclick = () => {
  if (viewingRelease()) download(release, "release-checks");
  else if (benchmarking() && results) download(results, "benchmark");
  else if (report) download({case: current, report}, report.id + "-report");
};
async function init() {
  for (const id of ["budget", "compareBudget"]) {
    $(id).innerHTML = [0, 1, 2, 3, 4, 5, 6, 7, 10, 15, 31, 63].map(n =>
      '<option value="' + n + '">' + unit(n, "replay") + '</option>').join("");
    $(id).value = "3";
  }
  const [inputs, options] = await Promise.all([request("/api/cases"), request("/api/options")]);
  cases = inputs;
  if (options.release) {
    const {inputs: snapshots, ...summary} = await request("/api/release");
    release = summary;
    releaseStart = cases.length;
    for (const check of snapshots.checks) {
      cases.push({title: check.id, ...check, baseline: snapshots.baseline, candidate: snapshots.candidate});
    }
    $("releaseNav").hidden = false;
    renderRelease();
  }
  localModel = options.ollama;
  if (localModel) {
    $("strategy").add(new Option("Ollama planner", "ollama"));
    $("modelName").textContent = localModel;
    $("modelOptions").hidden = false;
    $("liveCompare").hidden = false;
    $("liveCompare").title = "Include " + localModel + " as a replay planner";
  }
  window.addEventListener("hashchange", navigate);
  navigate();
  await investigate(0);
}
init().catch(error => showError(error));
