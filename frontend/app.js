const API = "/api";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
let session = JSON.parse(sessionStorage.getItem("spp-session") || "null");
let batchRows = [];
let historyRows = [];

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const tierClass = (t) => (t === "High Risk" ? "tier-high" : t === "Moderate Risk" ? "tier-mod" : "tier-low");
const tierLabel = (t) => (t === "High Risk" ? "Needs urgent support" : t === "Moderate Risk" ? "Needs some support" : "On track");

/* ---------- API helper ---------- */
async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (session) headers.Authorization = `Bearer ${session.token}`;
  const res = await fetch(API + path, { ...opts, headers });
  if (res.status === 401 && session) { logout(); throw new Error("Your session has expired. Please sign in again."); }
  if (!res.ok) {
    let msg = "Something went wrong. Please try again.";
    try {
      const body = await res.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail)) msg = body.detail.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join("; ");
    } catch (_) {}
    throw new Error(msg);
  }
  return res;
}
const postJson = (path, obj) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(obj) }).then((r) => r.json());
const showError = (el, msg) => { el.textContent = msg; el.classList.toggle("d-none", !msg); };

/* ---------- session / navigation ---------- */
function render() {
  $("#login-view").classList.toggle("d-none", !!session);
  $("#app-view").classList.toggle("d-none", !session);
  if (!session) return;
  $("#user-label").textContent = `${session.user.name} (${session.user.role === "admin" ? "Administrator" : "Educator"})`;
  $("#admin-card").classList.toggle("d-none", session.user.role !== "admin");
  $("#users-tab").classList.toggle("d-none", session.user.role !== "admin");
}
function logout() { session = null; sessionStorage.removeItem("spp-session"); render(); }
function openTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab-panel").forEach((p) => p.classList.toggle("d-none", p.id !== `tab-${name}`));
  if (name === "history") loadHistory();
  if (name === "model") loadModel();
  if (name === "users") loadUsers();
}
$$(".tab").forEach((b) => b.addEventListener("click", () => openTab(b.dataset.tab)));
$("#logout-btn").addEventListener("click", logout);

$$("[data-demo]").forEach((b) => b.addEventListener("click", () => {
  const [e, p] = b.dataset.demo.split("|");
  $("#login-email").value = e; $("#login-password").value = p;
}));
$("#login-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  showError($("#login-error"), "");
  try {
    const data = await postJson("/auth/login", { email: $("#login-email").value, password: $("#login-password").value });
    session = { token: data.access_token, user: data.user };
    sessionStorage.setItem("spp-session", JSON.stringify(session));
    render(); openTab("single");
  } catch (e) { showError($("#login-error"), e.message); }
});

/* ---------- single student ---------- */
const EXAMPLES = {
  strong: { student_code: "STU-1001", previous_grade: 85, attendance_rate: 94, assignment_score: 88, study_hours_weekly: 14, past_failures: 0, parental_support: "High", extracurricular: "Yes", internet_access: "Yes" },
  struggling: { student_code: "STU-1003", previous_grade: 38, attendance_rate: 55, assignment_score: 40, study_hours_weekly: 3, past_failures: 3, parental_support: "Low", extracurricular: "No", internet_access: "No" },
};
$$("[data-example]").forEach((b) => b.addEventListener("click", () => {
  const ex = EXAMPLES[b.dataset.example];
  Object.entries(ex).forEach(([k, v]) => { $(`[name=${k}]`, $("#single-student-form")).value = v; });
}));

$("#single-student-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const form = ev.target; const err = $("#single-error");
  showError(err, "");
  if (!form.checkValidity()) { form.reportValidity(); return; }
  const f = Object.fromEntries(new FormData(form));
  ["previous_grade", "attendance_rate", "assignment_score", "study_hours_weekly"].forEach((k) => (f[k] = parseFloat(f[k])));
  f.past_failures = parseInt(f.past_failures, 10);
  const btn = $("#single-submit"); btn.disabled = true; btn.textContent = "Predicting…";
  try { renderSingle(await postJson("/predict/single", f)); }
  catch (e) { showError(err, e.message); }
  finally { btn.disabled = false; btn.textContent = "Predict performance"; }
});

function renderSingle(r) {
  const pos = Math.max(0, Math.min(100, r.predicted_score));
  $("#single-result").innerHTML = `
    <p class="muted mb-1">Expected final score for <strong>${esc(r.student_code)}</strong></p>
    <div class="score-row">
      <div class="score">${r.predicted_score.toFixed(1)}<small> / 100</small></div>
      <span class="badge-tier ${tierClass(r.risk_tier)}">${tierLabel(r.risk_tier)}</span>
    </div>
    <div class="scale" role="img" aria-label="Score ${r.predicted_score} on a scale from 0 to 100">
      <span class="b1"></span><span class="b2"></span><span class="b3"></span><div class="marker" id="marker" style="left:0%"></div>
    </div>
    <div class="scale-labels"><span style="left:25%">Urgent (below 50)</span><span style="left:60%">Some (50–69)</span><span style="left:85%">On track (70+)</span></div>
    <div class="result-block"><h3>What stands out</h3><ul>${r.diagnostic_alerts.map((a) => `<li>${esc(a)}</li>`).join("")}</ul></div>
    <div class="result-block"><h3>Suggested next step</h3><div class="action-box">${esc(r.recommended_action)}</div></div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => { $("#marker").style.left = pos + "%"; }));
}

/* ---------- batch ---------- */
$("#batch-submit").addEventListener("click", async () => {
  const err = $("#batch-error"); showError(err, "");
  const file = $("#batch-file").files[0];
  if (!file) { showError(err, "Choose a CSV file first."); return; }
  const btn = $("#batch-submit"); btn.disabled = true; btn.textContent = "Working…";
  try {
    const fd = new FormData(); fd.append("file", file);
    const data = await api("/predict/batch", { method: "POST", body: fd }).then((r) => r.json());
    batchRows = data.predictions;
    const s = data.risk_summary;
    $("#batch-summary").innerHTML = [
      ["all", data.total_students, "Students checked"], ["high", s["High Risk"], "Need urgent support"],
      ["mod", s["Moderate Risk"], "Need some support"], ["low", s["Low Risk"], "On track"],
    ].map(([c, n, l]) => `<div class="col-6 col-md-3"><div class="stat ${c}"><div class="n">${n}</div><div class="muted small">${l}</div></div></div>`).join("");
    $("#batch-warnings").innerHTML = data.warnings.map((w) => `<div class="alert alert-warning py-2">${esc(w)}</div>`).join("");
    $("#batch-filter").value = "";
    drawBatch(); $("#batch-result").classList.remove("d-none");
  } catch (e) { showError(err, e.message); }
  finally { btn.disabled = false; btn.textContent = "Predict for class"; }
});
function drawBatch() {
  const f = $("#batch-filter").value;
  const rows = batchRows.filter((r) => !f || r.risk_tier === f).sort((a, b) => a.predicted_score - b.predicted_score);
  $("#batch-table tbody").innerHTML = rows.map((r) => `<tr><td>${esc(r.student_code)}</td><td>${r.predicted_score.toFixed(1)}</td>
    <td><span class="badge-tier ${tierClass(r.risk_tier)}">${tierLabel(r.risk_tier)}</span></td>
    <td>${esc(r.diagnostic_alerts.join("; "))}</td><td>${esc(r.recommended_action)}</td></tr>`).join("")
    || `<tr><td colspan="5" class="muted">No students in this group.</td></tr>`;
}
$("#batch-filter").addEventListener("change", drawBatch);
$("#batch-export").addEventListener("click", () => {
  const q = (v) => `"${String(v).replaceAll('"', '""')}"`;
  const rows = batchRows.filter((r) => !$("#batch-filter").value || r.risk_tier === $("#batch-filter").value);
  const csv = [["Student Code", "Predicted Score", "Support Level", "Why", "Recommended Action"].map(q).join(","),
    ...rows.map((p) => [p.student_code, p.predicted_score, p.risk_tier, p.diagnostic_alerts.join("; "), p.recommended_action].map(q).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8;" }));
  const a = document.createElement("a"); a.href = url; a.download = "student_risk_report.csv"; a.click(); URL.revokeObjectURL(url);
});

/* ---------- history ---------- */
async function loadHistory() {
  const t = $("#history-filter").value;
  try {
    const p = new URLSearchParams();
    if (t) p.set("risk_tier", t);
    const term = $("#history-search").value.trim();
    if (term) p.set("q", term);
    const rows = (historyRows = await api(`/predictions/history?${p}`).then((r) => r.json()));
    $("#history-empty").textContent = "No results yet. Check a student or a class and they will be listed here.";
    $("#history-empty").classList.toggle("d-none", rows.length > 0);
    $("#history-table tbody").innerHTML = rows.map((r) => `<tr><td>${esc(fmtTime(r.created_at))}</td><td>${esc(r.student_code)}</td>
      <td>${Number(r.predicted_score).toFixed(1)}</td><td><span class="badge-tier ${tierClass(r.risk_tier)}">${tierLabel(r.risk_tier)}</span></td>
      <td>${esc(r.evaluated_by)}</td></tr>`).join("");
  } catch (e) { $("#history-empty").textContent = e.message; $("#history-empty").classList.remove("d-none"); }
}
$("#history-filter").addEventListener("change", loadHistory);
$("#history-refresh").addEventListener("click", loadHistory);

/* ---------- model ---------- */
const NAMES = { LinearRegression: "Linear Regression", DecisionTree: "Decision Tree", RandomForest: "Random Forest" };
const FEATURE_NAMES = { previous_grade: "Previous grade", attendance_rate: "Attendance", assignment_score: "Assignment score", study_hours_weekly: "Weekly study hours", past_failures: "Past failures", parental_support: "Family support", extracurricular: "Activities / sports", internet_access: "Internet at home" };
async function loadModel() {
  try {
    const m = await api("/model/metrics").then((r) => r.json());
    $("#metrics-table tbody").innerHTML = Object.entries(m.metrics).map(([k, v]) =>
      `<tr class="${k === m.best_model ? "best" : ""}"><td>${NAMES[k] || k}${k === m.best_model ? " (in use)" : ""}</td><td>${v.cv_r2_mean}</td><td>${v.test_mae}</td><td>${v.test_rmse}</td><td>${v.test_r2}</td></tr>`).join("");
    $("#model-note").textContent = `Trained ${m.trained_at.replace("T", " ")} on ${m.n_rows} students (${m.n_train} to learn, ${m.n_test} to test).`;
    $("#importance").innerHTML = Object.entries(m.feature_importance).map(([k, v]) =>
      `<div class="bar-row"><div class="lab"><span>${FEATURE_NAMES[k] || esc(k)}</span><span>${(v * 100).toFixed(1)}%</span></div><div class="bar"><i style="width:${(v * 100).toFixed(1)}%"></i></div></div>`).join("");
  } catch (e) { $("#model-note").textContent = e.message; }
}
$("#retrain-submit").addEventListener("click", async () => {
  const msg = $("#retrain-msg"); const file = $("#retrain-file").files[0];
  if (!file) { msg.innerHTML = `<div class="alert alert-danger py-2">Choose a training CSV first.</div>`; return; }
  const btn = $("#retrain-submit"); btn.disabled = true; btn.textContent = "Training…";
  try {
    const fd = new FormData(); fd.append("file", file);
    const r = await api("/model/retrain", { method: "POST", body: fd }).then((x) => x.json());
    msg.innerHTML = `<div class="alert alert-success py-2">Model retrained. Now using ${NAMES[r.best_model] || r.best_model}.</div>`; loadModel();
  } catch (e) { msg.innerHTML = `<div class="alert alert-danger py-2">${esc(e.message)}</div>`; }
  finally { btn.disabled = false; btn.textContent = "Retrain model"; }
});

/* ---------- shared helpers ---------- */
function fmtTime(s) {            // server stores UTC; show the viewer's local time
  const d = new Date(String(s).replace(" ", "T") + "Z");
  return isNaN(d) ? s : d.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
}
function downloadCsv(filename, header, rows) {
  const q = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const csv = [header.map(q).join(","), ...rows.map((r) => r.map(q).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8;" }));
  const a = document.createElement("a"); a.href = url; a.download = filename; a.click(); URL.revokeObjectURL(url);
}
const flash = (el, kind, msg) => { el.className = `alert alert-${kind} py-2`; el.textContent = msg; };

/* ---------- history: search + export ---------- */
let searchTimer;
$("#history-search").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(loadHistory, 300); });
$("#history-export").addEventListener("click", () => {
  if (!historyRows.length) { $("#history-empty").classList.remove("d-none"); return; }
  downloadCsv("past_results.csv", ["When", "Student Code", "Predicted Score", "Support Level", "Why", "Checked By", "Model Version"],
    historyRows.map((r) => [fmtTime(r.created_at), r.student_code, r.predicted_score, r.risk_tier, r.diagnostic_alerts.join("; "), r.evaluated_by, r.model_version]));
});

/* ---------- change password ---------- */
$("#pw-modal").addEventListener("show.bs.modal", () => { $("#pw-form").reset(); $("#pw-msg").className = "alert py-2 d-none"; });
$("#pw-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!ev.target.checkValidity()) { ev.target.reportValidity(); return; }
  try {
    await postJson("/auth/change-password", { current_password: $("#pw-current").value, new_password: $("#pw-new").value });
    flash($("#pw-msg"), "success", "Password updated.");
    ev.target.reset();
  } catch (e) { flash($("#pw-msg"), "danger", e.message); }
});

/* ---------- manage users (administrators) ---------- */
async function loadUsers() {
  const msg = $("#users-msg"); msg.classList.add("d-none");
  try {
    const rows = await api("/users").then((r) => r.json());
    $("#users-table tbody").innerHTML = rows.map((u) => `<tr>
      <td>${esc(u.full_name)}</td><td>${esc(u.email)}</td><td>${u.role === "admin" ? "Administrator" : "Educator"}</td>
      <td><span class="badge-tier ${u.is_active ? "tier-low" : "tier-high"}">${u.is_active ? "Active" : "Disabled"}</span></td>
      <td class="text-nowrap"><button class="btn btn-sm btn-outline-secondary" data-toggle-user="${esc(u.user_id)}" data-active="${u.is_active ? 1 : 0}">${u.is_active ? "Disable" : "Enable"}</button>
      <button class="btn btn-sm btn-outline-secondary" data-reset-user="${esc(u.user_id)}">Reset password</button></td></tr>`).join("");
  } catch (e) { flash(msg, "danger", e.message); }
}
$("#users-table").addEventListener("click", async (ev) => {
  const t = ev.target.closest("button"); if (!t) return;
  const msg = $("#users-msg"); msg.classList.add("d-none");
  let note = null;
  try {
    if (t.dataset.toggleUser) {
      await api(`/users/${t.dataset.toggleUser}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ is_active: t.dataset.active !== "1" }) });
    } else if (t.dataset.resetUser) {
      const pw = prompt("Type a new password for this user (at least 8 characters):");
      if (!pw) return;
      await api(`/users/${t.dataset.resetUser}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ password: pw }) });
      note = "Password reset. Share the new password with the user.";
    } else return;
    await loadUsers();
    if (note) flash($("#users-msg"), "success", note);
  } catch (e) { flash(msg, "danger", e.message); }
});
$("#user-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const msg = $("#user-msg");
  if (!ev.target.checkValidity()) { ev.target.reportValidity(); return; }
  try {
    await postJson("/users", { full_name: $("#u-name").value, email: $("#u-email").value, password: $("#u-pass").value, role: $("#u-role").value });
    flash(msg, "success", "User added."); ev.target.reset(); loadUsers();
  } catch (e) { flash(msg, "danger", e.message); }
});

/* ---------- show demo logins only while demo passwords are active ---------- */
fetch(`${API}/config`).then((r) => r.json()).then((c) => $("#demo-box").classList.toggle("d-none", !c.demo_mode)).catch(() => {});

render(); if (session) openTab("single");
