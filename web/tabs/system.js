// เจ้าของ: คนทำหน้าเว็บ — แท็บสถานะระบบ (job ล่าสุด, ประวัติโมเดล)
// ---- system status ----
function system() {
  $("t-sys").innerHTML = `<div class="card"><h2>งานล่าสุด</h2>${
    S.jobs.length
      ? `<div class="tbl"><table><tr><th>งาน</th><th>สถานะ</th><th>เริ่ม</th><th>แหล่งข้อมูล</th><th>ข้อความ</th></tr>
 ${S.jobs.map((j) => `<tr><td>${esc(j.job)}</td><td>${pill(j.status == "ok" ? "up" : j.status == "failed" ? "dn" : "n", j.status || "running")}</td><td>${hm(j.started_at)}</td><td>${esc(j.data_source || "—")}</td><td>${esc(j.message || "")}</td></tr>`).join("")}</table></div>`
      : E
  }</div>
 <div class="card"><h2>ประวัติโมเดล (ทุกวันเสาร์)</h2>${
   S.models.length
     ? `<div class="tbl"><table><tr><th>เวอร์ชัน</th><th>Ticker</th><th>Task</th><th>Winner</th><th>จำนวน feature</th></tr>
 ${S.models.map((m) => `<tr><td>${esc(m.model_version)}</td><td>${esc(m.ticker)}</td><td>${esc(m.task)}</td><td>${esc(m.winner || "—")}</td><td class="num">${Array.isArray(m.selected_features) ? m.selected_features.length : "—"}</td></tr>`).join("")}</table></div>`
     : E
 }</div>`;
}