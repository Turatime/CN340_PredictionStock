// แท็บ Log พยากรณ์: ผลงานสะสมและประวัติของ Task ที่เลือก
const inR = (d) => (!F.from || d >= F.from) && (!F.to || d <= F.to);
const acc = (a) => (a.length ? ((a.filter(Boolean).length / a.length) * 100).toFixed(0) + "%" : "—");
// KBANK Task 1: การ์ดผลทดสอบช่วงพัฒนา (ใช้ทั้งหน้าเดี่ยวและต่อท้ายหน้า log สด)
function kbLogHtml() {
  const m = kbM(), c = (v, n) => `<td class="r num ${v < n ? "up" : "dn"}">${v.toFixed(3)}</td>`;
  const wins = KB1.full.filter((r) => r[m.k] < r.naive).length;
  const kpi = `<div>ชนะ naive<b class="num">${wins}/${KB1.full.length} รอบ</b></div>` +
    KB1.full.map((r) => `<div>${r.t}<b class="num ${r[m.k] < r.naive ? "up" : "dn"}">${kbPct(r[m.k], r.naive)}</b></div>`).join("");
  const rows = KB1.full.map((r) => `<tr><td>${r.t}</td><td class="r num">${r.split}</td>${c(r[m.k], r.naive)}<td class="r num">${r.naive.toFixed(3)}</td>
    <td class="r num ${r[m.k] < r.naive ? "up" : "dn"}">${kbPct(r[m.k], r.naive)}</td><td>${r[m.k] < r.naive ? pill("up", "ชนะ naive") : pill("dn", "แพ้ naive")}</td></tr>`).join("");
  const det = KB1.common.map((r) => `<tr><td>${r.t}</td><td class="r num">${r.split}</td>${c(r[m.k + "1"], r.naive)}${c(r[m.k + "5"], r.naive)}<td class="r num">${r.naive.toFixed(3)}</td></tr>`).join("");
  return `<div class="card"><h2>${mdl == "ML" && T1().length ? "ผลทดสอบช่วงพัฒนา" : "ผลงานสะสม"} · Task 1 · KBANK · ${m.name}</h2><div class="kpi">${kpi}</div>
    <div class="mute" style="margin-top:8px">ตัวเลขในกล่องคือ RMSE ของ ${m.name} ต่างจาก naive กี่ % (ติดลบ = ดีกว่า naive)</div></div>
    <div class="card"><h2>ผลแยกรอบ (ใช้ประวัติทั้งหมด)</h2><div class="tbl"><table>
    <tr><th>รอบ</th><th class="r">ฝึก/ทดสอบ (วัน)</th><th class="r">${m.name}</th><th class="r">naive</th><th class="r">ต่างจาก naive</th><th>ผล</th></tr>${rows}</table></div>
    <div class="mute" style="margin-top:8px">RMSE เป็นบาท ต่ำกว่าดีกว่า${mdl == "ML" && T1().length ? " · ผลทดสอบช่วงพัฒนา (พยากรณ์สดอยู่ด้านบน)" : " · ยังไม่มี log พยากรณ์สดของ KBANK Task 1"}</div></div>
    <div class="card"><details><summary>รายละเอียดเทียบข้อมูล 1 นาทีกับ 5 นาที (ทดสอบ 2-5 วัน เป็นแค่ diagnostic)</summary>
    <div class="tbl" style="margin-top:10px"><table><tr><th>กรณี</th><th class="r">ฝึก/ทดสอบ (วัน)</th><th class="r">${m.name} 1 นาที</th><th class="r">${m.name} 5 นาที</th><th class="r">naive</th></tr>${det}</table></div>
    <div class="mute" style="margin-top:8px">strict กับ masked ใช้คนละวันทดสอบ จึงเทียบกันตรงๆ ไม่ได้ · ที่มา kbank/task1_session/runtime/RESULTS_DEVELOPMENT.md</div></details></div>`;

}
function log() {
  if (cur == "T1" && tk == "KBANK" && (mdl == "CNN" || !T1().length)) return ($("t-log").innerHTML = kbLogHtml());
  if (cur == "T1" && mdl == "CNN") {
    const sec = (rd, name) => `<div class="card"><h2>Task 1 · รอบ${name} · ผล val ของทุก finalist (${VAL[rd].days} วัน)</h2><div class="tbl"><table>
      <tr><th>โมเดล</th><th class="r">RMSE เทียบ naive</th><th class="r">DM p</th><th>หมายเหตุ</th></tr>
      ${VAL[rd].rows.map(([n, r, p]) => `<tr><td>${n == "CNN" ? "<b>CNN</b>" : n}</td><td class="r num ${r < 1 ? "up" : "dn"}">${r.toFixed(4)}</td><td class="r num">${p.toFixed(3)}</td><td>${n == VAL[rd].live ? pill("up", "ใช้จริง") : n == "CNN" ? pill("dn", "ไม่ได้ใช้") : ""}</td></tr>`).join("")}</table></div></div>`;
    $("t-log").innerHTML = sec("morning", "เช้า") + sec("afternoon", "บ่าย") +
      `<div class="card"><div class="mute">CNN ไม่มี log พยากรณ์สดของ Task 1 เพราะไม่ได้ใช้ส่งจริง · ตัวเลขมาจาก <code>VAL.md</code></div></div>`;
    return;
  }
  let kpi, table;
  if (cur == "T1") {
    const P = T1().filter((x) => inR(x.target_date) && (F.task == "all" || x.round == F.task));
    const mae = (rd) => {
      const a = T1().filter((x) => inR(x.target_date) && x.round == rd && x.abs_error != null);
      return a.length ? f2(a.reduce((s, x) => s + +x.abs_error, 0) / a.length) : "—";
    };
    const n = T1().filter((x) => inR(x.target_date) && x.abs_error != null).length;
    kpi = `<div>MAE รอบเช้า (บาท)<b class="num">${mae("morning")}</b></div><div>MAE รอบบ่าย (บาท)<b class="num">${mae("afternoon")}</b></div>
      <div>ทายตรงเป๊ะ<b class="num">${n ? T1().filter((x) => inR(x.target_date) && x.abs_error != null && +x.abs_error === 0).length + "/" + n : "—"}</b></div>
      <div>ส่ง naive แทนโมเดล<b class="num">${T1().filter((x) => inR(x.target_date) && fb(x)).length}</b></div>`;
    const res = (x) =>
      x.actual_price == null ? pill("n", "รอผล") : +x.abs_error === 0 ? pill("up", "ถูก (ตรงเป๊ะ)") : pill("dn", "ผิด") + ` <span class="mute">คลาด ${f2(x.abs_error)} บาท</span>`;
    table = P.length
      ? `<div class="tbl"><table><tr><th>วันที่</th><th>รอบ</th><th class="r">ที่ทาย</th><th class="r">ที่เกิดจริง</th><th>ผล</th><th>โมเดล</th></tr>
      ${P.map((x) => `<tr><td>${x.target_date}</td><td>${x.round == "morning" ? "เช้า" : "บ่าย"}</td><td class="r num">${f2(x.predicted_price)}</td><td class="r num">${x.actual_price == null ? "—" : f2(x.actual_price)}</td><td>${res(x)}</td><td>${pill(fb(x) ? "dn" : "n", x.method || "—")}${rp(x) ? " " + pill("n", "replay") : ""}</td></tr>`).join("")}</table></div>`
      : E;
  } else {
    const P = T2().filter((x) => inR(x.target_date) && (F.task == "all" || x.session == F.task));
    const done = P.filter((x) => x.actual_up != null);
    const hit = (k) => acc(done.map((x) => x["up_" + k] == x.actual_up));
    const ms = FAM[mdl];
    kpi = ms.map((k) => `<div>${k} ถูก<b class="num">${hit(k)}</b></div>`).join("") +
      `<div>ตอบ "ไม่ขึ้น" เสมอ<b class="num">${acc(done.map((x) => !x.actual_up))}</b></div><div>เซสชันที่รู้ผลแล้ว<b class="num">${done.length}</b></div>`;
    const ans = (u, x) => (u == null ? "—" : `<span class="${u ? "up" : "dn"}">${u ? "ขึ้น" : "ไม่ขึ้น"}</span>` + (x == null ? "" : u == x ? " ✓" : " ✗"));
    table = P.length
      ? `<div class="tbl"><table><tr><th>วันที่</th><th>เซสชัน</th>${ms.map((k) => `<th class="r">${k}</th>`).join("")}<th>คำตอบที่ส่ง</th><th>ผลจริง</th></tr>
      ${P.map((x) => `<tr><td>${x.target_date}</td><td>${x.session == "morning" ? "เช้า" : "บ่าย"}</td>${ms.map((k) => `<td class="r num">${ans(x["up_" + k], x.actual_up)}</td>`).join("")}
      <td>${x.answer_up == null ? pill("n", "ยังไม่เลือก") : ans(x.answer_up, x.actual_up) + " " + pill("n", x.submit_model)}</td><td>${x.actual_up == null ? pill("n", "รอผล") : upTxt(x.actual_up)}${rp(x) ? " " + pill("n", "replay") : ""}</td></tr>`).join("")}</table></div>`
      : E;
  }
  const opts = cur == "T1" ? [["all", "ทั้งหมด"], ["morning", "เช้า"], ["afternoon", "บ่าย"]] : [["all", "ทั้งหมด"], ["morning", "เช้า"], ["afternoon", "บ่าย"]];
  $("t-log").innerHTML = `
 <div class="card"><h2>ผลงานสะสม · ${cur == "T1" ? "Task 1" : "Task 2"} · ${tk} · ${mdl}</h2><div class="kpi">${kpi}</div></div>
 <div class="card"><div class="ctl">
  <div><label>ตั้งแต่</label><input type="date" id="df" value="${F.from}"></div><div><label>ถึง</label><input type="date" id="dt" value="${F.to}"></div></div>
  <div class="top" style="padding:0 0 8px"><h2 style="margin:0">ประวัติพยากรณ์</h2>
  <div class="seg">${opts.map(([k, l]) => `<button class="${F.task == k ? "on" : ""}" onclick="F.task='${k}';log()">${l}</button>`).join("")}</div></div>
  ${table}</div>`;
  if (cur == "T1" && tk == "KBANK") $("t-log").insertAdjacentHTML("beforeend", kbLogHtml());
  $("df").onchange = (e) => ((F.from = e.target.value), log());
  $("dt").onchange = (e) => ((F.to = e.target.value), log());
}
