// แท็บภาพรวม: พยากรณ์ล่าสุดของ Task ที่เลือก
const RN = { morning: "รอบเช้า (ก่อน 09:30)", afternoon: "รอบบ่าย (ก่อน 13:00)" };
const SN = { morning: "เซสชันเช้า", afternoon: "เซสชันบ่าย" };
const upTxt = (u) => (u ? "ขึ้น ▲" : "ไม่ขึ้น ▼");
const fb = (r) => String(r.method || "").startsWith("naive-fallback");
const rp = (r) => String(r.note || "").startsWith("replay");

function t1Card(rd) {
  const r = T1().find((x) => x.round == rd);
  if (!r) return `<div class="f"><div class="mute">${RN[rd]}</div><div class="big">—</div></div>`;
  const d = +r.predicted_price - +r.base;
  return `<div class="f"><div class="mute">${RN[rd]} · ${r.target_date}</div>
   <div class="big num">${f2(r.predicted_price)}</div>
   ${pill(d >= 0 ? "up" : "dn", (d >= 0 ? "+" : "") + f2(d) + " จากฐาน " + f2(r.base))}
   <div class="mute" style="margin-top:6px">${
     r.actual_price == null ? "รอราคาจริง" : "จริง " + f2(r.actual_price) + " · คลาด " + f2(r.abs_error)
   }</div>
   <div class="mute">${pill(fb(r) ? "dn" : "n", r.method || "—")}${rp(r) ? " " + pill("n", "replay · ไม่ได้ส่งจริง") : ""} ${hm(r.made_at)}</div>${r.note ? `<div class="mute">${esc(r.note)}</div>` : ""}</div>`;
}
function t2Card(ss) {
  const r = T2().find((x) => x.session == ss);
  if (!r) return `<div class="f"><div class="mute">${SN[ss]}</div><div class="big">—</div></div>`;
  const row = (k, p, u) => `<div class="mute num" style="margin-top:6px">${k} · P(ขึ้น) ${(p * 100).toFixed(0)}% → <b class="${u ? "up" : "dn"}">${u ? "ขึ้น" : "ไม่ขึ้น"}</b></div>
   <div class="bar"><i style="width:${p * 100}%"></i><b style="left:50%"></b></div>`;
  return `<div class="f"><div class="mute">${SN[ss]} · ${r.target_date}</div>
   <div class="big ${r.answer_up == null ? "" : r.answer_up ? "up" : "dn"}">${r.answer_up == null ? "ยังไม่เลือกโมเดล" : upTxt(r.answer_up)}</div>
   <div class="mute">${r.answer_up == null ? "ตั้ง submit ใน blind_config.json" : "คำตอบที่ส่ง · " + esc(r.submit_model)}</div>
   ${row("logreg", +r.p_logreg, r.up_logreg)}${row("ann", +r.p_ann, r.up_ann)}${row("cnn", +r.p_cnn, r.up_cnn)}
   <div class="mute" style="margin-top:6px">ผลจริง ${r.actual_up == null ? "รอผล" : upTxt(r.actual_up)} · เทรน ${r.n_train} เซสชัน</div></div>`;
}
function overview() {
  const none = (why) => `<div class="card"><h2>${tk} · ${cur == "T1" ? "Task 1" : "Task 2"}</h2><div class="mute" style="padding:8px 0">${why}</div></div>`;
  if (cur == "T1" && tk != "ADVANC")
    return ($("t-ov").innerHTML = none("ยังไม่มีระบบพยากรณ์สด Task 1 ของ KBANK (ตอนนี้มีเฉพาะ ADVANC)"));
  $("t-ov").innerHTML =
    cur == "T1"
      ? `<div class="card"><h2>${tk} · พยากรณ์ล่าสุด</h2>
        <div class="grid">${t1Card("morning")}${t1Card("afternoon")}</div></div>
        <div class="card"><h2>กติกา</h2><div class="mute">ทายราคาปิดช่วงเช้า (ส่งก่อน 09:30) และราคาปิดวัน (ส่งก่อน 13:00) ทุกวันทำการ · ราคาล่าช้า ~15 นาที</div></div>`
      : `<div class="card"><h2>${tk} · พยากรณ์ล่าสุด (blind test 9-13 พ.ย.)</h2>
        <div class="grid">${t2Card("morning")}${t2Card("afternoon")}</div></div>
        <div class="card"><h2>กติกา</h2><div class="mute">ทายว่าราคาปิดท้ายเซสชันสูงกว่าราคาเปิดต้นเซสชันหรือไม่ (เช้า ส่งก่อน 09:30, บ่าย ส่งก่อน 13:00) · ระบบรันทุกโมเดลและเก็บไว้ทั้งหมด</div></div>`;
}
