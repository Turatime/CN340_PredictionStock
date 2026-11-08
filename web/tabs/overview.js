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
  if (!r) return `<div class="f"><div class="mute">${SN[ss]}</div><div class="big">—</div><div class="mute">ยังไม่ได้ทาย</div></div>`;
  const row = (k, p, u) => `<div class="mute num" style="margin-top:6px">${k} · P(ขึ้น) ${(p * 100).toFixed(0)}% → <b class="${u ? "up" : "dn"}">${u ? "ขึ้น" : "ไม่ขึ้น"}</b></div>
   <div class="bar"><i style="width:${p * 100}%"></i><b style="left:50%"></b></div>`;
  return `<div class="f"><div class="mute">${SN[ss]} · ${r.target_date}</div>
   <div class="big ${r.answer_up == null ? "" : r.answer_up ? "up" : "dn"}">${r.answer_up == null ? "ยังไม่เลือกโมเดล" : upTxt(r.answer_up)}</div>
   <div class="mute">${r.answer_up == null ? "ตั้ง submit ใน blind_config.json" : "คำตอบที่ส่ง · " + esc(r.submit_model)}</div>
   ${FAM[mdl].map((k) => row(k, +r["p_" + k], r["up_" + k])).join("")}
   <div class="mute" style="margin-top:6px">ผลจริง ${r.actual_up == null ? "รอผล" : upTxt(r.actual_up)} · เทรน ${r.n_train} เซสชัน</div>
   <div class="mute">${rp(r) ? pill("n", "replay · ไม่ได้ส่งจริง") + " " : ""}ทายเมื่อ ${hm(r.made_at)}</div></div>`;
}
// Task 1: CNN ไม่ได้ส่งสด จึงแสดงผล val เทียบกับโมเดลที่ใช้จริง
function t1Cnn() {
  const rows = ["morning", "afternoon"].map((rd) => {
    const v = VAL[rd], c = v.rows.find((x) => x[0] == "CNN"), m = v.rows.find((x) => x[0] == v.live);
    return `<tr><td>${rd == "morning" ? "เช้า" : "บ่าย"}</td><td class="r num">${v.days}</td><td class="r num">${c[1].toFixed(3)}</td><td class="r num">${m[1].toFixed(3)} (${v.live})</td><td>${pill("dn", "แพ้ naive")}</td></tr>`;
  }).join("");
  return `<div class="card"><h2>ADVANC · CNN (Task 1)</h2>
   <div class="mute" style="padding:4px 0 10px">CNN อ่านภาพกราฟแท่งเทียน แต่แพ้ naive ทั้งสองรอบบน val จึงไม่ได้ใช้ส่งจริง ไม่มีพยากรณ์สดของ CNN</div>
   <div class="tbl"><table><tr><th>รอบ</th><th class="r">วัน val</th><th class="r">CNN</th><th class="r">โมเดลที่ใช้จริง</th><th>ผล</th></tr>${rows}</table></div>
   <div class="mute" style="margin-top:8px">ตัวเลข = RMSE เทียบ naive (ต่ำกว่า 1 ดีกว่า naive) · val 30 เม.ย.-28 ต.ค. 2026</div></div>`;
}
// KBANK Task 1: ยังไม่มีพยากรณ์สด แสดงผลทดสอบช่วงพัฒนาเป็นการ์ดต่อรอบ (รูปแบบเดียวกับ ADVANC)
const kbM = () => (mdl == "ML" ? { k: "mlp", name: "MLP" } : { k: "cnn", name: "CNN" });
const kbPct = (v, n) => { const p = (v / n - 1) * 100; return (p >= 0 ? "+" : "") + p.toFixed(1) + "%"; };
const kbDays = (split) => { const [t, v] = split.split("/"); return `ฝึก ${t} วัน · ทดสอบ ${v} วัน`; };
function kb1Card(r, m) {
  const win = r[m.k] < r.naive;
  return `<div class="f"><div class="mute">${r.t}</div>
   <div class="big num">${f2(r[m.k])} <span class="mute">บาท</span></div>
   ${pill(win ? "up" : "dn", (win ? "ชนะ naive " : "แพ้ naive ") + kbPct(r[m.k], r.naive))}
   <div class="mute" style="margin-top:6px">ความคลาดของ ${m.name} (RMSE) · naive คลาด ${f2(r.naive)} บาท</div>
   <div class="mute">${kbDays(r.split)}</div></div>`;
}
function kb1Overview() {
  const m = kbM(), wins = KB1.full.filter((r) => r[m.k] < r.naive).length;
  const caveat = wins ? `<div class="mute" style="margin-top:8px">${m.name} คลาดน้อยกว่า naive ในบางรอบ แต่ยังไม่ผ่านเกณฑ์ที่ตั้งไว้ก่อนรัน (ต้องชนะทุก seed ทั้งสองช่วงเวลา) จึงยังแนะนำ naive</div>` : "";
  return `<div class="card"><h2>KBANK · ผลทดสอบ · ${m.name}</h2>
   <div class="grid">${KB1.full.map((r) => kb1Card(r, m)).join("")}</div></div>
   <div class="card"><h2>สรุป</h2>
   <div class="mute">${mdl == "ML" && T1().length ? "KBANK Task 1 ส่ง <b>naive</b> (ทายว่าราคาไม่เปลี่ยนจากราคาฐาน) ตามผลทดสอบนี้ ยังไม่มีโมเดลที่ผ่านเกณฑ์" : "ยังไม่มีพยากรณ์สดของ KBANK Task 1"} · ตามเกณฑ์ที่ตั้งไว้ก่อนรัน ผลทดสอบแนะนำ <b>naive</b> ทุกรอบ (naive = ทายว่าราคาไม่เปลี่ยนจากราคาฐาน)</div>
   <div class="mute" style="margin-top:8px">ผลชนะ naive ${wins}/${KB1.full.length} รอบ · RMSE เป็นบาท ต่ำกว่าดีกว่า · ทดสอบแค่ 5 วัน จึงสรุปไม่ได้</div>${caveat}</div>`;
}
function overview() {
  const none = (why) => `<div class="card"><h2>${tk} · ${cur == "T1" ? "Task 1" : "Task 2"}</h2><div class="mute" style="padding:8px 0">${why}</div></div>`;
  if (cur == "T1" && tk == "KBANK" && (mdl == "CNN" || !T1().length)) return ($("t-ov").innerHTML = kb1Overview());
  if (cur == "T1" && mdl == "CNN") return ($("t-ov").innerHTML = t1Cnn());
  $("t-ov").innerHTML =
    cur == "T1"
      ? `<div class="card"><h2>${tk} · พยากรณ์ล่าสุด · ML</h2>
        <div class="grid">${t1Card("morning")}${t1Card("afternoon")}</div></div>
        <div class="card"><h2>กติกา</h2><div class="mute">ทายราคาปิดช่วงเช้า (ส่งก่อน 09:30) และราคาปิดวัน (ส่งก่อน 13:00) ทุกวันทำการ · ราคาล่าช้า ~15 นาที</div></div>${tk == "KBANK" ? kb1Overview() : ""}`
      : `<div class="card"><h2>${tk} · พยากรณ์ล่าสุด · ${mdl} (blind test 9-13 พ.ย.)</h2>
        <div class="grid">${t2Card("morning")}${t2Card("afternoon")}</div></div>
        <div class="card"><h2>กติกา</h2><div class="mute">ทายว่าราคาปิดท้ายเซสชันสูงกว่าราคาเปิดต้นเซสชันหรือไม่ (เช้า ส่งก่อน 09:30, บ่าย ส่งก่อน 13:00) · ระบบรันทุกโมเดลและเก็บไว้ทั้งหมด</div></div>`;
}
