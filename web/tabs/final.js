// แท็บผลสุดท้าย: ตัวเลขจากสไลด์นำเสนอ (data/final.js) ไม่ขึ้นกับ Supabase
const sg = (n) => (n > 0 ? "+" + n : n < 0 ? "−" + Math.abs(n) : "0");
const errCell = (e) => `<td class="r num ${e === 0 ? "up" : Math.abs(e) >= 3 ? "dn" : ""}">${sg(e)}</td>`;
const ratioCell = (r) => `<td class="r num ${r < 1 ? "up" : r > 1 ? "dn" : ""}">${r.toFixed(3)}</td>`;
const mark = (ok) => (ok ? '<span class="up">✓</span>' : '<span class="dn">×</span>');
const upDn = (u) => (u ? '<span class="up">ขึ้น</span>' : '<span class="dn">ไม่ขึ้น</span>');

function finT1() {
  const A = FINAL.t1;
  const rows = A.map(([d, r, as, aa, ks, ka]) =>
    `<tr><td>${d} · ${r}</td><td class="r num">${as}</td><td class="r num">${aa}</td>${errCell(as - aa)}
     <td class="r num">${ks}</td><td class="r num">${ka}</td>${errCell(ks - ka)}</tr>`).join("");
  const sum = FINAL.t1sum.map(([n, m, nv, r, mae, w1, ex]) =>
    `<tr${n.startsWith("ทั้ง") && !n.includes("ADVANC") && !n.includes("KBANK") ? ' style="font-weight:700"' : ""}><td>${n}</td><td class="r num">${m.toFixed(2)}</td><td class="r num">${nv.toFixed(2)}</td>${ratioCell(r)}
     <td class="r num">${mae.toFixed(1)}</td><td class="r num">${w1}</td><td class="r num">${ex}</td></tr>`).join("");
  return `<div class="card"><h2>Task 1 · ทายราคาปิด · blind test 9-13 พ.ย. (ราคาที่ส่ง เทียบราคาจริง)</h2>
   <div class="tbl"><table><tr><th>เซสชัน</th><th class="r">ADVANC ส่ง</th><th class="r">จริง</th><th class="r">คลาด</th><th class="r">KBANK ส่ง</th><th class="r">จริง</th><th class="r">คลาด</th></tr>${rows}</table></div>
   <div class="mute" style="margin-top:8px">ราคาเป็นบาท · คลาด = ที่ส่ง − ที่เกิดจริง · เขียว = ตรงเป๊ะ, แดง = คลาด 3 บาทขึ้นไป · ADVANC ส่งจากโมเดล ML, KBANK ส่ง naive (ราคาฐานเดิม)</div></div>
   <div class="card"><h2>Task 1 · สรุป blind test รายชุด (ratio ต่ำกว่า 1 = ดีกว่า naive)</h2>
   <div class="tbl"><table><tr><th>ชุด</th><th class="r">RMSE โมเดล</th><th class="r">RMSE naive</th><th class="r">ratio</th><th class="r">MAE</th><th class="r">ภายใน 1 บาท</th><th class="r">ตรงเป๊ะ</th></tr>${sum}</table></div>
   <div class="mute" style="margin-top:8px">RMSE และ MAE เป็นบาท · แต่ละรอบมี 5 พยากรณ์ จึงสรุปทางสถิติไม่ได้ · ADVANC บ่ายคือชุดเดียวที่ช่วงพัฒนาเห็นสัญญาณ (0.970) แต่ใน blind test แพ้ naive (1.581)</div></div>`;
}

function finT2() {
  const S = FINAL.sess;
  const block = (tkr) => {
    const d = FINAL.t2[tkr], names = Object.keys(d.m);
    const hit = (arr) => arr.filter(Boolean).length;
    const sentOk = d.up.map((u, i) => d.sent[i] === u);
    const nuOk = d.up.map((u) => !u);
    const rows = S.map((s, i) => `<tr><td>${s}</td><td>${upDn(d.up[i])}</td>
      <td>${upDn(d.sent[i])} ${mark(sentOk[i])}</td>${names.map((n) => `<td class="r">${mark(d.m[n][i] == "o")}</td>`).join("")}<td class="r">${mark(nuOk[i])}</td></tr>`).join("");
    const tot = `<tr style="font-weight:700"><td>ถูกกี่เซสชัน (จาก 10)</td><td></td><td class="num">${hit(sentOk)}</td>${names.map((n) => `<td class="r num">${[...d.m[n]].filter((c) => c == "o").length}</td>`).join("")}<td class="r num">${hit(nuOk)}</td></tr>`;
    return `<div class="card"><h2>Task 2 · ${tkr} · ทายขึ้น/ไม่ขึ้นรายเซสชัน · blind test 9-13 พ.ย.</h2>
     <div class="tbl"><table><tr><th>เซสชัน</th><th>ที่เกิดจริง</th><th>ที่ส่งอาจารย์</th>${names.map((n) => `<th class="r">${n}</th>`).join("")}<th class="r">ตอบไม่ขึ้นเสมอ</th></tr>${rows}${tot}</table></div></div>`;
  };
  const sum = FINAL.t2sum.map(([n, r, a, ci, f1, mcc]) =>
    `<tr${n == "ที่ส่งอาจารย์จริง" ? ' style="font-weight:700"' : ""}><td>${n}</td><td class="r num">${r}/20</td><td class="r num">${a.toFixed(1)}%</td><td class="r num">${ci}</td><td class="r num">${f1.toFixed(1)}</td><td class="r num ${mcc > 0 ? "up" : mcc < 0 ? "dn" : ""}">${mcc >= 0 ? "+" : "−"}${Math.abs(mcc).toFixed(3)}</td></tr>`).join("");
  return block("ADVANC") + block("KBANK") +
    `<div class="card"><h2>Task 2 · สรุป blind test 20 เซสชัน (2 หุ้น × 2 รอบ × 5 วัน)</h2>
   <div class="tbl"><table><tr><th>โมเดล</th><th class="r">ถูก</th><th class="r">accuracy</th><th class="r">ช่วงเชื่อมั่น 95%</th><th class="r">F1 "ขึ้น"</th><th class="r">MCC</th></tr>${sum}</table></div>
   <div class="mute" style="margin-top:8px">ขึ้นจริง 8 จาก 20 เซสชัน (ADVANC 5, KBANK 3) · ✓ ทายถูก, × ผิด · คำตอบที่ส่งคือ "ไม่ขึ้น" ทุกเซสชันยกเว้น 2 เซสชันที่ส่ง "ขึ้น" (KBANK 9 พ.ย. เช้า, ADVANC 11 พ.ย. เช้า) · ANN ถูก 13 มากกว่า "ไม่ขึ้นเสมอ" แค่ 1 เซสชัน (= 5 จุด%) แยกจากโชคไม่ได้ · พยากรณ์ 8 จาก 20 ครั้งส่งทันเวลา อีก 12 ครั้ง GitHub Actions เริ่มช้า 5-8 ชั่วโมง</div></div>`;
}

function finDev() {
  const a = FINAL.t1dev.map(([n, ml, cnn, sent]) =>
    `<tr><td>${n}</td>${ratioCell(ml)}${ratioCell(cnn)}<td>${pill(sent == "ML" ? "up" : "n", sent == "ML" ? "ML (ส่งจริง)" : "naive (ส่งจริง)")}</td></tr>`).join("");
  const b = FINAL.t2dev.map(([n, acc, f1, mcc]) =>
    `<tr><td>${n}</td><td class="r num">${acc.toFixed(1)}%</td><td class="r num">${f1.toFixed(1)}</td><td class="r num ${mcc > 0 ? "up" : mcc < 0 ? "dn" : ""}">${mcc >= 0 ? "+" : "−"}${Math.abs(mcc).toFixed(3)}</td></tr>`).join("");
  return `<div class="card"><h2>ช่วงพัฒนา · Task 1 · 184 วันทำการ (RMSE ÷ naive, ต่ำกว่า 1 ดีกว่า)</h2>
   <div class="tbl"><table><tr><th>ชุด</th><th class="r">ML ที่ดีที่สุด</th><th class="r">CNN</th><th>ที่ส่งสด</th></tr>${a}</table></div>
   <div class="mute" style="margin-top:8px">CNN ไม่ผ่านเกณฑ์ (ต้องชนะ naive เกิน 1 SE) ในทั้ง 4 ชุด จึงไม่ถูกส่ง · ADVANC บ่าย 0.970 เป็นสัญญาณเดียวและไม่นิ่งตามเวลา (1.046 ช่วง ม.ค.-เม.ย., 0.908 ช่วง พ.ค.-ต.ค.)</div></div>
   <div class="card"><h2>ช่วงพัฒนา · Task 2 · 194 เซสชัน (walk-forward, embargo 5 วัน)</h2>
   <div class="tbl"><table><tr><th>โมเดล</th><th class="r">accuracy</th><th class="r">F1 "ขึ้น"</th><th class="r">MCC</th></tr>${b}</table></div>
   <div class="mute" style="margin-top:8px">ไม่มีโมเดลไหนชนะ "ไม่ขึ้นเสมอ" (66.0%) ด้าน accuracy · MCC ดีที่สุดคือ Logistic +0.105 แต่ช่วงเชื่อมั่น bootstrap ยังคร่อม 0</div></div>`;
}

function finalTab() {
  const k = (t, v, s) => `<div>${t}<b class="num">${v}</b><span class="mute">${s}</span></div>`;
  $("t-fin").innerHTML = `
   <div class="card"><h2>ผลสุดท้าย · ทายราคาปิดและทายขึ้น/ไม่ขึ้น · ADVANC และ KBANK</h2>
    <div class="mute" style="padding-bottom:10px">ผลที่ส่งจริงใน blind test 9-13 พ.ย. 2026 (20 พยากรณ์ต่อ Task) และผลช่วงพัฒนา คัดจากสไลด์ CN340 Final Presentation ${FINAL.asOf}</div>
    <div class="kpi">
     ${k("Task 1 · RMSE ÷ naive", "1.026", "โมเดล 2.80 · naive 2.73 บาท")}
     ${k("Task 1 · คลาดไม่เกิน 1 บาท", "13/20", "naive ก็ 13/20")}
     ${k("Task 2 · ที่ส่งอาจารย์ถูก", "12/20", "60% · MCC +0.068")}
     ${k("Task 2 · ตอบ “ไม่ขึ้น” เสมอ", "12/20", "60% · ANN ดีสุด 13/20")}
    </div>
    <div class="mute" style="margin-top:12px"><b>สรุป:</b> ไม่มีโมเดลชนะ naive หรือกฎง่ายๆ อย่างมีนัยสำคัญ ทั้งช่วงพัฒนาและ blind test · สัญญาณเดียวคือ ADVANC รอบบ่าย (0.970 บน 184 วัน) แต่ blind test 5 วันได้ 1.581 ยังยืนยันไม่ได้ · KBANK Task 1 ส่ง naive ทั้งหมด</div></div>
   ${finT1()}${finT2()}${finDev()}
   <div class="card"><div class="mute">ตัวเลขทั้งหมดคัดจากสไลด์ ไม่ได้คำนวณใหม่ในหน้านี้ · log พยากรณ์สดจากฐานข้อมูล (มีแถว replay ที่ส่งช้า) อยู่ที่แท็บ "Log พยากรณ์" · วิธีทำและตำแหน่งไฟล์อยู่ใน README ของ repo</div></div>`;
}
