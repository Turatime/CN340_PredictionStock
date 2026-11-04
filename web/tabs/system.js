// แท็บสถานะระบบ: งานล่าสุด ความสดของข้อมูล และครั้งที่ระบบต้อง fallback
function system() {
  const last = (a) => a.reduce((m, x) => (!m || x.made_at > m ? x.made_at : m), "");
  const l1 = last(S.t1);
  const miss1 = S.t1.filter((x) => x.actual_price == null).length;
  const fbs = S.t1.filter(fb).slice(0, 10);
  $("t-sys").innerHTML = `<div class="card"><h2>สถานะข้อมูล</h2><div class="tbl"><table>
 <tr><th>งาน</th><th>พยากรณ์ล่าสุดเมื่อ</th><th class="r">จำนวนแถว</th><th class="r">รอผลจริง</th></tr>
 <tr><td>Task 1 · ADVANC ทายราคา (ทุกวันทำการ 08:30 / 12:35)</td><td>${l1 ? hm(l1) : "—"}</td><td class="r num">${S.t1.length}</td><td class="r num">${miss1}</td></tr>
 ${["ADVANC", "KBANK"].map((t) => {
   const a = S.t2.filter((x) => x.ticker == t);
   return `<tr><td>Task 2 · ${t} ขึ้น/ไม่ขึ้น (9-13 พ.ย.)</td><td>${a.length ? hm(last(a)) : "—"}</td><td class="r num">${a.length}</td><td class="r num">${a.filter((x) => x.actual_up == null).length}</td></tr>`;
 }).join("")}</table></div></div>
 <div class="card"><h2>ครั้งที่ส่ง naive แทนโมเดล (Task 1)</h2>${
   fbs.length
     ? `<div class="tbl"><table><tr><th>วันที่</th><th>รอบ</th><th>วิธี</th><th>เหตุผล</th></tr>${fbs.map((x) => `<tr><td>${x.target_date}</td><td>${x.round}</td><td>${esc(x.method)}</td><td>${esc(x.note || "")}</td></tr>`).join("")}</table></div>`
     : '<div class="mute" style="padding:8px 0">ยังไม่มี</div>'
 }</div>`;
}
