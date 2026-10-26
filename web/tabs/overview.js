// เจ้าของ: คนทำหน้าเว็บ — แท็บภาพรวม (ราคาล่าสุด, พยากรณ์วันนี้, สถานะ Task 4)
// อ่านจาก window.S เท่านั้น ห้ามเรียก Supabase ตรง ๆ
// ---- overview: today's forecast ----
function todayPred(t) {
  const P = PR().filter((p) => p.ticker == t);
  if (!P.length) return null;
  const d = P.reduce((m, p) => (p.target_date > m ? p.target_date : m), ""),
    g = (k) => P.find((p) => p.target_date == d && p.task == k);
  return { d, t1: g("t1_price"), t2: g("t2_direction"), t3: g("t3_parity") };
}
function overview() {
  const t = cur,
    px = S.px[t],
    L = S.last[t],
    p = todayPred(t);
  let price = null,
    base = null,
    when = "";
  if (L) {
    price = +L.close;
    const b = px.filter((r) => r.date < bkk(L.ts));
    base = b.length ? b.at(-1).close : null;
    when = hm(L.ts);
  } else if (px.length) {
    price = px.at(-1).close;
    base = px.length > 1 ? px.at(-2).close : null;
    when = "ปิด " + px.at(-1).date;
  }
  const chg = price != null && base ? price - base : null;
  const ds = S.dec.filter((d) => d.ticker == t && d.status == "filled"),
    pos = ds.length ? +ds.at(-1).target_position : 0;
  const r = sim(t, pf.cap),
    j = S.jobs[0],
    ref = p && px.filter((r) => r.date < p.d).at(-1)?.close;
  const t2 = p?.t2,
    thr = t2 ? +t2.threshold || 0.5 : 0.5,
    pe = p?.t3 ? +p.t3.predicted_value : null;
  const hits = PR().filter((x) => x.ticker == t && x.task == "t2_direction" && x.is_correct != null);
  $("t-ov").innerHTML = `
 <div class="card">${
   price == null
     ? E
     : `<div class="hero"><div><div class="mute">${t} · ราคาล่าช้า ~15 นาที</div>
  <div class="price num">${f2(price)}</div>${chg == null ? "" : `<div class="chg num ${chg >= 0 ? "up" : "dn"}">${chg >= 0 ? "▲" : "▼"} ${f2(Math.abs(chg))} (${((chg / base) * 100).toFixed(2)}%)</div>`}</div>
  <div class="mute">อัปเดต ${when}</div></div>`
 }</div>
 <div class="card"><h2>พยากรณ์ล่าสุด · ${hz == "same_day" ? "Same-Day" : "Next-Day"}${p ? " · " + p.d : ""}</h2>${
   !p
     ? E
     : `<div class="grid">
  <div class="f"><div class="mute">Task 1 · ราคาปิด</div>${p.t1 ? `<div class="big num">${f2(p.t1.predicted_value)}</div>${ref ? pill(p.t1.predicted_value >= ref ? "up" : "dn", ((p.t1.predicted_value / ref - 1) * 100).toFixed(2) + "% จากเมื่อวาน") : ""}` : '<div class="big">—</div>'}</div>
  <div class="f"><div class="mute">Task 2 · ทิศทาง</div>${
    t2
      ? `<div class="big ${t2.predicted_label == "up" ? "up" : "dn"}">${t2.predicted_label == "up" ? "ขึ้น ▲" : "ลง ▼"}</div>
   <div class="bar"><i style="width:${t2.predicted_value * 100}%"></i><b style="left:${thr * 100}%"></b></div>
   <div class="mute num">P(ขึ้น) ${(t2.predicted_value * 100).toFixed(0)}% · threshold ${thr}</div>`
      : '<div class="big">—</div>'
  }</div>
  <div class="f"><div class="mute">Task 3 · เลขจำนวนเต็มของราคาปิด</div>${
    pe != null
      ? `<div class="big">${TH[p.t3.predicted_label] || "—"}</div>
   <div class="bar"><i style="width:${pe * 100}%"></i><b style="left:50%"></b></div><div class="mute num">P(คู่) ${(pe * 100).toFixed(0)}%</div>`
      : p.t3?.predicted_label
        ? `<div class="big">${TH[p.t3.predicted_label] || "—"}</div><div class="mute">โมเดลนี้ไม่ให้ค่าความน่าจะเป็น</div>`
        : '<div class="big">—</div>'
  }</div></div>
  <div class="mute" style="margin-top:8px">${p.t1 ? "model_version " + esc(p.t1.model_version) : ""}</div>`
 }</div>
 <div class="card"><h2>สถานะ Task 4</h2><div class="grid">
  <div><div class="mute">ตำแหน่งปัจจุบัน</div><b>${pos > 0 ? "ถือ Long" : pos < 0 ? "ถือ Short" : "ยังไม่ถือ"}</b> ${ds.length ? pill("n", "rule: " + ds.at(-1).rule_name) : ""}</div>
  <div><div class="mute">มูลค่าพอร์ตจำลอง</div><b class="num">${r ? "฿" + f2(r.eq.at(-1)) : "—"}</b></div>
  <div><div class="mute">ทายทิศทางถูก</div><b class="num">${hits.length ? hits.filter((x) => x.is_correct).length + "/" + hits.length : "—"}</b></div>
  <div><div class="mute">งานล่าสุด</div>${j ? `<b>${esc(j.job)}</b> ${pill(j.status == "ok" ? "up" : j.status == "failed" ? "dn" : "n", j.status || "running")}` : "—"}</div></div></div>`;
}