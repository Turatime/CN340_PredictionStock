// เจ้าของ: คนทำหน้าเว็บ — แท็บ Log พยากรณ์ (ผลงานสะสม, ประวัติพยากรณ์, รายการเทรด Task 4)
// ---- log: past forecasts + trades ----
const inR = (d) => (!F.from || d >= F.from) && (!F.to || d <= F.to);
function log() {
  const P = PR().filter((x) => x.ticker == cur && inR(x.target_date) && (F.bf || !x.is_backfill));
  const rows = P.filter((x) => F.task == "all" || x.task == F.task).sort((a, b) =>
    a.target_date < b.target_date ? 1 : a.target_date > b.target_date ? -1 : a.task < b.task ? -1 : 1,
  );
  const t1 = P.filter((x) => x.task == "t1_price" && x.abs_error != null),
    acc = (k) => {
      const a = P.filter((x) => x.task == k && x.is_correct != null);
      return a.length ? ((a.filter((x) => x.is_correct).length / a.length) * 100).toFixed(0) + "%" : "—";
    };
  const mae = t1.length ? f2(t1.reduce((s, x) => s + +x.abs_error, 0) / t1.length) : "—",
    mape = t1.length
      ? ((t1.reduce((s, x) => s + x.abs_error / x.actual_value, 0) / t1.length) * 100).toFixed(2) + "%"
      : "—";
  const show = (x) =>
    x.task == "t1_price"
      ? f2(x.predicted_value)
      : TH[x.predicted_label] +
        (x.task == "t2_direction" ? " " + (x.predicted_value * 100).toFixed(0) + "%" : "");
  const act = (x) =>
    x.actual_value == null ? "—" : x.task == "t1_price" ? f2(x.actual_value) : TH[x.actual_label];
  const res = (x) =>
    x.actual_value == null
      ? pill("n", "รอผล")
      : x.task == "t1_price"
        ? // ราคาทายถูกปัดลงช่องราคาแล้ว: ต้องตรงกับราคาปิดจริงเป๊ะถึงนับว่าถูก ไม่งั้นบอกว่าคลาดกี่บาท
          +x.abs_error === 0
          ? pill("up", "ถูก (ตรงเป๊ะ)")
          : pill("dn", "ผิด") + ' <span class="mute">คลาด ' + f2(x.abs_error) + " บาท</span>"
        : pill(x.is_correct ? "up" : "dn", x.is_correct ? "ถูก" : "พลาด");
  const T = S.dec
    .filter((d) => d.ticker == cur && inR(bkk(d.decided_at)) && (F.bf || !d.is_backfill))
    .reverse()
    .slice(0, 50);
  $("t-log").innerHTML = `
 <div class="card"><h2>ผลงานสะสม · ${cur}</h2><div class="kpi">
  <div>Task 1 MAE<b class="num">${mae}</b></div><div>Task 1 MAPE<b class="num">${mape}</b></div>
  <div>Task 2 Accuracy<b class="num">${acc("t2_direction")}</b></div><div>Task 3 Accuracy<b class="num">${acc("t3_parity")}</b></div></div></div>
 <div class="card"><div class="ctl">
  <div><label>ตั้งแต่</label><input type="date" id="df" value="${F.from}"></div><div><label>ถึง</label><input type="date" id="dt" value="${F.to}"></div>
  <div><label>&nbsp;</label><label style="display:flex;gap:6px;align-items:center;color:var(--ink)"><input type="checkbox" id="bf" ${F.bf ? "checked" : ""}> รวมข้อมูล backfill</label></div></div>
  <div class="top" style="padding:0 0 8px"><h2 style="margin:0">ประวัติพยากรณ์</h2>
  <div class="seg">${[
    ["all", "ทั้งหมด"],
    ["t1_price", "ราคา"],
    ["t2_direction", "ทิศทาง"],
    ["t3_parity", "คู่/คี่"],
  ]
    .map(([k, l]) => `<button class="${F.task == k ? "on" : ""}" onclick="F.task='${k}';log()">${l}</button>`)
    .join("")}</div></div>
  ${
    rows.length
      ? `<div class="tbl"><table><tr><th>วันที่</th><th>Task</th><th class="r">ที่ทาย</th><th class="r">ที่เกิดจริง</th><th>ผล</th><th>โมเดล</th></tr>
  ${rows
    .map(
      (
        x,
      ) => `<tr><td>${x.target_date}</td><td>${{ t1_price: "Task 1", t2_direction: "Task 2", t3_parity: "Task 3" }[x.task]}</td><td class="r num">${show(x)}</td><td class="r num">${act(x)}</td><td>${res(x)}</td>
  <td>${pill("n", x.model_version || "—")}${x.is_backfill ? " " + pill("n", "backfill") : ""}</td></tr>`,
    )
    .join("")}</table></div>`
      : E
  }</div>
 <div class="card"><h2>รายการเทรด Task 4 · ${cur}</h2>${
   T.length
     ? `<div class="tbl"><table><tr><th>เวลา</th><th>คำสั่ง</th><th class="r">ราคาที่เห็น</th><th class="r">ราคา fill</th><th>สถานะ</th><th>เหตุผล</th></tr>
  ${T.map((d) => `<tr><td>${hm(d.decided_at)}</td><td>${esc(d.action)}${d.is_backfill ? " " + pill("n", "backfill") : ""}</td><td class="r num">${f2(d.price_seen)}</td><td class="r num">${d.fill_price ? f2(d.fill_price) : "—"}</td><td>${pill(d.status == "filled" ? "up" : "n", d.status)}</td><td>${esc(d.reason)}</td></tr>`).join("")}</table></div>`
     : E
 }</div>`;
  $("df").onchange = (e) => {
    F.from = e.target.value;
    log();
  };
  $("dt").onchange = (e) => {
    F.to = e.target.value;
    log();
  };
  $("bf").onchange = (e) => {
    F.bf = e.target.checked;
    log();
    overview();
  };
}