// Shared by both pages: formatting, scoring and the results table.

const STOCKS = ["ADVANC", "KBANK"];
const ROUND_NAME = { morning: "เช้า", afternoon: "บ่าย" };

const day = (iso, opt) => new Date(`${iso}T00:00:00+07:00`).toLocaleDateString("th-TH-u-ca-gregory", { timeZone: "Asia/Bangkok", ...opt });
const shortDate = (iso) => day(iso, { day: "numeric", month: "short", year: "2-digit" });
const baht = (x) => x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const signed = (x) => (x > 0 ? "+" : x < 0 ? "−" : "") + baht(Math.abs(x));
const word = (up) => (up ? "Up" : "Not up");

const known = (rows, task) => rows.filter((r) => r.task === task && r.actual !== null && r.actual !== undefined);

function priceScore(rows) {
  const e = known(rows, "price").map((r) => Math.abs(r.pred - r.actual));
  const n = e.length;
  return { n, exact: e.filter((x) => x < 0.005).length, near: e.filter((x) => x <= 1.005).length,
    mae: n ? e.reduce((a, b) => a + b, 0) / n : null, rmse: n ? Math.sqrt(e.reduce((a, b) => a + b * b, 0) / n) : null };
}

function directionScore(rows) {
  const k = known(rows, "direction"), count = (p, a) => k.filter((r) => r.pred === p && r.actual === a).length;
  const tp = count(true, true), fp = count(true, false), fn = count(false, true), tn = count(false, false), n = k.length;
  const d = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  return { n, right: tp + tn, wrong: fp + fn, acc: n ? (100 * (tp + tn)) / n : null,
    f1: 2 * tp + fp + fn ? (200 * tp) / (2 * tp + fp + fn) : null, mcc: d ? (tp * tn - fp * fn) / d : null };
}

const num = (x, digits) => (x === null ? "–" : x.toFixed(digits).replace("-", "−"));
const tile = (name, value, rest) => `<div>${name}<b>${value}</b><span class="mute">${rest}</span></div>`;

/** Score tiles. `full` adds the second line of the blind-test page. */
function tiles(rows, full = false) {
  const round = (r) => rows.filter((x) => x.round === r), p = priceScore(rows), d = directionScore(rows);
  const rmse = (r) => { const s = priceScore(round(r)); return tile(`ราคา RMSE รอบ${ROUND_NAME[r]}`, num(s.rmse, 2), s.n ? `บาท จาก ${s.n} ครั้ง` : "ยังไม่มีผล"); };
  const right = (r) => { const s = directionScore(round(r)); return tile(`Up / Not up รอบ${ROUND_NAME[r]}`, s.n ? `ถูก ${s.right}/${s.n}` : "–", s.n ? `${s.acc.toFixed(1)}% ผิด ${s.wrong}` : "ยังไม่มีผล"); };
  const out = [rmse("morning"), rmse("afternoon"), right("morning"), right("afternoon")];
  if (full) {
    out.push(tile("ราคา RMSE ทั้งสองรอบ", num(p.rmse, 2), `คลาดเฉลี่ย ${num(p.mae, 2)} บาท`),
      tile("ราคาคลาดไม่เกิน 1 บาท", `${p.near}/${p.n}`, `ตรงพอดี ${p.exact}/${p.n}`),
      tile("Up / Not up ทั้งสองรอบ", `ถูก ${d.right}/${d.n}`, `${num(d.acc, 1)}% ผิด ${d.wrong}`),
      tile("Up / Not up MCC", num(d.mcc, 3), `F1 ของ Up ${num(d.f1, 1)}%`));
  }
  return out.join("");
}

const PAGE = 10;

/** The results as one line per date, round and stock, newest first, ten to a page. */
function results(rows, page = 0) {
  const lines = new Map();
  for (const r of rows) {
    const k = `${r.date} ${r.round === "morning" ? 0 : 1} ${r.ticker === "ADVANC" ? 1 : 0}`;
    lines.set(k, { ...lines.get(k), [r.task]: r });
  }
  const sorted = [...lines].sort(([a], [b]) => (a < b ? 1 : -1)).map(([, v]) => v);
  const pages = Math.max(1, Math.ceil(sorted.length / PAGE)), now = Math.min(Math.max(page, 0), pages - 1);
  const has = (r) => r.actual !== null && r.actual !== undefined, wait = (r) => `<span class="mute">${r.closed ? "ตลาดหยุด" : "รอผล"}</span>`;
  const body = sorted.slice(now * PAGE, (now + 1) * PAGE).map(({ price: p, direction: d }) => {
    const r = p || d, e = p && has(p) ? p.pred - p.actual : null;
    return `<tr><th scope="row">${shortDate(r.date)}</th><td>${ROUND_NAME[r.round]}${p?.late || d?.late ? ' <span class="pill">ย้อนหลัง</span>' : ""}</td><td>${r.ticker}</td>` +
      (p ? `<td class="n">${baht(p.pred)}</td><td class="n">${has(p) ? baht(p.actual) : wait(p)}</td><td class="n ${e === null ? "" : Math.abs(e) < 0.005 ? "up" : Math.abs(e) >= 2.995 ? "dn" : ""}">${e === null ? "" : signed(e)}</td>`
        : '<td class="n">–</td><td></td><td></td>') +
      (d ? `<td class="gap">${word(d.pred)}</td><td>${has(d) ? word(d.actual) : wait(d)}</td><td>${has(d) ? (d.pred === d.actual ? '<span class="pill up">ถูก</span>' : '<span class="pill dn">ผิด</span>') : ""}</td>`
        : '<td class="gap">–</td><td></td><td></td>') + "</tr>";
  }).join("");
  const table = `<thead><tr><td colspan="3"></td><th class="n" colspan="3" scope="colgroup">ราคา (บาท)</th><th class="gap" colspan="3" scope="colgroup">Up / Not up</th></tr>
    <tr><th scope="col">วันที่</th><th scope="col">รอบ</th><th scope="col">หุ้น</th><th class="n" scope="col">ทำนาย</th><th class="n" scope="col">จริง</th><th class="n" scope="col">คลาด</th><th class="gap" scope="col">ทำนาย</th><th scope="col">จริง</th><th scope="col">ผล</th></tr></thead>
    <tbody>${body || '<tr><td colspan="9">ยังไม่มีผล</td></tr>'}</tbody>`;
  const pager = pages === 1 ? "" : `<button type="button" class="btn quiet" data-go="-1" ${now === 0 ? "disabled" : ""}>ใหม่กว่า</button>
    <span class="mute" role="status">หน้า ${now + 1} จาก ${pages}</span><button type="button" class="btn" data-go="1" ${now === pages - 1 ? "disabled" : ""}>ถัดไป</button>`;
  return { table, pager, page: now };
}

/** Stock filter, tiles, table and pager of a page; returns the function that draws them again. */
export function resultsView(getRows, full = false) {
  const $ = (id) => document.getElementById(id);
  let stock = "ทั้งหมด", page = 0;
  const draw = () => {
    const rows = getRows().filter((r) => stock === "ทั้งหมด" || r.ticker === stock), view = results(rows, page);
    page = view.page;
    $("pick").innerHTML = ["ทั้งหมด", ...STOCKS].map((t) => `<button type="button" aria-pressed="${t === stock}">${t}</button>`).join("");
    $("tiles").innerHTML = tiles(rows, full);
    $("history").innerHTML = view.table;
    $("pager").innerHTML = view.pager;
  };
  $("pick").addEventListener("click", (e) => {
    if (!e.target.matches("button")) return;
    [stock, page] = [e.target.textContent, 0];
    draw();
    $("pick").querySelector('[aria-pressed="true"]').focus();
  });
  $("pager").addEventListener("click", (e) => {
    const step = Number(e.target.dataset.go);
    if (!step) return;
    page += step;
    draw();
    ($("pager").querySelector(`[data-go="${step}"]:enabled`) || $("pager").querySelector("button:enabled")).focus();
  });
  return (toFirst = false) => { if (toFirst) page = 0; draw(); };
}
