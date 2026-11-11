// โหลดข้อมูลจาก Supabase (anon key, อ่านอย่างเดียว) เข้า window.S
// task1_predictions: ADVANC ทายราคาปิดช่วงเช้า / ปิดวัน · task2_predictions: KBANK ทายขึ้น/ไม่ขึ้นรายเซสชัน
const C = window.CFG || {},
  CFGOK = C.SUPABASE_URL && !C.SUPABASE_URL.includes("YOUR-");
const S = { t1: [], t2: [], at: null, err: "" };

async function rest(table, order) {
  const r = await fetch(`${C.SUPABASE_URL}/rest/v1/${table}?select=*&order=${order}&limit=2000`, {
    headers: { apikey: C.SUPABASE_ANON_KEY, Authorization: `Bearer ${C.SUPABASE_ANON_KEY}` },
  });
  if (!r.ok) throw new Error(`${table}: HTTP ${r.status}`);
  return r.json();
}
async function load() {
  try {
    if (!CFGOK) throw new Error("ไม่พบ config.js");
    [S.t1, S.t2] = await Promise.all([
      rest("task1_predictions", "target_date.desc,round.asc"),
      rest("task2_predictions", "target_date.desc,session.asc"),
    ]);
    S.at = new Date();
    S.err = "";
  } catch (e) {
    S.err = e.message || String(e);
  }
}
