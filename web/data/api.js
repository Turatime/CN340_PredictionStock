// เจ้าของ: คนทำ Supabase — สร้าง window.S และ load() (ถ้าไม่มี config.js จะใช้ data/mock.js)
// ---- config + state ----
const C = window.CFG || {},
  TICKERS = ["ADVANC", "KBANK"],
  CFGOK = C.SUPABASE_URL && !C.SUPABASE_URL.includes("YOUR-");
const S = {
  px: { ADVANC: [], KBANK: [] },
  pred: [],
  dec: [],
  last: {},
  jobs: [],
  models: [],
  at: null,
  err: "",
};

if (CFGOK) window.sb = supabase.createClient(C.SUPABASE_URL, C.SUPABASE_ANON_KEY);

// ---- load from Supabase (anon key, read-only) ----
async function all(q) {
  let o = [],
    i = 0;
  for (;;) {
    const r = await q().range(i, i + 999);
    if (r.error) throw r.error;
    o.push(...r.data);
    if (r.data.length < 1000) return o;
    i += 1000;
  }
}
async function load() {
  try {
    if (!CFGOK || C.USE_MOCK) {
      Object.assign(S, structuredClone(window.MOCK));
      S.at = new Date();
      S.err = "";
      return;
    }
    const db = window.sb;
    const [px, pred, dec, jobs, models] = await Promise.all([
      all(() =>
        db.from("prices_daily").select("ticker,date,open,close,close_raw").order("date").order("ticker"),
      ),
      all(() => db.from("predictions").select("*").order("id")),
      all(() => db.from("task4_decisions").select("*").neq("action", "hold").order("bar_ts").order("id")),
      db.from("job_runs").select("*").order("started_at", { ascending: false }).limit(15),
      db.from("model_runs").select("*").order("trained_at", { ascending: false }).limit(30),
    ]);
    TICKERS.forEach(
      (t) =>
        (S.px[t] = px
          .filter((r) => r.ticker == t)
          .map((r) => {
            const k = r.close_raw / r.close; // adjusted -> raw factor
            return { date: r.date, open: r.open * k, close: +r.close_raw };
          })),
    );
    S.pred = pred;
    S.dec = dec;
    S.jobs = jobs.data || [];
    S.models = models.data || [];
    for (const t of TICKERS) {
      const r = await db
        .from("prices_intraday")
        .select("ts,close")
        .eq("ticker", t)
        .order("ts", { ascending: false })
        .limit(1);
      S.last[t] = r.data?.[0];
    }
    S.at = new Date();
    S.err = "";
  } catch (e) {
    S.err = e.message || String(e);
  }
}