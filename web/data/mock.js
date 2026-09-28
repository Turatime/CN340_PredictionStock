// เจ้าของ: คนทำ Supabase — ข้อมูลปลอมรูปเดียวกับ window.S (ใช้เมื่อไม่มี config.js หรือตั้ง USE_MOCK:true)
window.MOCK = (function () {
  let s = 7;
  const R = () => (s = (s * 16807) % 2147483647) / 2147483647;
  const iso = (d) => d.toLocaleDateString("sv-SE", { timeZone: "Asia/Bangkok" });
  const days = [];
  for (let d = new Date(), n = 0; n < 16; d = new Date(d - 864e5))
    if (![0, 6].includes(d.getDay())) {
      days.unshift(iso(d));
      n++;
    }
  const M = { px: {}, pred: [], dec: [], last: {}, jobs: [], models: [], at: null, err: "" },
    base = { ADVANC: 312, KBANK: 158 };
  let id = 1;
  const at = (d, h) => `${d}T${h}:00:00Z`;
  for (const t of Object.keys(base)) {
    let p = base[t];
    const px = days.map((d) => {
      const o = p * (1 + (R() - 0.5) * 0.01);
      p = o * (1 + (R() - 0.48) * 0.02);
      return { date: d, open: +o.toFixed(2), close: +p.toFixed(2) };
    });
    const hist = px.slice(0, -1);
    M.px[t] = hist;
    M.last[t] = { ts: new Date().toISOString(), close: hist.at(-1).close * (1 + (R() - 0.5) * 0.006) };
    days.forEach((d, i) => {
      if (!i) return;
      const ref = px[i - 1].close,
        done = i < days.length - 1,
        a = done ? px[i].close : null,
        mv = "2026-09-26";
      // Same-Day เห็นราคาเปิดของวันนั้นแล้ว จึงคลาดเคลื่อนน้อยกว่า Next-Day
      for (const [horizon, noise] of [["next_day", 0.02], ["same_day", 0.01]]) {
      const pr = +(ref * (1 + (R() - 0.5) * noise)).toFixed(2),
        pu = +R().toFixed(2),
        pe = +R().toFixed(2),
        b = { ticker: t, target_date: d, horizon, model_version: mv, is_backfill: i < 5 };
      M.pred.push({
        ...b,
        id: id++,
        task: "t1_price",
        predicted_value: pr,
        predicted_label: null,
        actual_value: a,
        abs_error: done ? Math.abs(pr - a) : null,
        is_correct: null,
      });
      M.pred.push({
        ...b,
        id: id++,
        task: "t2_direction",
        predicted_value: pu,
        predicted_label: pu >= 0.5 ? "up" : "down",
        threshold: 0.5,
        actual_value: done ? +(a > ref) : null,
        actual_label: done ? (a > ref ? "up" : "down") : null,
        is_correct: done ? pu >= 0.5 == a > ref : null,
      });
      const ev = done && Math.floor(a) % 2 == 0;
      M.pred.push({
        ...b,
        id: id++,
        task: "t3_parity",
        predicted_value: pe,
        predicted_label: pe >= 0.5 ? "even" : "odd",
        actual_value: done ? +ev : null,
        actual_label: done ? (ev ? "even" : "odd") : null,
        is_correct: done ? pe >= 0.5 == ev : null,
      });
      }
      if (i % 4 == 0 && done) {
        const buy = (i / 4) % 2 == 1;
        M.dec.push({
          id: id++,
          ticker: t,
          bar_ts: at(days[i - 1], 10),
          decided_at: at(days[i - 1], 10),
          action: buy ? "buy" : "sell",
          status: "filled",
          target_position: buy ? 1 : 0,
          rule_name: "temp_t2_hurdle_tp_sl_v1",
          price_seen: ref,
          fill_price: px[i].open,
          fill_time: at(d, "02"),
          reason: "mock signal",
          is_backfill: i < 5,
        });
      }
    });
  }
  M.jobs = [
    ["intraday", 0],
    ["morning", 2],
    ["weekly", 48],
  ].map(([job, h]) => ({
    job,
    status: "ok",
    started_at: new Date(Date.now() - h * 36e5).toISOString(),
    data_source: job == "weekly" ? null : "yfinance",
    message: "",
  }));
  for (const t of Object.keys(base))
    for (const k of ["t1_price", "t2_direction", "t3_parity"])
      M.models.push({
        model_version: "2026-09-26",
        ticker: t,
        task: k,
        winner: k == "t1_price" ? "XGBoost" : t == "ADVANC" ? "Logistic" : "MLP",
        selected_features: Array(16).fill("f"),
      });
  return M;
})();