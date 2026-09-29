// เจ้าของ: คนทำหน้าเว็บ — แท็บพอร์ตจำลอง (คำนวณฝั่งเบราว์เซอร์จากรายการ fill ของ Task 4)
// ---- portfolio: computed client-side from filled decisions + daily prices ----
function sim(t, cap, longOnly = pf.longOnly) {
  const fee = pf.fee / 100,
    px = (S.px[t] || []).filter((r) => r.date >= (C.LIVE_START || ""));
  if (!px.length) return null;
  const fills = S.dec
    .filter((d) => d.ticker == t && d.status == "filled" && d.fill_price && d.fill_time)
    .map((d) => ({ d: bkk(d.fill_time), tm: d.fill_time, p: +d.fill_price, t: +d.target_position }))
    .sort((a, b) => (a.tm < b.tm ? -1 : 1));
  let cash = cap,
    sh = 0,
    fees = 0,
    n = 0,
    i = 0;
  const eq = [];
  px.forEach((r) => {
    while (i < fills.length && fills[i].d <= r.date) {
      // apply every fill up to this day, in time order
      const f = fills[i++],
        tg = longOnly ? Math.max(0, f.t) : f.t,
        e = cash + sh * f.p;
      const w = Math.floor((Math.abs(tg) * e) / f.p / 100) * 100 * Math.sign(tg),
        ds = w - sh; // lots of 100, round down
      if (ds) {
        const fe = Math.abs(ds) * f.p * fee;
        cash -= ds * f.p + fe;
        fees += fe;
        sh = w;
        n++;
      }
    }
    eq.push(cash + sh * r.close);
  });
  const bo = px[0].open,
    bh = Math.floor(cap / bo / 100) * 100,
    bf = bh * bo * fee; // Buy & Hold at first live open
  return { eq, bhq: px.map((r) => cap - bh * bo - bf + bh * r.close), fees, n, dates: px.map((r) => r.date) };
}
function combo(longOnly = pf.longOnly) {
  if (pf.mode != "ALL") return sim(pf.mode, pf.cap, longOnly);
  const a = sim("ADVANC", (pf.cap * pf.alloc) / 100, longOnly),
    b = sim("KBANK", (pf.cap * (100 - pf.alloc)) / 100, longOnly);
  if (!a || !b) return null;
  const n = Math.min(a.eq.length, b.eq.length),
    z = (k) => a[k].slice(0, n).map((v, i) => v + b[k][i]);
  return { eq: z("eq"), bhq: z("bhq"), fees: a.fees + b.fees, n: a.n + b.n, dates: a.dates.slice(0, n) };
}
function priceSignalChart(ticker, n) {
  // ถ้าเลือก ALL ให้วาดทั้ง ADVANC และ KBANK
  if (ticker === "ALL") {
    return priceSignalChart("ADVANC", n) + priceSignalChart("KBANK", n);
  }

  const t = ticker;

  const prices = (S.px[t] || [])
    .filter((r) => r.date >= (C.LIVE_START || ""))
    .slice(0, n || undefined);

  if (!prices.length) {
    return "";
  }

  // เอาเฉพาะการตัดสินใจ BUY / SELL ของ Task 4
  const decisions = S.dec.filter((d) => {
    const action = String(d.action || "").toLowerCase();

    return (
      d.ticker === t &&
      (action === "buy" || action === "sell")
    );
  });

  const W = 640;
  const H = 240;
  const PAD_X = 30;
  const PAD_TOP = 35;
  const PAD_BOTTOM = 30;

  const values = prices
    .map((r) => +r.close)
    .filter(Number.isFinite);

  if (!values.length) {
    return "";
  }

  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const margin = (hi - lo || 1) * 0.15;

  const X = (i) =>
    PAD_X +
    (i * (W - PAD_X * 2)) /
      Math.max(1, prices.length - 1);

  const Y = (v) =>
    H -
    PAD_BOTTOM -
    ((v - lo + margin) /
      (hi - lo + margin * 2)) *
      (H - PAD_TOP - PAD_BOTTOM);

  // เส้นราคาจริง
  const points = prices
    .map((r, i) => `${X(i)},${Y(+r.close)}`)
    .join(" ");

  // จับคู่วันที่กับตำแหน่งบนกราฟ
  const dateIndex = new Map(
    prices.map((r, i) => [
      String(r.date).slice(0, 10),
      i,
    ])
  );

  let markers = "";

  decisions.forEach((d) => {
    const ts =
      d.bar_ts ||
      d.decided_at ||
      d.fill_time;

    if (!ts) return;

    const date = bkk(ts);
    const i = dateIndex.get(date);

    if (i == null) return;

    const price = +prices[i].close;
    const x = X(i);
    const y = Y(price);

    const action = String(d.action || "").toLowerCase();

    if (action === "buy") {
      markers += `
        <g>
          <title>BUY ${t} · ${date} · ฿${price.toFixed(2)}</title>

          <polygon
            points="${x},${y - 14} ${x - 7},${y - 3} ${x + 7},${y - 3}"
            fill="var(--up)"
          />

          <text
            x="${x}"
            y="${y - 19}"
            text-anchor="middle"
            font-size="10"
            fill="var(--up)"
          >
            BUY
          </text>
        </g>
      `;
    }

    if (action === "sell") {
      markers += `
        <g>
          <title>SELL ${t} · ${date} · ฿${price.toFixed(2)}</title>

          <polygon
            points="${x},${y + 14} ${x - 7},${y + 3} ${x + 7},${y + 3}"
            fill="#ff5c5c"
          />

          <text
            x="${x}"
            y="${y + 25}"
            text-anchor="middle"
            font-size="10"
            fill="#ff5c5c"
          >
            SELL
          </text>
        </g>
      `;
    }
  });

  return `
    <svg
      viewBox="0 0 ${W} ${H}"
      role="img"
      aria-label="กราฟราคา ${t} และสัญญาณ Task 4"
    >
      <polyline
        fill="none"
        stroke="var(--mute)"
        stroke-width="2"
        stroke-linejoin="round"
        stroke-linecap="round"
        points="${points}"
      />

      ${markers}
    </svg>
  `;
}
function chart(a, b, n) {
  const W = 640,
    H = 220,
    all = [...a, ...b],
    lo = Math.min(...all),
    hi = Math.max(...all),
    m = (hi - lo || 1) * 0.1;
  const X = (i) => 20 + (i * (W - 30)) / Math.max(1, a.length - 1),
    Y = (v) => H - 20 - ((v - lo + m) / (hi - lo + 2 * m)) * (H - 40);
  const line = (s, c, w) =>
    `<polyline fill="none" stroke="${c}" stroke-width="${w}" stroke-linejoin="round" points="${s
      .slice(0, n)
      .map((v, i) => X(i) + "," + Y(v))
      .join(" ")}"/>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="กราฟมูลค่าพอร์ต"><line x1="20" x2="${W - 10}" y1="${Y(pf.cap)}" y2="${Y(pf.cap)}" stroke="var(--line)" stroke-dasharray="4"/>${line(b, "var(--mute)", 1.5)}${line(a, "var(--up)", 2.5)}</svg>`;
}
// เทียบ Long only กับ Long + Short บนสัญญาณ Task 4 ชุดเดียวกัน (short ทำได้เฉพาะบัญชี SBL / TFEX)
function compareCard() {
  const lo = combo(true),
    ls = combo(false);
  if (!lo || !ls) return "";
  const st = (r) => {
    let pk = 0,
      mdd = 0;
    r.eq.forEach((v) => {
      pk = Math.max(pk, v);
      mdd = Math.min(mdd, v / pk - 1);
    });
    return { ret: (r.eq.at(-1) / pf.cap - 1) * 100, mdd: mdd * 100, n: r.n, fees: r.fees, end: r.eq.at(-1) };
  };
  const a = st(lo),
    b = st(ls),
    c = (v) => (v >= 0 ? "up" : "dn"),
    row = (label, x, y, fmt, diffFmt) =>
      `<tr><td>${label}</td><td class="r num">${fmt(x)}</td><td class="r num">${fmt(y)}</td><td class="r num ${c(y - x)}">${diffFmt(y - x)}</td></tr>`,
    pct = (v) => v.toFixed(2) + "%",
    dpct = (v) => (v >= 0 ? "+" : "") + v.toFixed(2) + " จุด";
  return `<div class="card"><h2>เทียบ Long only vs Long + Short</h2>
  <table><tr><th></th><th class="r">Long only</th><th class="r">Long + Short</th><th class="r">ต่าง (L+S − LO)</th></tr>
  ${row("มูลค่าพอร์ต", a.end, b.end, (v) => "฿" + f2(v), (v) => (v >= 0 ? "+฿" : "−฿") + f2(Math.abs(v)))}
  ${row("ผลตอบแทนรวม", a.ret, b.ret, pct, dpct)}
  ${row("Max Drawdown", a.mdd, b.mdd, pct, dpct)}
  ${row("จำนวนเทรด", a.n, b.n, (v) => v, (v) => (v >= 0 ? "+" : "") + v)}
  ${row("ค่าธรรมเนียมรวม", a.fees, b.fees, (v) => "฿" + f2(v), (v) => (v >= 0 ? "+฿" : "−฿") + f2(Math.abs(v)))}</table>
  <div class="mute">สัญญาณ Task 4 ชุดเดียวกัน · Long only = วันที่สัญญาณให้ short จะไม่ถือหุ้น (บัญชีเงินสดทั่วไป) · Long + Short ต้องมีบัญชียืมหุ้น (SBL) หรือใช้ Single Stock Futures</div></div>`;
}
function portfolio() {
  const r = combo(),
    len = r ? r.eq.length : 0,
    n = Math.min(pf.step || len, len);
  const ctl = `<div class="card"><h2>ตั้งค่าพอร์ต</h2><div class="ctl">
  <div><label>เงินทุนเริ่มต้น (บาท)</label><input type="number" id="cap" value="${pf.cap}" step="10000" min="10000"></div>
  <div><label>ค่าธรรมเนียม (%)</label><input type="number" id="fee" value="${pf.fee}" step="0.001" min="0"></div>
  <div><label>มุมมอง</label><select id="mode"><option value="ADVANC">ADVANC</option><option value="KBANK">KBANK</option><option value="ALL">รวมสองตัว</option></select></div>
  <div><label>ทิศทางที่เล่นได้</label><select id="lo"><option value="1">Long only</option><option value="0">Long + Short</option></select></div></div>
  <div class="${pf.mode == "ALL" ? "" : "hide"}"><label>สัดส่วน ADVANC ${pf.alloc}% / KBANK ${100 - pf.alloc}%</label><input type="range" id="alloc" min="0" max="100" step="10" value="${pf.alloc}"></div>
  <div class="mute">ซื้อขายเป็นล็อต 100 หุ้น (ปัดลง) · คำนวณจากรายการ fill จริงของ Task 4</div></div>`;
  let res = `<div class="card">${E}</div>`;
  if (r) {
    const e = r.eq.slice(0, n),
      ret = (e.at(-1) / pf.cap - 1) * 100,
      bret = (r.bhq[n - 1] / pf.cap - 1) * 100,
      c = (v) => (v >= 0 ? "up" : "dn");
    const dr = e.map((v, i) => (i ? v / e[i - 1] - 1 : v / pf.cap - 1)),
      mu = dr.reduce((a, x) => a + x, 0) / dr.length,
      sd = Math.sqrt(dr.reduce((a, x) => a + (x - mu) ** 2, 0) / dr.length) || 1;
    let pk = 0,
      mdd = 0;
    e.forEach((v) => {
      pk = Math.max(pk, v);
      mdd = Math.min(mdd, v / pk - 1);
    });
    res = `<div class="card"><div class="hero"><div><div class="mute">มูลค่าพอร์ต ณ ${r.dates[n - 1]}</div><div class="price num">฿${f2(e.at(-1))}</div>
  <div class="chg num ${c(ret)}">${ret >= 0 ? "▲" : "▼"} ${Math.abs(ret).toFixed(2)}% <span class="mute">vs Buy &amp; Hold ${bret.toFixed(2)}%</span></div></div>
  ${len > 1 ? '<div><button class="btn" id="play">▶ เล่นย้อนหลัง</button></div>' : ""}</div>
  ${priceSignalChart(pf.mode, n)}
  ${len > 1 ? `<input type="range" id="step" min="1" max="${len}" value="${n}" aria-label="เลื่อนวัน">` : ""}</div>
  <div class="card"><div class="kpi"><div>ผลตอบแทนรวม<b class="num ${c(ret)}">${ret.toFixed(2)}%</b></div><div>Sharpe<b class="num">${((mu / sd) * Math.sqrt(252)).toFixed(2)}</b></div>
  <div>Max Drawdown<b class="num dn">${(mdd * 100).toFixed(2)}%</b></div><div>Win rate (รายวัน)<b class="num">${((dr.filter((x) => x > 0).length / dr.length) * 100).toFixed(0)}%</b></div>
  <div>จำนวนเทรด<b class="num">${r.n}</b></div><div>ค่าธรรมเนียมรวม<b class="num">฿${f2(r.fees)}</b></div></div></div>`;
  }
  $("t-pf").innerHTML = ctl + res + compareCard();
  $("mode").value = pf.mode;
  $("lo").value = pf.longOnly ? "1" : "0";
  const upd = () => {
    pf.cap = +$("cap").value || 100000;
    pf.fee = +$("fee").value || 0;
    pf.mode = $("mode").value;
    pf.longOnly = $("lo").value == "1";
    pf.alloc = +$("alloc").value;
    pf.step = 0;
    portfolio();
    overview();
  };
  ["cap", "fee", "mode", "lo"].forEach((i) => ($(i).onchange = upd));
  $("alloc").oninput = upd;
  if ($("step"))
    $("step").oninput = (e) => {
      pf.step = +e.target.value;
      portfolio();
    };
  if ($("play"))
    $("play").onclick = () => {
      pf.step = 1;
      portfolio();
      const t = setInterval(() => {
        if (pf.step >= len) {
          clearInterval(t);
          return;
        }
        pf.step++;
        portfolio();
      }, 400);
    };
}