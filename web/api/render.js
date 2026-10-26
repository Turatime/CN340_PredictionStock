import { loadPage } from './api.js';

const page = document.body.dataset.page;
const $ = id => document.getElementById(id);
const set = (id, value) => { const el = $(id); if (el) el.textContent = value ?? '—'; };
const number = value => value == null ? '—' : Number(value).toLocaleString('en-US', { maximumFractionDigits: 2 });
const money = value => value == null ? '—' : `฿${number(value)}`;
const time = value => value ? new Intl.DateTimeFormat('th-TH', { timeZone: 'Asia/Bangkok', dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value)) : '—';
const label = { up: 'ขึ้น', down: 'ลง', odd: 'คี่', even: 'คู่' };
let ticker = 'ADVANC';
let requestId = 0;

function notice(message, error = false) {
    $('dataNotice').textContent = message;
    $('dataNotice').classList.toggle('error', error);
}

function overview(data) {
    const price = data.latest_price;
    const predictions = data.predictions || {};
    const t1 = predictions.t1_price, t2 = predictions.t2_direction, t3 = predictions.t3_parity;
    set('priceTitle', `${ticker} · ราคาล่าสุด`);
    set('latestPrice', price ? number(price.close) : 'ยังไม่มีข้อมูล');
    const diff = price && data.previous_close ? Number(price.close) - Number(data.previous_close) : null;
    set('priceChange', diff == null ? '' : `${diff >= 0 ? '▲' : '▼'} ${number(Math.abs(diff))} (${number(diff / data.previous_close * 100)}%)`);
    set('priceTime', price?.ts ? `อัปเดต ${time(price.ts)}` : '');
    set('forecastTitle', 'พยากรณ์วันนี้');
    set('t1Value', t1 ? number(t1.predicted_value) : '—');
    set('t1Return', t1 && data.previous_close ? `${number((t1.predicted_value / data.previous_close - 1) * 100)}% จากเมื่อวาน` : '');
    set('t2Label', t2 ? label[t2.predicted_label] || '—' : '—');
    set('t2Details', t2 ? `P(ขึ้น) ${number(Number(t2.predicted_value) * 100)}%` : 'ยังไม่มีข้อมูล');
    set('t3Label', t3 ? label[t3.predicted_label] || '—' : '—');
    set('t3Details', t3 ? `P(คู่) ${number(Number(t3.predicted_value) * 100)}%` : 'ยังไม่มีข้อมูล');
    $('t2Meter').style.width = `${Math.max(0, Math.min(100, Number(t2?.predicted_value || 0) * 100))}%`;
    $('t2Threshold').style.left = `${Math.max(0, Math.min(100, Number(t2?.threshold ?? 0.5) * 100))}%`;
    $('t3Meter').style.width = `${Math.max(0, Math.min(100, Number(t3?.predicted_value || 0) * 100))}%`;
    set('position', data.task4_position == null ? 'ยังไม่มีข้อมูล' : number(data.task4_position));
    set('ruleName', '');
    set('overviewEquity', '—');
    set('recentAccuracy', '—');
}

function metric(title, value) {
    const box = document.createElement('div'); box.className = 'metric';
    box.append(document.createTextNode(title));
    const bold = document.createElement('b'); bold.textContent = value;
    box.append(bold);
    return box;
}

function tableRows(bodyId, rows, fields) {
    const body = $(bodyId); body.replaceChildren();
    if (!rows.length) {
        const tr = body.insertRow(), td = tr.insertCell(); td.colSpan = fields.length;
        td.className = 'muted'; td.textContent = 'ยังไม่มีข้อมูล'; return;
    }
    rows.forEach(row => {
        const tr = body.insertRow();
        fields.forEach(field => { tr.insertCell().textContent = field(row) ?? '—'; });
    });
}

function log(data) {
    set('metricsTitle', `ผลงานสะสม · ${ticker}`);
    const metrics = data.metrics || {};
    $('modelMetrics').replaceChildren(
        metric('Task 1 MAE', number(metrics.mae)),
        metric('Task 1 MAPE', metrics.mape_pct == null ? '—' : `${number(metrics.mape_pct)}%`),
        metric('Task 2 Accuracy', metrics.direction_accuracy_pct == null ? '—' : `${number(metrics.direction_accuracy_pct)}%`),
        metric('Task 3 Accuracy', metrics.parity_accuracy_pct == null ? '—' : `${number(metrics.parity_accuracy_pct)}%`)
    );
    const selected = document.querySelector('#taskPicker button.active')?.dataset.task || 'all';
    const rows = (data.rows || []).filter(row => selected === 'all' || row.task === selected);
    tableRows('predictionsBody', rows, [
        r => r.target_date || '—', r => r.task || '—',
        r => r.task === 't1_price' ? number(r.predicted_value) : (label[r.predicted_label] || '—'),
        r => r.task === 't1_price' ? number(r.actual_value) : (label[r.actual_label] || 'รอผล'),
        r => r.is_correct == null ? '—' : (r.is_correct ? 'ถูก' : 'พลาด')
    ]);
}

function portfolio(data) {
    set('equityDate', 'สถานะพอร์ต'); set('equity', 'ยังไม่มีข้อมูลพอร์ต');
    set('portfolioReturn', '');
    $('equityChart').replaceChildren();
    $('portfolioMetrics').replaceChildren(
        metric('ผลตอบแทนรวม', '—'), metric('Sharpe', '—'),
        metric('Max Drawdown', '—'), metric('Win rate', '—'),
        metric('จำนวนเทรด', Array.isArray(data.decisions) ? String(data.decisions.length) : '—'),
        metric('ค่าธรรมเนียมรวม', '—')
    );
    $('replay').disabled = true;
    $('replayStep').disabled = true;
    $('allocationBox').hidden = $('portfolioTicker').value !== 'combined';
    set('allocationLabel', `${$('allocation').value}%`);
}

function system(data) {
    tableRows('jobsBody', data.job_runs || [], [
        r => r.job, r => r.status, r => time(r.started_at), r => r.data_source
    ]);
    tableRows('modelsBody', data.model_runs || [], [
        r => r.model_version, r => r.ticker, r => r.task, r => r.winner
    ]);
}

const render = { overview, log, portfolio, system }[page];
let current = null;
async function refresh() {
    const id = ++requestId;
    notice('กำลังโหลดข้อมูลจาก API…');
    try {
        const data = await loadPage(page, ticker);
        if (id !== requestId) return;
        current = data;
        render(data);
        notice(data.source === 'pending' ? 'รอข้อมูลจริงจากระบบ ยังไม่ได้เชื่อม Supabase' : 'ข้อมูลจาก API');
    } catch (error) {
        if (id !== requestId) return;
        current = null;
        render({});
        notice('โหลดข้อมูลจาก API ไม่สำเร็จ กรุณาเปิดเว็บผ่านเซิร์ฟเวอร์ Python', true);
        console.error(error);
    }
}

document.querySelectorAll('[data-ticker]').forEach(button => button.addEventListener('click', () => {
    ticker = button.dataset.ticker;
    document.querySelectorAll('[data-ticker]').forEach(item => item.classList.toggle('active', item === button));
    if ($('portfolioTicker')) $('portfolioTicker').value = ticker;
    refresh();
}));
document.querySelectorAll('[data-task]').forEach(button => button.addEventListener('click', () => {
    document.querySelectorAll('[data-task]').forEach(item => item.classList.toggle('active', item === button));
    if (current) log(current);
}));
$('portfolioTicker')?.addEventListener('change', () => {
    if (!current) return;
    if ($('portfolioTicker').value === 'combined') {
        portfolio(current); // API currently supplies one ticker at a time; combined figures remain unavailable.
    } else {
        ticker = $('portfolioTicker').value;
        refresh();
    }
});
$('allocation')?.addEventListener('input', () => { if (current) portfolio(current); });
refresh();