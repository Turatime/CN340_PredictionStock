# 🌐 คู่มือการเชื่อมต่อ Frontend Web Log (CN340 Stock Trading Dashboard)
> **สำหรับ:** ทีมพัฒนา UI / Web Frontend  
> **Backend & Database:** Supabase (PostgreSQL + Realtime)  
> **Hosting แนะนำ:** Vercel (Next.js / Vite + React)  

---

## 🚀 1. การตั้งค่า Environment Variables (`.env.local`)

ทีม UI สร้างไฟล์ `.env.local` ในโฟลเดอร์โปรเจกต์เว็บ แล้วใส่ค่า 2 ตัวนี้ (ขอค่าจริงได้จากเพื่อนที่คุม DevOps/Supabase):

```env
NEXT_PUBLIC_SUPABASE_URL="https://xxxxxxxxxxxxxx.supabase.co"
NEXT_PUBLIC_SUPABASE_ANON_KEY="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
```

ติดตั้งไลบรารี Supabase Client:
```bash
npm install @supabase/supabase-js
# หรือถ้าใช้ UI Component แนะนำ:
npm install lucide-react recharts
```

---

## 🛠️ 2. Supabase Client Setup (`lib/supabase.ts`)

```typescript
import { createClient } from '@supabase/supabase-js'

const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL!
const supabaseAnonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!

export const supabase = createClient(supabaseUrl, supabaseAnonKey)
```

---

## 📋 3. โครงสร้างข้อมูล & TypeScript Interfaces

### 🔹 3.1 ตาราง `portfolio_state` (สถานะพอร์ตล่าสุด)
```typescript
export interface PortfolioState {
  id: number
  initial_capital: number      // เงินเริ่มต้น (100,000.00 บาท)
  cash: number                 // เงินสดคงเหลือ
  portfolio_value: number      // มูลค่าพอร์ตรวมปัจจุบัน
  high_water_mark: number      // จุดสูงสุดของพอร์ต
  max_drawdown_pct: number     // ค่า Max Drawdown % (เช่น 0.00%)
  cumulative_net_pnl: number   // กำไร/ขาดทุนสุทธิสะสม (บาท)
  cumulative_fees_paid: number // ค่าคอมฯ และค่าธรรมเนียมที่จ่ายไปทั้งหมด (บาท)
  total_trades: number         // จำนวนครั้งที่เทรด
  winning_trades: number       // จำนวนครั้งที่ชนะ
  updated_at: string           // วันที่-เวลาอัปเดตล่าสุด
}
```

### 🔹 3.2 ตาราง `trading_ledger` (ประวัติคำสั่งเทรด & Web Log รายวัน)
```typescript
export interface TradingLedgerRow {
  id: number
  timestamp: string            // วันที่-เวลาบันทึก (e.g. "2026-09-28 17:00:00")
  event: 'HOLD' | 'ORDER' | 'SETTLE' | 'EXIT'
  ticker: 'ADVANC' | 'KBANK'
  opened_date: string | null   // วันที่เปิดสถานะ
  settled_date: string | null  // วันที่ปิดสถานะ
  action: 'HOLD' | 'BUY' | 'SELL' | 'EXIT'
  entry_price: number | null
  exit_price: number | null
  predicted_return_pct: number | null // กำไรที่โมเดลคาดหวัง (%)
  actual_return_pct: number | null    // กำไรจริงที่เกิดขึ้น (%)
  units: number                // จำนวนหุ้นที่ถือ
  gross_pnl_thb: number
  friction_fees_thb: number    // ค่าคอมมิชชั่น + Slippage รวม (บาท)
  net_pnl_thb: number          // กำไรสุทธิหลังหักค่าธรรมเนียม
  portfolio_value_thb: number  // มูลค่าพอร์ต ณ วันนั้น
  max_drawdown_pct: number     // MDD ณ วันนั้น
  effective_hurdle_pct: number // เกณฑ์ขั้นต่ำในการเปิดเทรด (ปกติ 0.80%)
  decision_reason: string      // คำอธิบายเหตุผลของ AI เช่น "⏸️ SKIPPED CHOPPY DAY..."
}
```

### 🔹 3.3 ตาราง `model_benchmarks` (ผลทดสอบ 3-Fold Walk-Forward เพื่อแสดงในแท็บ Benchmark)
```typescript
export interface ModelBenchmark {
  id: number
  task_id: string              // e.g. "task2_direction_kbank"
  task_name: string            // e.g. "Task 2: Price Direction"
  ticker: 'ADVANC' | 'KBANK'
  horizon: 'Same-Day' | 'Next-Day (T+1)'
  winner_models: string        // e.g. "Stacking / Stacking / RandomForest"
  primary_metric_name: string  // "Accuracy (%)" หรือ "RMSE (฿)"
  primary_metric_value: number // เช่น 70.66
  secondary_metric_name: string// "F1-Score (%)" หรือ "MAE (฿)"
  secondary_metric_value: number // เช่น 58.75
  baseline_name: string        // "Majority Baseline" หรือ "Naive Persistence"
  baseline_value: number       // เช่น 58.00
  beat_baseline: boolean       // true / false
  highlight: string            // ไฮไลท์ เช่น "Fold 1 พุ่งสูง 79.01%"
}
```

---

## 💻 4. ตัวอย่างฟังก์ชันดึงข้อมูล (Query Examples)

### ดึงข้อมูลสถานะพอร์ตและประวัติ Log ล่าสุด:
```typescript
// 1. ดึงสถานะเงินในพอร์ต
export async function fetchPortfolio() {
  const { data, error } = await supabase
    .from('portfolio_state')
    .select('*')
    .eq('id', 1)
    .single()
  if (error) console.error(error)
  return data as PortfolioState
}

// 2. ดึงประวัติ Web Log เรียงจากล่าสุดไปอดีต
export async function fetchTradingLedger(limit = 50) {
  const { data, error } = await supabase
    .from('trading_ledger')
    .select('*')
    .order('timestamp', { ascending: false })
    .limit(limit)
  if (error) console.error(error)
  return (data || []) as TradingLedgerRow[]
}

// 3. ดึงตารางคะแนน Benchmark ของโมเดล
export async function fetchBenchmarks() {
  const { data, error } = await supabase
    .from('model_benchmarks')
    .select('*')
    .order('id', { ascending: true })
  if (error) console.error(error)
  return (data || []) as ModelBenchmark[]
}
```

### เปิด Realtime Subscription (ให้หน้าเว็บเด้งอัปเดตเองเวลาบอทรันเสร็จ):
```typescript
import { useEffect, useState } from 'react'

export function useRealtimeLedger() {
  const [logs, setLogs] = useState<TradingLedgerRow[]>([])

  useEffect(() => {
    fetchTradingLedger().then(setLogs)

    // ฟังการเปลี่ยนแปลงแบบ Realtime เมื่อมีแถวใหม่เพิ่มขึ้นมา
    const channel = supabase
      .channel('realtime_ledger')
      .on(
        'postgres_changes',
        { event: 'INSERT', schema: 'public', table: 'trading_ledger' },
        (payload) => {
          setLogs((prev) => [payload.new as TradingLedgerRow, ...prev])
        }
      )
      .subscribe()

    return () => {
      supabase.removeChannel(channel)
    }
  }, [])

  return logs
}
```

---

## 🎨 5. โครงสร้างหน้าเว็บที่แนะนำ (Recommended UI Layout)

1. **Header Cards (4 การ์ดบนสุด):**
   * **Portfolio Value:** `฿100,000.00`
   * **Cumulative Net PnL:** `+0.00 ฿ (0.00%)` (สีเขียวถ้าบวก / สีแดงถ้าลบ)
   * **Max Drawdown:** `0.00%` (ชูจุดเด่น Capital Preservation)
   * **Cash Balance:** `฿100,000.00 (100% Cash)`
2. **Current Market Status Card (กล่องสัญญาณวันนี้):**
   * **ADVANC:** สัญญาณ `HOLD` ⏸️ (Reason: Choppy / Hurdle < 0.80%)
   * **KBANK:** สัญญาณ `HOLD` ⏸️ (Reason: Choppy / Hurdle < 0.80%)
3. **Interactive Trading Log Table (ตาราง Web Log ประจำวัน):**
   * คอลัมน์: วันที่, หุ้น (Badge ADVANC/KBANK), Action (Badge BUY สีเขียว / HOLD สีเทา), ราคาซื้อ/ขาย, ผลกำไร (THB), มูลค่าพอร์ต, เหตุผลของ AI
4. **Model Benchmark Tab (ตารางเปรียบเทียบโมเดล CN340):**
   * แสดงคะแนน Same-Day (KBANK 70.66%, ADVANC 67.99%) และ Next-Day ตามทฤษฎี EMH
5. **Equity Curve Line Chart (กราฟการเติบโตของเงินทุน):**
   * แกน X: วันที่, แกน Y: มูลค่าพอร์ต (เริ่มต้น 100,000 บาท)

---

## ⚡ 6. สิ่งที่ต้องทำเมื่อจะ Deploy บน Vercel
1. Push โปรเจกต์เว็บขึ้น GitHub
2. เข้าไปที่ Vercel Dashboard ➡️ กด **Import Git Repository**
3. ใส่ Environment Variables:
   * `NEXT_PUBLIC_SUPABASE_URL`
   * `NEXT_PUBLIC_SUPABASE_ANON_KEY`
4. กด **Deploy** จะได้โดเมนพร้อมใช้งานทันที!
