// ผล val ของ Task 1 (ADVANC, 30 เม.ย.-28 ต.ค. 2026) จาก advanc/ml/task1_session/results/live/VAL.md
// val_ratio = RMSE / RMSE ของ naive (ต่ำกว่า 1 = ดีกว่า naive) · dm_p = ค่า p ของ Diebold-Mariano
// ต้องแก้ตามไฟล์ VAL.md ทุกครั้งที่รัน finalists.py ใหม่
window.VAL = {
  morning: { days: 120, live: "RandomForest", rows: [
    ["RandomForest", 0.9974, 0.4465], ["Average", 1.0030, 0.5518], ["HistGB", 1.0096, 0.6519], ["Logit", 1.0201, 0.7147], ["CNN", 1.0266, 0.9168]] },
  afternoon: { days: 118, live: "Logit", rows: [
    ["Logit", 0.9162, 0.0034], ["Average", 0.9446, 0.0075], ["RandomForest", 0.9969, 0.1597], ["HistGB", 1.0111, 0.7423], ["CNN", 1.0111, 0.7139]] },
};

// KBANK Task 1: ผลช่วงพัฒนาของ MLP กับ CNN จาก kbank/task1_session/runtime/RESULTS_DEVELOPMENT.md
// (run dev_20261029_v1, ยังไม่มีพยากรณ์สด) · ตัวเลขเป็น RMSE (บาท) ต่ำกว่า = ดีกว่า · วัน train/val น้อยมาก
window.KB1 = {
  full: [ // ใช้ประวัติทั้งหมด (5m)
    { t: "เช้า", split: "71/5", mlp: 3.0929, cnn: 2.5099, naive: 2.7928 },
    { t: "บ่าย continuous", split: "70/5", mlp: 1.9677, cnn: 2.1327, naive: 1.9494 },
    { t: "บ่าย feed-day-end", split: "70/5", mlp: 1.6193, cnn: 1.6368, naive: 1.6125 },
  ],
  common: [ // วัน validation เดียวกันทุกคอลัมน์
    { t: "strict เช้า", split: "5/2", mlp1: 4.3728, cnn1: 3.0539, mlp5: 1.8853, cnn5: 2.6884, naive: 1.5811 },
    { t: "masked เช้า", split: "8/5", mlp1: 4.1929, cnn1: 3.4551, mlp5: 5.1501, cnn5: 2.3804, naive: 2.7928 },
    { t: "masked บ่าย continuous", split: "4/3", mlp1: 1.9242, cnn1: 2.0730, mlp5: 0.9212, cnn5: 2.3190, naive: 2.1602 },
    { t: "masked บ่าย feed-day-end", split: "4/3", mlp1: 1.5929, cnn1: 2.1469, mlp5: 0.7750, cnn5: 2.6585, naive: 1.6330 },
  ],
};
