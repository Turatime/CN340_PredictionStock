// ผล val ของ Task 1 (ADVANC, 30 เม.ย.-28 ต.ค. 2026) จาก advanc/ml/task1_session/results/live/VAL.md
// val_ratio = RMSE / RMSE ของ naive (ต่ำกว่า 1 = ดีกว่า naive) · dm_p = ค่า p ของ Diebold-Mariano
// ต้องแก้ตามไฟล์ VAL.md ทุกครั้งที่รัน finalists.py ใหม่
window.VAL = {
  morning: { days: 120, live: "RandomForest", rows: [
    ["RandomForest", 0.9974, 0.4465], ["Average", 1.0030, 0.5518], ["HistGB", 1.0096, 0.6519], ["Logit", 1.0201, 0.7147], ["CNN", 1.0266, 0.9168]] },
  afternoon: { days: 118, live: "Logit", rows: [
    ["Logit", 0.9162, 0.0034], ["Average", 0.9446, 0.0075], ["RandomForest", 0.9969, 0.1597], ["HistGB", 1.0111, 0.7423], ["CNN", 1.0111, 0.7139]] },
};
