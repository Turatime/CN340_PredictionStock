"""
cnn/run_all.py
-------------------------------------------------------------------------
รัน CNN ของ KBANK ทั้งหมดตามลำดับ
  1) build_dataset.py   ตาราง -> รูป (ข้ามถ้ามีรูปแล้ว เว้นแต่สั่ง --rebuild)
  2) task1 / task2 / task3 พร้อมกัน (แยก process ละ 1 thread, log อยู่ที่ kbank/logs/)
  3) task4              ใช้คำทำนายของ task1 + task2
ใช้: <python ของ venv CNN> cnn/run_all.py [--rebuild] [--sequential]
-------------------------------------------------------------------------
"""

import argparse
import os
import subprocess
import sys
import time

from common.data import METHODS, images_path

HERE = os.path.dirname(os.path.abspath(__file__))
TICKER = "KBANK"
TASKS = ["task1_next_day_price", "task2_next_day_direction", "task3_next_day_evenodd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="สร้างรูปใหม่ก่อนฝึก")
    ap.add_argument("--sequential", action="store_true", help="รันทีละ task (ช้ากว่า แต่ใช้ CPU น้อย)")
    a = ap.parse_args()
    t0 = time.time()
    base = os.path.join(HERE, TICKER.lower())

    if a.rebuild or not all(os.path.exists(images_path(TICKER, m)) for m in METHODS):
        subprocess.run([sys.executable, os.path.join(HERE, "build_dataset.py"), "--ticker", TICKER, "--selfcheck"],
                       cwd=HERE, check=True)

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    os.makedirs(os.path.join(base, "logs"), exist_ok=True)
    procs = []
    for t in TASKS:
        log = open(os.path.join(base, "logs", f"{t}.log"), "w")
        print(f"▶️ {t} (log: {os.path.relpath(log.name, HERE)})")
        p = subprocess.Popen([sys.executable, os.path.join(base, t, "run.py")], stdout=log, stderr=subprocess.STDOUT, env=env)
        procs.append((t, p))
        if a.sequential:
            p.wait()
    failed = [t for t, p in procs if p.wait() != 0]
    if failed:
        sys.exit(f"❌ ล้มเหลว: {failed} (ดู log ใน {os.path.join(base, 'logs')})")

    subprocess.run([sys.executable, os.path.join(base, "task4_trading", "run.py")], check=True)
    print(f"✅ เสร็จทั้งหมดใน {(time.time() - t0) / 60:.1f} นาที")


if __name__ == "__main__":
    main()
