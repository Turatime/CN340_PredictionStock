# audit_feature_noise.py
"""
Master Runner: Feature Noise Diagnostics across all 3 tasks
-------------------------------------------------------------------------
รันระบบตรวจสอบ Multicollinearity, Mutual Information และ Drop-Column Test
ครบทั้ง 3 Tasks โดยเรียกใช้งานโมดูลประจำ Task ของแต่ละงาน
-------------------------------------------------------------------------
"""

import subprocess
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

TASKS = [
    ("Task 1: Price Regression", os.path.join(CURRENT_DIR, "task1_price", "audit_feature_noise.py")),
    ("Task 2: Direction Classification", os.path.join(CURRENT_DIR, "task2_direction", "audit_feature_noise.py")),
    ("Task 3: Even/Odd Classification", os.path.join(CURRENT_DIR, "task3_evenodd", "audit_feature_noise.py"))
]

def main():
    print("=================================================================")
    print("🔍 EXECUTING FEATURE NOISE AUDIT ACROSS ALL 3 TASKS")
    print("=================================================================")
    
    for name, script_path in TASKS:
        print(f"\n▶️ Running {name}...")
        task_dir = os.path.dirname(script_path)
        cmd = [sys.executable, script_path]
        res = subprocess.run(cmd, cwd=task_dir)
        if res.returncode != 0:
            print(f"❌ Error in {name}")
        else:
            print(f"✅ Completed {name}")

if __name__ == "__main__":
    main()
