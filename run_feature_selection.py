"""
run_feature_selection.py
-------------------------------------------------------------------------
Master Runner: Forward & Backward Feature Selection across all 3 tasks
-------------------------------------------------------------------------
"""

import subprocess
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

TASKS = [
    ("Task 1: Price Regression", os.path.join(CURRENT_DIR, "task1_price", "run_feature_selection.py")),
    ("Task 2: Direction Classification", os.path.join(CURRENT_DIR, "task2_direction", "run_feature_selection.py")),
    ("Task 3: Even/Odd Classification", os.path.join(CURRENT_DIR, "task3_evenodd", "run_feature_selection.py"))
]

def main():
    print("=================================================================")
    print("🚀 EXECUTING FEATURE SELECTION PIPELINE ACROSS ALL 3 TASKS")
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
