#!/bin/bash
# Runs the three remaining configurations (run 1 = expanding, block 5 is already done).
cd "$(dirname "$0")"
for cfg in "--window expanding --block 1" "--window rolling --block 5" "--window rolling --block 1"; do
  for tk in KBANK ADVANC; do
    python3 run_wfv.py $tk $cfg > "/tmp/log_${tk}_$(echo $cfg | tr -d ' -').txt" 2>&1 &
  done
  wait
done
echo ALL_DONE > /tmp/run_all.done
