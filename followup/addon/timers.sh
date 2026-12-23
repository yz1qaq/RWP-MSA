#!/bin/bash
set -euo pipefail
for k in sims2 meld crema mosei;do
    name="time${1:-}-$k"
    test ! -f "logs/$name.log"
    bash job.sh "$name" "${2:-0}" calibration8 "$k" timer >"logs/$name.log" 2>&1
done
