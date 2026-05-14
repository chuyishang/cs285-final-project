#!/usr/bin/env bash
set -euo pipefail
cd /home/shang/VLAWebAgents

HOST_NAME=$(hostname -s)
LOG=/home/shang/VLAWebAgents/logs/qwen3-8b-go-browse-sft-full-32768-liger-wait-${HOST_NAME}.log
LAUNCH_SCRIPT=/home/shang/VLAWebAgents/scripts/launch/launch_qwen3_full_liger_resume_epoch.sh
mkdir -p /home/shang/VLAWebAgents/logs
exec > >(tee -a "$LOG") 2>&1

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Waiting for GPUs 0-7 to have <=1000 MiB used each before launching resume."
while true; do
  mapfile -t used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  ready=1
  for idx in 0 1 2 3 4 5 6 7; do
    mem=${used[$idx]:-999999}
    if (( mem > 1000 )); then
      ready=0
      break
    fi
  done
  if (( ready )); then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] GPUs are free. Launching resume: ${LAUNCH_SCRIPT}"
    exec "$LAUNCH_SCRIPT"
  fi
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Still waiting. GPU memory used: ${used[*]} MiB"
  sleep 300
done
