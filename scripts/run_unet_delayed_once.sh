#!/usr/bin/env bash
set -uo pipefail

MARKER="codex-unet-delayed-20260623-1436"
LOG="/home/wsy_cellspace/cell_insight/logs/unet_cron_20260623_1436.log"
LOCK="/tmp/cell_insight_unet_train.lock"

mkdir -p "$(dirname "$LOG")"

if command -v crontab >/dev/null 2>&1; then
  (crontab -l 2>/dev/null | grep -v "$MARKER") | crontab -
fi

{
  echo "[cron-fired]"
  date "+%F %T %Z"
  echo "marker=$MARKER"
} >> "$LOG" 2>&1

(
  if ! flock -n 9; then
    {
      echo "[skip] another unet training process holds $LOCK"
      date "+%F %T %Z"
    } >> "$LOG" 2>&1
    exit 1
  fi

  cd /home/wsy_cellspace/cell_insight || exit 1
  if [ -f /home/wsy_cellspace/.bashrc ]; then
    # .bashrc defines proxy_off; it also enables the local proxy by default.
    source /home/wsy_cellspace/.bashrc
  fi
  if command -v proxy_off >/dev/null 2>&1; then
    proxy_off
  fi
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY

  source /home/wsy_cellspace/miniforge3/etc/profile.d/conda.sh
  conda activate cell_insight

  {
    echo "[start]"
    date "+%F %T %Z"
    env | grep -i '_proxy=' || true
    python train_models.py --models unet
    status=$?
    echo "[end] status=$status"
    date "+%F %T %Z"
    exit "$status"
  } >> "$LOG" 2>&1
) 9>"$LOCK"
