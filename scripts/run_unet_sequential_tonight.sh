#!/usr/bin/env bash
# 无人值守：顺序跑 unet 两次训练（run1 完全结束后再 run2）
#
# 用法（仓库根目录）:
#   1. 编辑 configs/unet_run1.yaml、configs/unet_run2.yaml
#      （仅 model / training.optimizer / checkpoint / wandb 四处与主 config 不同）
#   2. 启动:
#      nohup bash scripts/run_unet_sequential_tonight.sh &
#   3. 查看:
#      tail -f logs/unet_sequential_*/master.log
#
# run1 失败则不会启动 run2（set -e）

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN1_CFG="${RUN1_CFG:-configs/unet_run1.yaml}"
RUN2_CFG="${RUN2_CFG:-configs/unet_run2.yaml}"
LOG_DIR="${LOG_DIR:-logs/unet_sequential_$(date +%Y%m%d_%H%M%S)}"
PYTHON="${PYTHON:-python}"

mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/master.log"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$MASTER_LOG"
}

for f in "$RUN1_CFG" "$RUN2_CFG"; do
  if [[ ! -f "$f" ]]; then
    echo "缺少配置文件: $f" >&2
    exit 1
  fi
done

log "工作目录: $ROOT"
log "Run1 配置: $RUN1_CFG"
log "Run2 配置: $RUN2_CFG"
log "日志目录: $LOG_DIR"

log "========== Run1 开始 =========="
"$PYTHON" train_models.py --models unet --config "$RUN1_CFG" 2>&1 | tee "$LOG_DIR/run1.log"
log "========== Run1 结束 (exit=0) =========="

log "========== Run2 开始 =========="
"$PYTHON" train_models.py --models unet --config "$RUN2_CFG" 2>&1 | tee "$LOG_DIR/run2.log"
log "========== Run2 结束 (exit=0) =========="

log "全部完成。checkpoint: 见各 yaml 中 checkpoint.save_dir"
