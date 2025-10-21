#!/usr/bin/env bash
set -euo pipefail

### ========= Helpers =========

log() { echo "[$(date +'%F %T')] $*"; }

cleanup() {
  log "Stopping any running vLLM servers..."
  pkill -f "vllm serve" || true
  sleep 5
}
trap cleanup EXIT

gpu_count() {
  nvidia-smi -L | grep -c '^GPU ' || echo 0
}

# Returns 0 if P2P is supported between device 0 and 1, else 1.
detect_p2p() {
  python - <<'PY'
import sys
try:
    import torch
    # Treat anything less than 2 GPUs as "no P2P"
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        sys.exit(2)
    ok = torch.cuda.device_can_access_peer(0, 1) and torch.cuda.device_can_access_peer(1, 0)
    sys.exit(0 if ok else 3)
except Exception:
    # On any error, treat as "no P2P"
    sys.exit(4)
PY
  rc=$?
  # 0 = P2P available, anything else = no P2P
  [[ $rc -eq 0 ]]
}


# Derive primary NIC for NCCL TCP path
primary_iface() {
  ip -o -4 route get 1.1.1.1 2>/dev/null | awk '{print $5; exit}'
}

wait_health() {
  local port="$1"
  local timeout="${2:-180}"     # seconds
  local start=$(date +%s)
  log "Waiting for vLLM health endpoint on :$port (timeout ${timeout}s)..."
  until curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do
    sleep 2
    now=$(date +%s)
    if (( now - start > timeout )); then
      log "ERROR: Health check timed out for port ${port}."
      return 1
    fi
  done
  log "vLLM on :$port is healthy."
}

start_vllm() {
  local model_path="$1"
  local port="$2"
  local tp_size="$3"
  local log_file="$4"

  # Base env: always export CUDA_VISIBLE_DEVICES for determinism
  export CUDA_VISIBLE_DEVICES="0,1"
  export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

  local extra_env=""
  local extra_flags=""
  local iface
  iface="$(primary_iface || true)"

  if (( tp_size >= 2 )); then
    if detect_p2p; then
      log "P2P between GPUs is AVAILABLE. Using default NCCL (no TCP-forcing)."
      # No extra env; keep fast path
    else
      log "P2P between GPUs is NOT available. Forcing NCCL over TCP and disabling vLLM custom all-reduce."
      export NCCL_P2P_DISABLE=1
      export NCCL_IB_DISABLE=1
      export NCCL_NET_GDR_LEVEL=0
      export NCCL_CROSS_NIC=1
      export NCCL_SHM_DISABLE=0
      export NCCL_DEBUG=WARN
      if [[ -n "${iface:-}" ]]; then
        export NCCL_SOCKET_IFNAME="${iface}"
      fi
      extra_flags+=" --disable-custom-all-reduce"
    fi
  else
    log "Tensor parallel size is ${tp_size}; no inter-GPU comms needed."
  fi

  # Start server
  log "Launching vLLM: model=${model_path}, port=${port}, tp=${tp_size}"
  nohup vllm serve "${model_path}" \
    --port "${port}" \
    --tensor-parallel-size "${tp_size}" \
    ${extra_flags} \
    > "${log_file}" 2>&1 &

  # Wait until health endpoint responds
  if ! wait_health "${port}" 240; then
    log "Startup failed for ${model_path} on :${port}. Showing last 100 log lines:"
    tail -n 100 "${log_file}" || true
    return 1
  fi
}

run_eval() {
  local model_size="$1"
  log "Running evaluation for ${model_size}..."
  EVALUATION_MODEL_SIZES="${model_size}" python -m app.training.evaluation
}

### ========= Main workflow =========

# If less than 2 GPUs, force TP=1
# TP_SIZE=2
# NGPU=$(gpu_count)
# if (( NGPU < 2 )); then
#   log "Detected ${NGPU} GPU(s). Falling back to --tensor-parallel-size 1."
#   TP_SIZE=1
# fi
TP_SIZE=$(gpu_count)

# Kill any stray servers first
cleanup

# ----- Whisper Medium -----
log "=== Starting Whisper Medium ==="
start_vllm "tmp/models/whisper-medium-finetuned" 8001 "${TP_SIZE}" "vllm_medium.log"
run_eval "medium-finetuned"
cleanup

# ----- Whisper Large-v2 -----
log "=== Starting Whisper Large-v2 ==="
start_vllm "tmp/models/whisper-large-v2-finetuned" 8002 "${TP_SIZE}" "vllm_large_v2.log"
run_eval "large-v2-finetuned"
cleanup

log "Workflow complete. Check vllm_medium.log and vllm_large_v2.log for details."
