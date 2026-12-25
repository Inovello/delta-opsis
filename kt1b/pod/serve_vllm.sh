#!/usr/bin/env bash
# Qwen4 on vLLM. Flags = the 32K recipe measured on a real RTX 5090 (vLLM PR 71847), with these changes:
#   speculative decoding OFF (locked rule) | images capped at 4,096 tokens (PR 72244) | cached-token reporting ON
#   --prefix-match-unit 64: a hit may land on every 64th token instead of only on whole 2,112-token blocks (Pod 1's log: "kv lcm block sizes 2112")
#   --max-num-batched-tokens 4096 instead of 2048: a 3,600-token screen then fits in one prompt chunk
# Switches: BATCH, UTIL, CTX, EXTRA="--more --flags"
#   MODEL=venus  Agent-Venus instead of RadixArk's Qwen4; its own config names the 4-bit format (compressed-tensors), so --quantization is left out. Everything else stays the same
#   PMU=0   drops --prefix-match-unit 64 and --enable-mamba-shared-prefix-checkpoint. HYPOTHESIS, not a fix: does the ~80 ms of same-block steps go away?
#   CAP=N   prepares GPU graphs for prompts of up to N tokens (max_prefill_cudagraph_capture_tokens; probe_vllm.py says whether this image knows it)
#   MMT=N   OFF by default: N CPU threads for cutting pictures into patches in the web process (vLLM uses 1). The second variable keeps the engine process itself at 1, its normal state (torch_utils.py)
set -euo pipefail
P=(--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint); [ "${PMU:-1}" = 0 ] && P=()
[ -n "${CAP:-}" ] && P+=(--compilation-config "{\"max_prefill_cudagraph_capture_tokens\": $CAP}")
Q=(--quantization modelopt_mixed); [ "${MODEL:-radixark}" = venus ] && Q=()
[ -n "${MMT:-}" ] && export OMP_NUM_THREADS="$MMT" VLLM_OMP_NUM_THREADS_SET_BY_VLLM=1
exec vllm serve "/workspace/m/${MODEL:-radixark}" --served-model-name qwen4 --host 127.0.0.1 --port 8000 --trust-remote-code \
  "${Q[@]}" --dtype bfloat16 --tensor-parallel-size 1 --disable-flashinfer-autotune \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --max-model-len "${CTX:-32768}" --max-num-seqs 1 \
  --max-num-batched-tokens "${BATCH:-4096}" --gpu-memory-utilization "${UTIL:-0.92}" \
  --mm-processor-kwargs '{"size": {"longest_edge": 4194304, "shortest_edge": 65536}}' \
  --enable-prefix-caching "${P[@]}" --enable-prompt-tokens-details --reasoning-parser qwen4 ${EXTRA:-}
