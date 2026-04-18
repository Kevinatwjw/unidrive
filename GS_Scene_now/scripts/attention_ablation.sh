#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/UniScene-Unified-Occupancy-centric-Driving-Scene-Generation"
SCENE_DIR="${ROOT}/GS_Scene"
CONFIG_PATH="${SCENE_DIR}/configs/train_gs_scene.yaml"
RESULT_DIR="${ROOT}/data/results/GS_train"
LOG_DIR="${RESULT_DIR}/attention_ablation_logs"
SUMMARY_MD="${RESULT_DIR}/attention_ablation_summary.md"
SUMMARY_CSV="${RESULT_DIR}/attention_ablation_summary.csv"

export PYTHONPATH="${SCENE_DIR}:${PYTHONPATH:-}"
mkdir -p "${LOG_DIR}"

# 可通过环境变量覆盖
AB_TIMEOUT_SEC="${AB_TIMEOUT_SEC:-45}"
AB_EPOCHS="${AB_EPOCHS:-1}"
AB_BATCH_SIZE="${AB_BATCH_SIZE:-2}"
AB_TFRAME="${AB_TFRAME:-2}"
AB_AMP_DTYPE="${AB_AMP_DTYPE:-bf16}"
AB_SPARSE_BACKEND="${AB_SPARSE_BACKEND:-spconv}"
AB_LOG_EVERY="${AB_LOG_EVERY:-5}"
AB_EXTRA_ARGS="${AB_EXTRA_ARGS:-}"

declare -a LABELS=(
  "flash_to_sdpa_math"
  "sdpa_math_to_custom"
  "custom_only"
)
declare -a ATTN_BACKENDS=(
  "flash"
  "sdpa_math"
  "custom"
)
declare -a ATTN_FALLBACKS=(
  "sdpa_math"
  "custom"
  "none"
)

cd "${SCENE_DIR}"

echo "label,attn_backend,attn_fallback,exit_code,status,batches_logged,avg_iter_sec,first_iter_sec,max_batch_index,steps_per_sec,log_path" > "${SUMMARY_CSV}"

for i in "${!LABELS[@]}"; do
  label="${LABELS[$i]}"
  attn_backend="${ATTN_BACKENDS[$i]}"
  attn_fallback="${ATTN_FALLBACKS[$i]}"
  log_path="${LOG_DIR}/${label}.log"

  echo "[Ablation] Running ${label} (backend=${attn_backend}, fallback=${attn_fallback})"
  set +e
  timeout "${AB_TIMEOUT_SEC}" python train.py \
    --config "${CONFIG_PATH}" \
    --sparse_backend "${AB_SPARSE_BACKEND}" \
    --attn_backend "${attn_backend}" \
    --attn_fallback "${attn_fallback}" \
    --attn_force_fp32 1 \
    --epochs "${AB_EPOCHS}" \
    --batch_size "${AB_BATCH_SIZE}" \
    --Tframe "${AB_TFRAME}" \
    --amp_dtype "${AB_AMP_DTYPE}" \
    --log_every "${AB_LOG_EVERY}" \
    --no_run_val \
    ${AB_EXTRA_ARGS} > "${log_path}" 2>&1
  exit_code=$?
  set -e

  batches_logged="$(awk '/\[Epoch .*Batch /{c++} END{print c+0}' "${log_path}")"
  if [[ -z "${batches_logged}" ]]; then
    batches_logged="0"
  fi

  avg_iter_sec="$(awk -F'it=' '/\[Epoch .*Batch / {split($2,a,"s"); sum+=a[1]; n++} END {if(n>0) printf "%.3f", sum/n; else printf "NA"}' "${log_path}")"
  first_iter_sec="$(awk -F'it=' '/\[Epoch .*Batch / {split($2,a,"s"); printf "%.3f", a[1]; exit} END {if(NR==0) printf "NA"}' "${log_path}")"
  max_batch_index="$(awk '{
    if (match($0, /Batch [0-9]+\//)) {
      s = substr($0, RSTART, RLENGTH);
      gsub("Batch ", "", s);
      gsub("/", "", s);
      b = s + 0;
      if (b > m) m = b;
      seen = 1;
    }
  } END {if (seen) print m; else print "NA"}' "${log_path}")"

  if [[ "${avg_iter_sec}" == "NA" ]]; then
    steps_per_sec="NA"
  else
    steps_per_sec="$(awk -v t="${avg_iter_sec}" 'BEGIN{if(t>0) printf "%.3f", 1.0/t; else printf "NA"}')"
  fi

  if awk '/RuntimeError:/{found=1} END{exit !found}' "${log_path}"; then
    status="runtime_error"
  elif [[ "${exit_code}" == "124" ]]; then
    if [[ "${batches_logged}" -gt 0 ]]; then
      status="stable_timeout"
    else
      status="timeout_no_progress"
    fi
  elif [[ "${exit_code}" == "0" ]]; then
    status="completed"
  else
    status="failed_exit_${exit_code}"
  fi

  echo "${label},${attn_backend},${attn_fallback},${exit_code},${status},${batches_logged},${avg_iter_sec},${first_iter_sec},${max_batch_index},${steps_per_sec},${log_path}" >> "${SUMMARY_CSV}"
done

best_label="$(awk -F',' 'NR>1 && ($5=="stable_timeout" || $5=="completed") {if($10!="NA" && ($10+0)>best){best=$10+0; label=$1}} END {if(label!="") print label; else print "N/A"}' "${SUMMARY_CSV}")"

{
  echo "# Attention Ablation Summary"
  echo
  echo "- timeout(s): \`${AB_TIMEOUT_SEC}\`"
  echo "- epochs: \`${AB_EPOCHS}\`, batch_size: \`${AB_BATCH_SIZE}\`, Tframe: \`${AB_TFRAME}\`"
  echo "- amp_dtype: \`${AB_AMP_DTYPE}\`, sparse_backend: \`${AB_SPARSE_BACKEND}\`"
  echo
  echo "| label | backend | fallback | status | batches_logged | avg_iter_sec | steps_per_sec |"
  echo "|---|---|---|---|---:|---:|---:|"
  awk -F',' 'NR>1 {printf "| %s | %s | %s | %s | %s | %s | %s |\n", $1,$2,$3,$5,$6,$7,$10}' "${SUMMARY_CSV}"
  echo
  echo "## Recommended"
  echo
  echo "- best_by_steps_per_sec: \`${best_label}\`"
  echo "- raw_csv: \`${SUMMARY_CSV}\`"
  echo "- raw_logs: \`${LOG_DIR}\`"
} > "${SUMMARY_MD}"

echo "Ablation done."
echo "Summary: ${SUMMARY_MD}"
echo "CSV: ${SUMMARY_CSV}"
