#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-python}"
output="${OUTPUT_ROOT:-runs/reproduction}"
vectors="$output/vectors"
vstar="${VSTAR_ROOT:-data/vstar}"
source_model="${SOURCE_MODEL:-ChenShawn/DeepEyes-7B}"
target_model="${TARGET_MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
images="${EXTRACTION_ROOT:-data/extraction}"
mkdir -p "$output"

run() {
  local name="$1"
  shift
  printf '\n[%s] %s\n' "$(date -Is)" "$name"
  "$python_bin" -u "$@" 2>&1 | tee -a "$output/$name.log"
}

run extract-vectors extract_vectors.py --model "$source_model" --image-root "$images" --vector-dir "$vectors"
run extract-unified extract_unified.py --model "$source_model" --image-root "$images" --vector-dir "$vectors"

common=(--model "$target_model" --vstar-root "$vstar")
for mode in base both grounding reasoning; do
  run "$mode" eval_vstar.py "${common[@]}" --mode "$mode" --vector-dir "$vectors" --output-dir "$output/$mode"
done
for schedule in all-steps non-answer; do
  run "unified-$schedule" eval_unified.py "${common[@]}" --schedule "$schedule" --vector-dir "$vectors" \
    --output-dir "$output/unified-$schedule"
done

if [[ -n "${JUDGE_API_URL:-}" ]]; then
  run judge -m viscot_steer.judge --api-url "$JUDGE_API_URL" \
    --model "${JUDGE_MODEL:-Qwen/Qwen2.5-32B-Instruct}" \
    "$output"/{base,both,grounding,reasoning,unified-all-steps,unified-non-answer}
elif [[ -n "${JUDGE_CHECKPOINT:-}" ]]; then
  JUDGE_SERVER_LOG="$output/judge-server.log" bash scripts/judge_local.sh \
    "$output"/{base,both,grounding,reasoning,unified-all-steps,unified-non-answer} 2>&1 | tee -a "$output/judge.log"
fi
