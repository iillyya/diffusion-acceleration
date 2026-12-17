#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "Usage: bash $0 TIMING_GPU QUALITY_GPU OUTPUT_DIR" >&2
  exit 2
fi

project=$(cd -- "$(dirname -- "$0")" && pwd)
baseline="$project/runs/daed_default"
sweep="$project/runs/daed_beta_sweep"
output_dir=$3
python=${DAED_PYTHON:-python}

if ! command -v "$python" > /dev/null; then
  echo "Python executable not found: $python" >&2
  exit 2
fi

timing_gpu=$1
quality_gpu=$2
if [[ "$timing_gpu" == "$quality_gpu" ]]; then
  echo "Select two distinct GPUs." >&2
  exit 2
fi

mkdir -p -- "$output_dir"
printf 'Timing GPU:  %s\nQuality GPU: %s\n' "$timing_gpu" "$quality_gpu"

run_benchmark() {
  local name=$1
  shift
  printf '\n[%s] Starting %s\n' "$(date +'%F %T %z')" "$name"
  "$python" -u "$project/compare_dae_weights.py" \
    --device cuda:0 --baseline-run "$baseline" \
    --run-dir "$output_dir/$name" "$@"
}

run_timing() (
  export CUDA_VISIBLE_DEVICES="$timing_gpu"
  for repeat in 1 2 3; do
    run_benchmark "timing_rep$repeat" --timing-only --split 33 --samples 5000
  done
)

run_quality() (
  export CUDA_VISIBLE_DEVICES="$quality_gpu"
  for seed in 43 44 45; do
    run_benchmark "quality_seed$seed" --split 33 --samples 5000 --generation-seed "$seed"
  done

  for k in 5 8 11 19 33; do
    checkpoint="$sweep/daed_k$k.pt"
    if [[ "$k" == 33 ]]; then
      checkpoint="$baseline/daed_k33.pt"
    fi
    run_benchmark "raw_sweep_k$k" --split "$k" --dae-checkpoint "$checkpoint" \
      --samples 2000 --reference-offset 5000
  done
)

run_timing >"$output_dir/timing.log" 2>&1 &
timing_pid=$!
run_quality >"$output_dir/quality.log" 2>&1 &
quality_pid=$!

status=0
if wait "$timing_pid"; then
  echo "Timing worker completed."
else
  echo "Timing worker failed (exit $?). See $output_dir/timing.log." >&2
  status=1
fi
if wait "$quality_pid"; then
  echo "Quality worker completed."
else
  echo "Quality worker failed (exit $?). See $output_dir/quality.log." >&2
  status=1
fi
exit "$status"
