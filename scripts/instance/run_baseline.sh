#!/usr/bin/env bash
# Full baseline on one GPU instance: gold check, then every model on every
# benchmark, then the report. Resumable: rerun it after any interruption and
# finished items are skipped.
#
# Env: MODELS      model configs to run, in order
#      BENCHES     benchmarks to run (default "scicode ifbench")
#      RESULTS_DIR where runs and the report go (default "results"); use a
#                  separate one for smoke runs so they never mix with real ones
#      EXTRA_ARGS  passed to every "sage-reeval run", e.g. "--limit 3 --seeds 0"
#                  for a smoke run that costs minutes instead of hours
#      ALLOW_GOLD_FAIL=1 to continue when reference solutions fail
#      SKIP_GOLD=1 to skip the gold check (it already passed on this box)
#      PRUNE_MODELS=1 deletes each model's weights once its runs finish, so
#                  the three models fit on a 160 GB disk one after another
#      PARALLEL=1  runs the benchmarks of a model at the same time against one
#                  server; SciCode's steps are sequential within a problem, so
#                  alone it leaves the GPU half idle near the end. Each
#                  benchmark then logs to logs/<model>.<bench>.run.log
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=.venv/bin/python
EVAL=.venv/bin/sage-reeval
HF=.venv/bin/hf
MODELS=${MODELS:-"configs/models/sage-a15-bf16.yaml configs/models/sage-a15-q4km.yaml configs/models/qwen36-35b-a3b.yaml"}
BENCHES=${BENCHES:-"scicode ifbench"}
EXTRA_ARGS=${EXTRA_ARGS:-}
RESULTS_DIR=${RESULTS_DIR:-results}

serve_field() {  # serve_field <config> <key>
  "$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["serve"].get(sys.argv[2]) or "")' "$1" "$2"
}

# 1. The harness must reproduce SciCode's own reference solutions before any
#    GPU time is spent on models. No GPU needed for this step.
if [ "${SKIP_GOLD:-0}" != 1 ] && ! "$EVAL" gold-check; then
  if [ "${ALLOW_GOLD_FAIL:-0}" != 1 ]; then
    echo "gold check failed; fix the environment or set ALLOW_GOLD_FAIL=1" >&2
    exit 1
  fi
fi

for cfg in $MODELS; do
  repo=$(serve_field "$cfg" hf_repo)
  local_dir=$(serve_field "$cfg" local_dir)
  echo "== $cfg ($repo)"
  if [ -n "$local_dir" ]; then
    "$HF" download "$repo" --local-dir "$local_dir"
  else
    "$HF" download "$repo"
  fi

  "$EVAL" serve start --model "$cfg"
  trap '"$EVAL" serve stop --model "$cfg"' EXIT
  run_bench() {
    # shellcheck disable=SC2086
    "$EVAL" run --model "$cfg" --bench "$1" --results-dir "$RESULTS_DIR" $EXTRA_ARGS \
      || echo "warning: $1 left items with request errors; rerun this script to retry them" >&2
  }
  if [ "${PARALLEL:-0}" = 1 ]; then
    name=$(basename "$cfg" .yaml)
    pids=()
    for bench in $BENCHES; do
      run_bench "$bench" > "logs/$name.$bench.run.log" 2>&1 &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || true; done
    for bench in $BENCHES; do grep -E "^[^ ]+ $bench seed" "logs/$name.$bench.run.log" || true; done
  else
    for bench in $BENCHES; do run_bench "$bench"; done
  fi
  "$EVAL" serve stop --model "$cfg"
  trap - EXIT

  if [ "${PRUNE_MODELS:-0}" = 1 ]; then
    bash scripts/instance/prune_model.sh "$repo" "$local_dir"
  fi
done

"$EVAL" report --results-dir "$RESULTS_DIR" --reference sage-a1.5-bf16
