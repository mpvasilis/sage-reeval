#!/usr/bin/env bash
# Two follow-ups to the baseline, one model at a time, both against one server:
#   1. SciCode with background, seed 0       (configs/scicode-background.yaml)
#   2. IFBench prompts that hit the 32,768-token cap, rerun at 65,536
#      (configs/ifbench-budget.yaml, ids from reruns/<model>.ifbench.json)
# Each model's weights are deleted once its runs finish, so one model is on
# disk at a time. Resumable: rerun it after an interruption.
#
# Env: MODELS  model configs, in order (default Sage, then Qwen3.6)
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=.venv/bin/python
EVAL=.venv/bin/sage-reeval
HF=.venv/bin/hf
MODELS=${MODELS:-"configs/models/sage-a15-bf16.yaml configs/models/qwen36-35b-a3b.yaml"}

field() {  # field <config> <key> [serve]
  "$PY" -c 'import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c = c["serve"] if len(sys.argv) > 3 else c
print(c.get(sys.argv[2]) or "")' "$@"
}

for cfg in $MODELS; do
  repo=$(field "$cfg" hf_repo serve)
  model=$(field "$cfg" name)
  tag=$(basename "$cfg" .yaml)
  echo "== $cfg ($repo) $(date -u +%T)"
  "$HF" download "$repo" >/dev/null

  "$EVAL" serve start --model "$cfg"
  trap '"$EVAL" serve stop --model "$cfg"' EXIT
  "$EVAL" run --config configs/scicode-background.yaml --model "$cfg" --bench scicode \
    > "logs/$tag.scicode-background.run.log" 2>&1 &
  bg=$!
  "$EVAL" run --config configs/ifbench-budget.yaml --model "$cfg" --bench ifbench \
    --ids-file "reruns/$model.ifbench.json" > "logs/$tag.ifbench-budget.run.log" 2>&1 &
  budget=$!
  wait "$bg" || echo "warning: scicode-background left request errors; rerun to retry" >&2
  wait "$budget" || echo "warning: ifbench-budget left request errors; rerun to retry" >&2
  grep -hE "seed[0-9]+:" "logs/$tag.scicode-background.run.log" "logs/$tag.ifbench-budget.run.log" || true
  "$EVAL" serve stop --model "$cfg"
  trap - EXIT
  bash scripts/instance/prune_model.sh "$repo"
done

"$EVAL" report --results-dir results-background --reference sage-a1.5-bf16
echo "diagnostics done $(date -u +%T)"
