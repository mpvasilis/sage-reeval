#!/usr/bin/env bash
# Follow-ups on one GPU instance, one model on disk at a time:
#   1. SciCode with background, seeds 1 and 2, for Sage-A1.5 and Qwen3.6.
#      Seed 0 is already in results-background; the report combines them.
#   2. Qwen3.5-4B and 9B on SciCode and IFBench as in configs/baseline.yaml,
#      then the IFBench answers that hit the 32,768-token cap rerun at
#      65,536 (configs/ifbench-budget.yaml).
#
# SciCode grading needs no GPU and takes up to half an hour per model, so it
# runs in the background while the next model downloads and generates.
# Resumable: rerun it after an interruption and finished items are skipped.
#
# Env: BG_MODELS    model configs for step 1 (default Sage, then Qwen3.6)
#      BASE_MODELS  model configs for step 2 (default Qwen3.5-4B, then 9B)
#      BG_SEEDS     seeds for step 1 (default "1 2")
#      SKIP_GOLD=1  skip the gold check (it already passed on this box)
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=.venv/bin/python
EVAL=.venv/bin/sage-reeval
HF=.venv/bin/hf
BG_MODELS=${BG_MODELS-"configs/models/sage-a15-bf16.yaml configs/models/qwen36-35b-a3b.yaml"}
BASE_MODELS=${BASE_MODELS-"configs/models/qwen35-4b.yaml configs/models/qwen35-9b.yaml"}
BG_SEEDS=${BG_SEEDS:-"1 2"}

field() {  # field <config> <key> [serve]
  "$PY" -c 'import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c = c["serve"] if len(sys.argv) > 3 else c
print(c.get(sys.argv[2]) or "")' "$@"
}

serving=""
cleanup() { [ -z "$serving" ] || "$EVAL" serve stop --model "$serving" || true; }
trap cleanup EXIT

up() {  # download one model and serve it
  local repo
  repo=$(field "$1" hf_repo serve)
  echo "== $1 ($repo) $(date -u +%T)"
  "$HF" download "$repo" >/dev/null
  "$EVAL" serve start --model "$1"
  serving=$1
}

down() {  # stop the server and delete the weights
  "$EVAL" serve stop --model "$1"
  serving=""
  bash scripts/instance/prune_model.sh "$(field "$1" hf_repo serve)"
}

warn() { echo "warning: $1 left request errors; rerun this script to retry" >&2; }

mkdir -p logs reruns
if [ "${SKIP_GOLD:-0}" != 1 ]; then
  "$EVAL" gold-check
fi

graders=()
for cfg in $BG_MODELS; do
  tag=$(basename "$cfg" .yaml)
  args=(--config configs/scicode-background.yaml --model "$cfg" --bench scicode --seeds $BG_SEEDS)
  up "$cfg"
  "$EVAL" generate "${args[@]}" > "logs/$tag.scicode-background-seeds.gen.log" 2>&1 \
    || warn "scicode-background $tag"
  down "$cfg"
  "$EVAL" score "${args[@]}" > "logs/$tag.scicode-background-seeds.score.log" 2>&1 &
  graders+=($!)
done

for cfg in $BASE_MODELS; do
  tag=$(basename "$cfg" .yaml)
  model=$(field "$cfg" name)
  up "$cfg"
  "$EVAL" generate --model "$cfg" --bench scicode > "logs/$tag.scicode.gen.log" 2>&1 &
  scicode=$!
  # IFBench ends well before SciCode, so its capped answers are rerun while
  # SciCode still generates against the same server.
  "$EVAL" run --model "$cfg" --bench ifbench > "logs/$tag.ifbench.run.log" 2>&1 || warn "ifbench $tag"
  "$PY" scripts/truncated_ids.py results "$model" ifbench > "reruns/$model.ifbench.json"
  cp "reruns/$model.ifbench.json" "logs/$model.ifbench-reruns.json"
  "$EVAL" run --config configs/ifbench-budget.yaml --model "$cfg" --bench ifbench \
    --ids-file "reruns/$model.ifbench.json" > "logs/$tag.ifbench-budget.run.log" 2>&1 \
    || warn "ifbench-budget $tag"
  wait "$scicode" || warn "scicode $tag"
  grep -hE "seed[0-9]+:" "logs/$tag.ifbench.run.log" "logs/$tag.ifbench-budget.run.log" || true
  down "$cfg"
  "$EVAL" score --model "$cfg" --bench scicode > "logs/$tag.scicode.score.log" 2>&1 &
  graders+=($!)
done

for pid in "${graders[@]}"; do wait "$pid" || true; done
grep -hE "seed[0-9]+:" logs/*.score.log || true

# Reports of what this box ran, into logs/ so they never overwrite the
# combined reports made on the workstation.
"$EVAL" report --results-dir results-background --out logs/followups-background.md >/dev/null || true
"$EVAL" report --results-dir results --out logs/followups-baseline.md >/dev/null || true
echo "followups done $(date -u +%T)"
