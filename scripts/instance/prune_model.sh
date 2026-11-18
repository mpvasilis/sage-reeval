#!/usr/bin/env bash
# Delete one model's weights from the Hugging Face cache and free the space.
#
# Usage: scripts/instance/prune_model.sh <hf repo> [local dir]
#
# Newer huggingface_hub keeps file contents in a shared hub/blobs store, with
# a .refs file naming the repos that use each blob. Deleting the repo
# directory alone frees nothing, so the blobs only this repo used go too.
set -euo pipefail
cd "$(dirname "$0")/../.."

repo=$1
local_dir=${2:-}
if [ -n "$local_dir" ]; then
  rm -rf "$local_dir"
else
  hub="${HF_HOME:-$HOME/.cache/huggingface}/hub"
  rm -rf "$hub/models--${repo//\//--}"
  .venv/bin/python - "$hub" "models--${repo//\//--}/" <<'EOF'
import glob, os, sys
hub, prefix = sys.argv[1], sys.argv[2]
for refs in glob.glob(os.path.join(hub, "blobs", "*", "*.refs")):
    users = [line.strip() for line in open(refs) if line.strip()]
    if users and all(u.startswith(prefix) for u in users):
        base = refs[: -len(".refs")]
        for path in (base, base + ".lock", refs):
            if os.path.exists(path):
                os.remove(path)
EOF
fi
echo "pruned weights of $repo"
