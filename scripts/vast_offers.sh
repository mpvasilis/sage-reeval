#!/usr/bin/env bash
# List the cheapest vast.ai offers that can run the whole baseline on one GPU.
# Read-only: renting is a separate, explicit "vastai create instance".
#
# Sage-A1.5 in BF16 is 72 GB of weights, so the floor is a 96 GB card
# (RTX PRO 6000) or an H200. Three models plus venvs need ~200 GB of disk, or 160 GB with PRUNE_MODELS=1.
# CUDA 12.8 is the minimum for Blackwell cards.
#
# Hosts bill downloads per GB on top of the hourly price, so the table also
# shows what pulling DOWNLOAD_GB costs there. The full baseline pulls about
# 175 GB (three models, wheels, data); one model is about 85 GB.
#
# Env: MIN_GPU_RAM (GB, default 90), MIN_DISK (GB, default 160), LIMIT (default 10),
#      DOWNLOAD_GB (default 175)
set -euo pipefail

MIN_GPU_RAM=${MIN_GPU_RAM:-90}
MIN_DISK=${MIN_DISK:-160}
LIMIT=${LIMIT:-10}
DOWNLOAD_GB=${DOWNLOAD_GB:-175}

OFFERS_JSON=$(vastai search offers \
  "num_gpus=1 cpu_arch=amd64 gpu_ram>=${MIN_GPU_RAM} disk_space>=${MIN_DISK} cuda_vers>=12.8 reliability>0.98 verified=true rentable=true inet_down>=500" \
  --storage "$MIN_DISK" -o dph_total --limit "$LIMIT" --raw)
export OFFERS_JSON
python - "$DOWNLOAD_GB" <<'PY'
import json, os, sys

gb = float(sys.argv[1])
rows = json.loads(os.environ["OFFERS_JSON"])
print(f"{'id':>10}  {'gpu':<22} {'$/h':>6} {'$/GB':>7} {'dl $':>6} {'Mbps':>6} {'cpu':>4} {'ram':>5}  where")
for o in rows:
    per_gb = o.get("inet_down_cost") or 0.0
    print(f"{o['id']:>10}  {o['gpu_name']:<22} {o['dph_total']:>6.3f} {per_gb:>7.4f} {per_gb * gb:>6.2f} "
          f"{o['inet_down']:>6.0f} {o['cpu_cores_effective']:>4.0f} {o['cpu_ram'] / 1024:>5.0f}  {o.get('geolocation', '')}")
PY
