#!/usr/bin/env bash
# One-time setup on a fresh GPU instance (Ubuntu + CUDA devel image, root).
#
#   /opt/venv-vllm      vLLM in its own venv, so its pinned torch never
#                       clashes with the harness dependencies
#   /opt/llama.cpp      llama-server built with CUDA, for the GGUF runs
#   ./.venv             this harness
#
# Then it fetches the benchmark data and runs the unit tests. Safe to rerun:
# finished pieces are skipped.
#
# Env: VLLM_SPEC (default "vllm>=0.19.0", the minimum the Qwen3.6 card names)
#      WITH_LLAMACPP=0 to skip the llama.cpp build
set -euo pipefail
cd "$(dirname "$0")/../.."

VLLM_SPEC=${VLLM_SPEC:-"vllm>=0.19.0"}
WITH_LLAMACPP=${WITH_LLAMACPP:-1}
MIN_MBPS=${MIN_MBPS:-20}   # MB/s from Hugging Face; below this the 72 GB download takes hours

# Listed bandwidth on vast.ai can be far from real. Measure before spending
# time on installs: one weight shard for 20 seconds.
speed=$(curl -L -o /dev/null -s --max-time 20 -w "%{speed_download}" \
  https://huggingface.co/InternScience/Sage-A1.5/resolve/main/model-00013-of-00014.safetensors || echo 0)
mbps=$(awk -v s="$speed" 'BEGIN { printf "%d", s / 1e6 }')
echo "Hugging Face download speed: ${mbps} MB/s"
if [ "$mbps" -lt "$MIN_MBPS" ]; then
  echo "too slow (need ${MIN_MBPS} MB/s); pick another machine or set MIN_MBPS=0" >&2
  exit 2
fi

# Triton (inside vLLM) compiles a C helper at startup against the venv's
# Python, so the system Python needs its headers.
need=()
for bin in git curl cmake g++; do command -v "$bin" >/dev/null || need+=("$bin"); done
[ -f /usr/include/python3.12/Python.h ] || need+=(python3.12-dev)
if [ ${#need[@]} -gt 0 ]; then
  apt-get update -qq
  apt-get install -y -qq git curl cmake build-essential python3.12-dev >/dev/null
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# vLLM pulls a few GB of wheels; one slow mirror should not end the run.
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
retry() {
  local n
  for n in 1 2 3; do
    "$@" && return 0
    echo "attempt $n failed: $*" >&2
    sleep 20
  done
  return 1
}

if [ ! -x /opt/venv-vllm/bin/vllm ]; then
  uv venv --allow-existing /opt/venv-vllm --python 3.12
  VIRTUAL_ENV=/opt/venv-vllm retry uv pip install "$VLLM_SPEC" --torch-backend=auto
fi
mkdir -p logs
/opt/venv-vllm/bin/python -c "import vllm; print(vllm.__version__)" | tee logs/vllm-version.txt

if [ "$WITH_LLAMACPP" = 1 ] && [ ! -x /opt/llama.cpp/build/bin/llama-server ]; then
  [ -d /opt/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp
  cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
  cmake --build /opt/llama.cpp/build -j"$(nproc)" --target llama-server
fi
if [ -d /opt/llama.cpp ]; then
  git -C /opt/llama.cpp rev-parse HEAD | tee logs/llamacpp-commit.txt
fi

[ -x .venv/bin/python ] || uv venv .venv --python 3.12
retry uv pip install --python .venv/bin/python -e ".[scicode,ifbench,dev]"

.venv/bin/python scripts/fetch_data.py
.venv/bin/python -m pytest -q
echo "bootstrap done"
