"""Start and stop the inference server described in a model config.

The command line lives in the config (``serve.command``) so what was run is
visible in one place and copied into every result's metadata. The server runs
detached; its log goes to ``logs/<model>.serve.log``.
"""

from __future__ import annotations

import glob
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .client import ModelConfig

LOG_DIR = Path("logs")


def _paths(cfg: ModelConfig) -> dict[str, Path]:
    return {
        "log": LOG_DIR / f"{cfg.name}.serve.log",
        "pid": LOG_DIR / f"{cfg.name}.pid",
        "info": LOG_DIR / f"{cfg.name}.serve.json",
    }


def _resolve_revision(repo: str | None) -> str | None:
    if not repo:
        return None
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo).sha
    except Exception:  # noqa: BLE001 - metadata only
        return None


def expand_command(command: list[Any]) -> list[str]:
    """Expand arguments containing ``*`` to the first matching path.

    GGUF repos name their files freely and large ones are split into shards;
    llama.cpp wants the first shard and finds the rest itself.
    """
    out = []
    for arg in map(str, command):
        if "*" in arg:
            matches = sorted(glob.glob(arg))
            if not matches:
                raise SystemExit(f"no file matches {arg}; download the model first")
            arg = matches[0]
        out.append(arg)
    return out


def is_ready(cfg: ModelConfig) -> bool:
    try:
        r = httpx.get(f"{cfg.base_url.rstrip('/')}/models", timeout=5)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def start(cfg: ModelConfig, timeout_s: float = 5400) -> int:
    if not cfg.serve.get("command"):
        raise SystemExit(f"{cfg.name}: no serve.command in the model config")
    if is_ready(cfg):
        raise SystemExit(f"something already answers on {cfg.base_url}; stop it first")
    LOG_DIR.mkdir(exist_ok=True)
    p = _paths(cfg)
    cmd = expand_command(cfg.serve["command"])
    # One log per start; the previous one is kept as .1 so old errors never
    # read as the current server's.
    if p["log"].exists():
        p["log"].replace(p["log"].with_name(p["log"].name + ".1"))
    log = p["log"].open("wb")
    # Behave as if the server's venv were activated: vLLM JIT-compiles kernels
    # with tools (ninja) that live next to its executable.
    env = dict(os.environ)
    bin_dir = Path(cmd[0]).parent
    if bin_dir.is_dir():
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.Popen(
        cmd,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=(os.name == "posix"),
    )
    p["pid"].write_text(str(proc.pid))
    info: dict[str, Any] = {
        "command": cmd,
        "hf_repo": cfg.serve.get("hf_repo"),
        "hf_revision": _resolve_revision(cfg.serve.get("hf_repo")),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pid": proc.pid,
    }
    p["info"].write_text(json.dumps(info, indent=2))
    print(f"started {cfg.name} (pid {proc.pid}), log: {p['log']}")

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = p["log"].read_text(errors="replace")[-4000:]
            raise SystemExit(f"server exited with {proc.returncode}. Log tail:\n{tail}")
        if is_ready(cfg):
            info["ready_after_s"] = round(timeout_s - (deadline - time.time()), 1)
            p["info"].write_text(json.dumps(info, indent=2))
            print(f"{cfg.name} ready at {cfg.base_url}")
            return proc.pid
        time.sleep(10)
    stop(cfg)
    raise SystemExit(f"{cfg.name} not ready after {timeout_s:.0f}s; see {p['log']}")


def stop(cfg: ModelConfig, grace_s: float = 90) -> None:
    p = _paths(cfg)
    if not p["pid"].exists():
        print(f"no pid file for {cfg.name}")
        return
    pid = int(p["pid"].read_text())
    try:
        if os.name == "posix":
            os.killpg(pid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        p["pid"].unlink()
        return
    deadline = time.time() + grace_s
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            break
        time.sleep(2)
    else:
        if os.name == "posix":
            os.killpg(pid, signal.SIGKILL)
    p["pid"].unlink(missing_ok=True)
    print(f"stopped {cfg.name}")


def serve_info(cfg: ModelConfig) -> dict[str, Any]:
    path = _paths(cfg)["info"]
    return json.loads(path.read_text()) if path.exists() else {}


if __name__ == "__main__":  # pragma: no cover
    action, config = sys.argv[1], sys.argv[2]
    model_cfg = ModelConfig.from_yaml(config)
    start(model_cfg) if action == "start" else stop(model_cfg)
