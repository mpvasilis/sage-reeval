#!/usr/bin/env bash
# Copy this repo to an instance over ssh, without venvs, data or results.
# Works from Git Bash on Windows (needs only tar and ssh).
#
# Usage: scripts/push_to_instance.sh <host> <port> [remote dir]
#   host and port come from: vastai ssh-url <instance id>
set -euo pipefail
cd "$(dirname "$0")/.."

host=$1
port=$2
dest=${3:-/workspace/sage-reeval}
# New instances have new host keys; accept them on first use, refuse changes after.
SSH_OPTS=${SSH_OPTS:-"-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"}

tar --exclude=.venv --exclude=data --exclude=third_party --exclude=results \
    --exclude=logs --exclude=__pycache__ --exclude=.pytest_cache -czf - . \
  | ssh $SSH_OPTS -p "$port" "root@$host" "mkdir -p '$dest' && tar --no-same-owner -xzf - -C '$dest'"
echo "pushed to root@$host:$dest"
