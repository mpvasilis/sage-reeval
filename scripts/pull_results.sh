#!/usr/bin/env bash
# Copy results/ and logs/ back from an instance. Run it before destroying the
# instance: the generations, with every reasoning trace, exist only there.
#
# Usage: scripts/pull_results.sh <host> <port> [remote dir]
set -euo pipefail
cd "$(dirname "$0")/.."

host=$1
port=$2
src=${3:-/workspace/sage-reeval}
SSH_OPTS=${SSH_OPTS:-"-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"}

# Every results* directory (smoke runs use their own) plus logs.
ssh $SSH_OPTS -p "$port" "root@$host" \
  "cd '$src' && tar -czf - \$(ls -d results* logs 2>/dev/null)" | tar -xzf - -C .
echo "pulled results*/ and logs/ from root@$host:$src"
