#!/bin/bash
# Starts the mistral.rs server on Metal, runs mistralrs_client.py (1 warm-up and RUNS measured
# requests), then stops the server. The server log goes to <log>.server.log.
# Usage: mistralrs_single.sh <log> <prompt_file> [server flags...]
set -u
log=$1
prompt=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
port=${PORT:-8031}
runs=${RUNS:-3}

t0=$(python3 -c "import time; print(time.time())")
"$MISTRALRS_DIR/target/release/mistralrs" serve -p "$port" --prefix-cache-n 0 --no-ui "$@" > "$log.server.log" 2>&1 &
srv=$!
ready=0
for _ in $(seq 1 600); do
  if curl -sf "http://127.0.0.1:$port/v1/models" > "$log.models.json" 2>/dev/null; then ready=1; break; fi
  if ! kill -0 "$srv" 2>/dev/null; then break; fi
  sleep 0.5
done
if [ "$ready" != 1 ]; then
  echo "SERVER_FAILED"
  tail -n 40 "$log.server.log"
  kill -9 "$srv" 2>/dev/null
  exit 3
fi
t1=$(python3 -c "import time; print(time.time())")
echo "SERVER_READY after $(python3 -c "print(round($t1 - $t0, 1))") s (load, not in the runs)"
model=$(python3 -c "import json; print(json.load(open('$log.models.json'))['data'][0]['id'])")
URL="http://127.0.0.1:$port" MODEL="$model" uv run --quiet --script "$here/mistralrs_client.py" "$prompt" "$runs"
rc=$?
kill -INT "$srv" 2>/dev/null
sleep 3
kill -9 "$srv" 2>/dev/null
exit $rc
