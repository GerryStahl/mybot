#!/usr/bin/env bash
# Start (or stop) the local SearXNG metasearch server used by MYbot's web and paper search.
# Usage: scripts/start_searxng.sh [stop|status]      (no Docker; installed in the git-ignored folder searxng/ of this project)
set -euo pipefail

DIR="${SEARXNG_DIR:-$(cd "$(dirname "$0")/.." && pwd)/searxng}"
PORT=8888
PIDFILE="$DIR/searxng.pid"
LOG="$DIR/searxng.log"

[ -x "$DIR/.venv/bin/python" ] || { echo "SearXNG is not installed in $DIR (see README, 'Web search')."; exit 1; }

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-start}" in
  stop)
    if running; then kill "$(cat "$PIDFILE")" && rm -f "$PIDFILE" && echo "SearXNG stopped."; else echo "SearXNG is not running."; fi
    ;;
  status)
    if running; then echo "SearXNG is running (pid $(cat "$PIDFILE")) at http://127.0.0.1:$PORT"; else echo "SearXNG is not running."; fi
    ;;
  start)
    if running; then echo "SearXNG is already running at http://127.0.0.1:$PORT"; exit 0; fi
    [ -f "$DIR/.secret" ] || python3 -c "import secrets; print(secrets.token_hex(32))" > "$DIR/.secret"
    chmod 600 "$DIR/.secret"
    cd "$DIR"
    SEARXNG_SECRET="$(cat "$DIR/.secret")" SEARXNG_SETTINGS_PATH="$DIR/mybot-settings.yml" \
      nohup .venv/bin/python -m searx.webapp > "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 30); do
      if curl -fs -o /dev/null "http://127.0.0.1:$PORT/healthz" 2>/dev/null || curl -fs -o /dev/null "http://127.0.0.1:$PORT/"; then
        echo "SearXNG is running at http://127.0.0.1:$PORT (log: $LOG)"; exit 0
      fi
      sleep 1
    done
    echo "SearXNG did not start in 30 seconds. See $LOG"; tail -5 "$LOG"; exit 1
    ;;
  *) echo "Usage: $0 [start|stop|status]"; exit 2 ;;
esac
