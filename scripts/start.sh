#!/usr/bin/env bash
# The container's start (Dockerfile CMD): the Bun server (server-ts) in front on the container's port, answering what
# it owns and passing the rest to the Rust server, which listens on this machine only and asks Bun for the accounts,
# sessions, Groups, balances and tokens with a key made now. If either stops, both go and the container restarts.
set -uo pipefail
# (Bun's client holds 256 requests at once by default, every app's event stream among them: full, every call waited)
export BUN_CONFIG_MAX_HTTP_REQUESTS=16384
export CAPIKOMA_INTERNAL_KEY=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
PUBLIC=${CAPIKOMA_BIND:-0.0.0.0:7878}
RUST=127.0.0.1:7880
STATE=${CAPIKOMA_ROOT:-/data}/.capikoma
mkdir -p "$STATE"
( cd /opt/capikoma/server-ts && CAPIKOMA_TS_PORT=${PUBLIC##*:} CAPIKOMA_RUST_URL=http://$RUST CAPIKOMA_TS_DB="file:$STATE/capikoma.db" \
    CAPIKOMA_STATE_DIR="$STATE" CAPIKOMA_TS_MIGRATIONS=/opt/capikoma/server-ts/migrations exec bun src/index.ts ) &
CAPIKOMA_BIND=$RUST CAPIKOMA_ACCOUNTS_URL=http://127.0.0.1:${PUBLIC##*:} capikoma &
# (the Rust server alive but answering nothing, every worker waiting on a lock: 2026-11-18 02:10 it hung 20 minutes
# with users on it. Asked every 30 s after its start; three silences in a row stop the container, which restarts)
( cd /opt/capikoma/server-ts && exec bun -e '
  const url = "http://'"$RUST"'/healthz"; let miss = 0;
  await Bun.sleep(120000);
  for (;;) {
    // (any answer is alive, a 404 too: only silence is the hang; its health route is under its base path)
    try { await fetch(url, { signal: AbortSignal.timeout(20000) }); miss = 0; } catch { miss += 1; }
    if (miss >= 3) { console.error("start.sh: the Rust server answers nothing for 90 s"); process.exit(1); }
    await Bun.sleep(30000);
  }' ) &
wait -n
echo "start.sh: a server stopped ($?), the container restarts" >&2
kill $(jobs -p) 2>/dev/null
exit 1
