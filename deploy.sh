#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ "${1:-}" != "--env" || $# -ne 2 ]]; then
  echo "Usage: ./deploy.sh --env local|remote" >&2
  exit 2
fi

case "$2" in
  local|remote)
    command -v uv >/dev/null || { echo "Install uv first." >&2; exit 1; }
    command -v ffmpeg >/dev/null || { echo "Install ffmpeg first." >&2; exit 1; }
    [[ -f "${VOICE_ENV_FILE:-.env}" ]] || { echo "Voice environment file is missing." >&2; exit 1; }
    [[ "$2" != "remote" ]] || export VOICE_RUNTIME_MODE=remote
    uv sync --no-dev
    exec uv run --no-sync python - <<'PY'
import os

import psycopg
from dotenv import load_dotenv

load_dotenv(os.environ.get("VOICE_ENV_FILE", ".env"))
with psycopg.connect(os.environ["DATABASE_URL"]) as db:
    agent = None
    if os.environ.get("VOICE_AGENT_ID"):
        agent = db.execute(
            "select id,customer_id,max_calls from portal_agents where id=%s::uuid and status<>'archived'",
            (os.environ["VOICE_AGENT_ID"],),
        ).fetchone()
    if agent is None and os.environ.get("PHONE_NUMBER_ID"):
        agent = db.execute(
            "select id,customer_id,max_calls from portal_agents where phone_number_id=%s and status<>'archived' order by updated_at desc limit 1",
            (os.environ["PHONE_NUMBER_ID"],),
        ).fetchone()
    if agent is None:
        agent = db.execute(
            """select a.id,a.customer_id,a.max_calls from portal_whatsapp_links l
               join portal_agents a on a.id=l.agent_id and a.customer_id=l.customer_id
               where l.enabled and a.status<>'archived'
               order by (l.status='connected') desc,l.updated_at desc limit 1"""
        ).fetchone()
    if agent is None:
        raise SystemExit("No enabled voice agent or WhatsApp workspace is available in Neon.")
    if os.environ.get("SERENDIB_INBOUND") != "1":
        db.execute(
            "update portal_agents set status='warming_up', heartbeat_at=null, telemetry='{}' where id=%s",
            (agent[0],),
        )

os.environ["VOICE_AGENT_ID"] = str(agent[0])
os.environ["VOICE_CUSTOMER_ID"] = str(agent[1])
os.environ["MAX_CALLS"] = str(agent[2])
if os.environ.get("VOICE_RUNTIME_MODE") == "remote":
    os.environ["VOICE_RUNTIME_URL"] = "https://whatsapp.serendibai.lk"
print("Starting voice server.", flush=True)
from app.store import run_runtime
run_runtime()
PY
    ;;
  *)
    echo "Usage: ./deploy.sh --env local|remote" >&2
    exit 2
    ;;
esac
