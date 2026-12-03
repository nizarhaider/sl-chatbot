# SerendibAI Pipecat voice runtime

WhatsApp calls use Pipecat 1.14.0 SmallWebRTC and Gemini 3.8 Live. Gemini handles
speech understanding, server-side turn detection and speech generation. The
application has no local speech models and sends no explicit language locale.

## Editable settings

Administrators edit each agent's opening greeting and system prompt in the portal's
Voice agents page. The portal saves them to Neon, and the runtime reads them for
each call. Model, audio rates and runtime limits remain in `app/config.py`.
Credentials stay in `.env`; agent ownership and tool permissions stay in Neon.
The agent's shared persona is loaded from Neon and composed into both call and
WhatsApp reply prompts. Call and message instructions remain channel-specific.

## Four runtime modules

- `app/server.py`: FastAPI webhooks, incoming WhatsApp calls and outbound case callbacks.
- `app/agent.py`: standard Pipecat pipeline, Gemini settings, greetings and tool hooks.
- `app/store.py`: tenant-scoped call reports, private stereo recordings and heartbeat.
- `app/tools.py`: business tools, permissions, Neon queries and Meta requests.

The pipeline follows the [Pipecat WhatsApp example](https://github.com/pipecat-ai/pipecat-examples/tree/main/whatsapp):
transport input -> user context -> Gemini Live -> transport output -> audio buffer
-> assistant context. Pipecat handles audio conversion, pacing, interruptions,
function-call responses and Gemini reconnection. A small outbound signaling adapter
uses SmallWebRTCConnection's public peer connection. Raw Gemini usage metadata is
preserved by one service override because the portal displays provider-specific fields.

Gemini controls turn detection and interruptions. Each agent's saved greeting and
system prompt define its spoken behavior.

## Configuration and operation

Keep credentials in `.env`: `GEMINI_API_KEY`, `DATABASE_URL`, `PHONE_NUMBER_ID`,
`WHATSAPP_ACCESS_TOKEN`, `VERIFY_TOKEN`, and AWS recording access. Set
`WHATSAPP_APP_SECRET` to verify Meta webhook signatures. Never print credentials.
`VOICE_AGENT_ID` pins the runtime to an agent owning the configured phone number;
startup derives its tenant and concurrency limit from Neon.

`/` reports warming_up, ready or error. Meta calls `/webhook`. The temporary
portal `/cases` page submits signed `/cases/call` requests with
`PORTAL_DEMO_ENABLED=1` and the same `DEMO_SIGNING_SECRET` in the runtime and portal.
Existing permission starts the selected callback immediately; otherwise the approved
`serendibai_demo_call` template requests permission, and acceptance starts it.
Callbacks are limited to five minutes. Ordinary inbound calls use the host agent.
The older generic demo API and text-based CASE selection have been removed.

## Experimental linked-device calls

The portal `/onboarding` page pairs an existing WhatsApp Business app as an
unofficial linked device. `linked-device/` runs the Go call adapter; the local
`app.server:create_bridge_app` WebSocket service forwards PCM to the existing
Pipecat pipeline. The adapter and audio bridge run separately from the company
voice service. Both use the shared `serendib_v2` database and a private
`LINKED_BRIDGE_SECRET`. The adapter keeps pairing credentials under its private
working directory. Never expose these files or the service secret.

The adapter receives start and stop requests through the authenticated
`linked.serendibai.lk` tunnel. It queries the database on startup, account state
changes and calls, rather than continuously polling. Turning off AI answering
disconnects the linked device without deleting the stored pairing. Customers can
unlink it in WhatsApp. This protocol is unofficial and call reliability depends
on WhatsApp's current implementation. Linked calls do not use the Cloud API
message tool.

An authenticated `DELETE /connection` request stops the linked-device session
and removes its local pairing database; the portal uses this when an administrator
deletes a customer workspace.

Build the adapter with `cd linked-device && CGO_ENABLED=0 GOOS=linux GOARCH=arm64
go build -o /tmp/serendib-linked-device .`. The deployment runs the adapter,
audio bridge and their Cloudflare tunnel as separate systemd services.

`uv sync --locked` installs dependencies. `uv run ruff check .` validates Python code.
`./deploy.sh --env local` starts on port 8081 without a public tunnel. Do not
start it alongside the hosted service. `--env remote` is used by
`voice-agent.service` on the existing Mumbai EC2 host. Production requires uv,
Python 3.12 and ffmpeg. Upload source, run `uv sync --locked`, and
restart the service only during the agreed cutover. Remove deleted application
files from the deployment directory as part of that cutover.

Pushes to `main` deploy this directory to EC2, restart the voice service and
linked tunnel, and verify both local and public health endpoints.

Shutdown stops calls, flushes recordings and drains database writes before closing
HTTP clients. Recordings remain MP3 in private S3, caller left and agent right.

## Deferred live validation

This restructure is not a hosted runtime deployment. Before cutover acceptance:

1. Call Talent360 inbound; confirm its original greeting and selected language.
2. Request one showcase callback, testing existing permission and permission acceptance.
3. Confirm Leda, all three language choices and silence behavior.
4. Interrupt a long response and check that queued speech stops promptly.
5. Complete a ticket or appointment; inspect the persisted tenant record.
6. Open the transcript and recording; check both speakers, timing and usage fields.

Transcripts: https://portal.serendibai.lk/dashboard
