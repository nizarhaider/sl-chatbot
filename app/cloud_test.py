import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import aiohttp
import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request, Response
from pipecat.transports.whatsapp.client import WhatsAppClient
from psycopg.types.json import Jsonb

from app.config import GRAPH_API_VERSION
from app.server import Calls, create_bridge_app, prewarm
from app.tools import (
    CallContext,
    DatabaseTools,
    connection,
    test_delivery_state,
    test_reply_recipient,
    whatsapp_api,
)

logger = logging.getLogger(__name__)


def settings():
    required = ('CLOUD_TEST_MODE', 'DATABASE_URL', 'CLOUD_TEST_PRODUCTION_DATABASE_URL', 'WHATSAPP_APP_SECRET', 'VERIFY_TOKEN', 'PHONE_NUMBER_ID', 'LINKED_BRIDGE_SECRET', 'CLOUD_TEST_ENV_TOKEN')
    if any(not os.environ.get(key) for key in required) or os.environ['CLOUD_TEST_MODE'] != '1':
        raise RuntimeError('Cloud test environment is not configured')
    test_db = urlparse(os.environ['DATABASE_URL'])
    production_db = urlparse(os.environ['CLOUD_TEST_PRODUCTION_DATABASE_URL'])
    if not test_db.hostname or not production_db.hostname or test_db.hostname.replace('-pooler.', '.') == production_db.hostname.replace('-pooler.', '.'):
        raise RuntimeError('Cloud test database must use a separate endpoint')
    allow_any = os.environ.get('CLOUD_TEST_ALLOW_ANY') == '1'
    phones = [phone for phone in os.environ.get('CLOUD_TEST_ALLOWED_PHONES', '').split(',') if phone]
    if (not allow_any and not phones) or any(not re.fullmatch(r'\d{10,15}', phone) for phone in phones):
        raise RuntimeError('Configure testers or explicitly allow any sender')
    if not (os.environ.get('WHATSAPP_ACCESS_TOKEN') or os.environ.get('WHATSAPP_TOKEN')):
        raise RuntimeError('Cloud test token is missing')
    return None if allow_any else set(phones)


def check_marker():
    with connection() as db:
        row = db.execute('select token from portal_test_environment limit 1').fetchone()
    if not row or not hmac.compare_digest(row['token'], os.environ['CLOUD_TEST_ENV_TOKEN']):
        raise RuntimeError('Cloud test database marker is missing or invalid')


def configured_test_connection():
    with connection() as db:
        links = db.execute('''select l.id::text from portal_test_config t
            join portal_whatsapp_links l on l.id=t.connection_id
            join portal_agents a on a.id=l.agent_id and a.customer_id=l.customer_id
            where l.enabled and l.message_replies_enabled and a.status<>'archived' ''').fetchall()
        if len(links) != 1:
            raise RuntimeError('Exactly one enabled test connection is required')
        return links[0]['id']



def test_voice_connection():
    with connection() as db:
        rows = db.execute("""select l.id::text,l.agent_id::text,l.customer_id::text
            from portal_test_config t join portal_whatsapp_links l on l.id=t.connection_id
            join portal_agents a on a.id=l.agent_id and a.customer_id=l.customer_id
            where l.enabled and l.voice_enabled and a.status<>'archived'""").fetchall()
    return rows[0] if len(rows) == 1 else None


class TestCalls(Calls):
    async def inbound_context(self, call_id, phone):
        link = await asyncio.to_thread(test_voice_connection)
        phone = re.sub(r'\D', '', str(phone))
        if not link or not re.fullmatch(r'\d{10,15}', phone) or (self.allowed is not None and phone not in self.allowed):
            raise HTTPException(503, 'Test voice connection unavailable')
        await asyncio.to_thread(ensure_voice_chat, link['id'], phone)
        return CallContext(call_id, '+' + phone, link['agent_id'], link['customer_id'],
                           connection_id=link['id'], cloud=True)

    async def run(self, call):
        token = test_reply_recipient.set(call.context.caller_phone.lstrip('+'))
        try:
            await super().run(call)
        finally:
            test_reply_recipient.reset(token)


def ensure_voice_chat(connection_id, phone):
    with connection() as db:
        db.execute("""insert into portal_test_chat_state(connection_id,contact_phone)
            values(%s,%s) on conflict(connection_id,contact_phone) do nothing""", (connection_id, phone))

def initialize_test_chat_state(phones):
    with connection() as db:
        db.execute('''create table if not exists portal_test_chat_state (
            connection_id uuid not null,
            contact_phone text not null,
            session_started_at timestamptz not null default now(),
            manual boolean not null default false,
            updated_at timestamptz not null default now(),
            last_reset_at timestamptz,
            primary key (connection_id, contact_phone)
        )''')
        db.execute('''alter table portal_test_events
            add column if not exists payload jsonb,
            add column if not exists created_at timestamptz not null default now(),
            add column if not exists available_at timestamptz not null default now(),
            add column if not exists attempts integer not null default 0''')
    connection_id = configured_test_connection()
    with connection() as db:
        if phones is not None:
            for phone in sorted(phones):
                db.execute('''insert into portal_test_chat_state(connection_id,contact_phone)
                    values(%s,%s) on conflict(connection_id,contact_phone) do nothing''', (connection_id, phone))
        return connection_id


def test_chat_state(connection_id, phone):
    with connection() as db:
        row = db.execute('''select manual from portal_test_chat_state
            where connection_id=%s and contact_phone=%s''', (connection_id, phone)).fetchone()
    return True if not row else bool(row['manual'])


def reset_test_chat(connection_id, phone):
    with connection() as db:
        row = db.execute('''insert into portal_test_chat_state(connection_id,contact_phone,session_started_at,manual,updated_at)
            values(%s,%s,now(),false,now())
            on conflict(connection_id,contact_phone) do update set
                session_started_at=now(),manual=false,updated_at=now(),last_reset_at=now()
            where portal_test_chat_state.last_reset_at is null
                or portal_test_chat_state.last_reset_at < now()-interval '2 seconds'
            returning session_started_at''', (connection_id, phone)).fetchone()
    return row['session_started_at'].isoformat() if row else None


def resume_test_chat(connection_id, phone):
    with connection() as db:
        row = db.execute('''update portal_test_chat_state set manual=false,updated_at=now()
            where connection_id=%s and contact_phone=%s returning session_started_at''', (connection_id, phone)).fetchone()
    return row['session_started_at'].isoformat() if row else None


def set_test_chat_manual(connection_id, phone, manual):
    with connection() as db:
        db.execute('''insert into portal_test_chat_state(connection_id,contact_phone,manual,updated_at)
            values(%s,%s,%s,now())
            on conflict(connection_id,contact_phone) do update set manual=excluded.manual,updated_at=now()''',
            (connection_id, phone, manual))


def mark_interrupted():
    with connection() as db:
        db.execute("update portal_test_events set status='interrupted',payload=null where status='processing'")


@asynccontextmanager
async def lifespan(app):
    app.state.allowed = settings()
    await asyncio.to_thread(check_marker)
    await asyncio.to_thread(initialize_test_chat_state, app.state.allowed)
    await asyncio.to_thread(mark_interrupted)
    app.state.bridge = create_bridge_app()
    app.state.locks = {}
    app.state.wake = asyncio.Event()
    app.state.calls = TestCalls()
    app.state.calls.allowed = app.state.allowed
    app.state.voice_ready = False

    async def warmup():
        try:
            await prewarm()
            app.state.voice_ready = True
        except Exception:
            logger.exception('Test voice warmup failed')

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
        app.state.calls.client = WhatsAppClient(
            whatsapp_token=os.environ.get('WHATSAPP_ACCESS_TOKEN') or os.environ['WHATSAPP_TOKEN'],
            phone_number_id=os.environ['PHONE_NUMBER_ID'], session=session)
        async with app.state.bridge.router.lifespan_context(app.state.bridge):
            worker = asyncio.create_task(process_queue(app))
            startup = asyncio.create_task(warmup())
            try:
                yield
            finally:
                worker.cancel()
                startup.cancel()
                await asyncio.gather(worker, startup, return_exceptions=True)
                await app.state.calls.close()


app = FastAPI(lifespan=lifespan)


@app.post('/test/reset-session')
async def reset_session(request: Request):
    expected = 'Bearer ' + os.environ['LINKED_BRIDGE_SECRET']
    if not hmac.compare_digest(request.headers.get('authorization', ''), expected):
        raise HTTPException(401)
    await asyncio.to_thread(check_marker)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 512:
            raise HTTPException(413, 'Request too large')
        body.extend(chunk)
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError):
        raise HTTPException(400, 'Invalid request') from None
    phone = data.get('phone') if isinstance(data, dict) else None
    if not isinstance(phone, str) or not re.fullmatch(r'\d{10,15}', phone) or (request.app.state.allowed is not None and phone not in request.app.state.allowed):
        raise HTTPException(403, 'Sender is not allowlisted')
    lock = request.app.state.locks.setdefault(phone, asyncio.Lock())
    async with lock:
        connection_id = await asyncio.to_thread(configured_test_connection)
        started_at = await asyncio.to_thread(reset_test_chat, connection_id, phone)
        if not started_at:
            raise HTTPException(429, 'Reset rate limit exceeded')
        if await asyncio.to_thread(test_chat_state, connection_id, phone):
            raise HTTPException(500, 'Test chat reset did not clear Manual state')
    return {'ok': True, 'manual': False, 'session_started_at': started_at}


@app.post('/test/resume-session')
async def resume_session(request: Request):
    expected = 'Bearer ' + os.environ['LINKED_BRIDGE_SECRET']
    if not hmac.compare_digest(request.headers.get('authorization', ''), expected):
        raise HTTPException(401)
    await asyncio.to_thread(check_marker)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 512:
            raise HTTPException(413, 'Request too large')
        body.extend(chunk)
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError):
        raise HTTPException(400, 'Invalid request') from None
    phone = data.get('phone') if isinstance(data, dict) else None
    if not isinstance(phone, str) or not re.fullmatch(r'\d{10,15}', phone) or (request.app.state.allowed is not None and phone not in request.app.state.allowed):
        raise HTTPException(403, 'Sender is not allowlisted')
    lock = request.app.state.locks.setdefault(phone, asyncio.Lock())
    async with lock:
        connection_id = await asyncio.to_thread(configured_test_connection)
        started_at = await asyncio.to_thread(resume_test_chat, connection_id, phone)
        if not started_at:
            raise HTTPException(403, 'Test chat state is unavailable')
        if await asyncio.to_thread(test_chat_state, connection_id, phone):
            raise HTTPException(500, 'Test chat resume did not clear Manual state')
    return {'ok': True, 'manual': False, 'session_started_at': started_at}


@app.get('/webhook')
async def verify(request: Request):
    if request.query_params.get('hub.mode') != 'subscribe' or not hmac.compare_digest(request.query_params.get('hub.verify_token', ''), os.environ['VERIFY_TOKEN']):
        raise HTTPException(403)
    return Response(request.query_params.get('hub.challenge', ''), media_type='text/plain')


async def media_bytes(media_id):
    if not re.fullmatch(r'\d+', media_id):
        raise ValueError('Invalid media ID')
    token = os.environ.get('WHATSAPP_ACCESS_TOKEN') or os.environ['WHATSAPP_TOKEN']
    headers = {'Authorization': 'Bearer ' + token}
    async with httpx.AsyncClient(timeout=15) as client:
        info = await client.get(f'https://graph.facebook.com/{GRAPH_API_VERSION}/{media_id}', headers=headers)
        info.raise_for_status()
        url = info.json()['url']
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.hostname not in ('lookaside.fbsbx.com', 'graph.facebook.com'):
            raise ValueError('Invalid media URL')
        async with client.stream('GET', url, headers=headers) as response:
            response.raise_for_status()
            chunks = bytearray()
            async for chunk in response.aiter_bytes():
                chunks.extend(chunk)
                if len(chunks) > 5_000_000:
                    raise ValueError('Media too large')
            return bytes(chunks)


def queue_message(phone, message_id, text, media_id, provider_time):
    with connection() as db:
        marker = db.execute('select token from portal_test_environment limit 1').fetchone()
        if not marker or not hmac.compare_digest(marker['token'], os.environ['CLOUD_TEST_ENV_TOKEN']):
            raise RuntimeError('Cloud test database marker is missing or invalid')
        links = db.execute('''select l.id::text,l.customer_id::text,l.agent_id::text from portal_test_config t
            join portal_whatsapp_links l on l.id=t.connection_id
            join portal_agents a on a.id=l.agent_id and a.customer_id=l.customer_id
            where l.enabled and l.message_replies_enabled and a.status<>'archived' ''').fetchall()
        if len(links) != 1:
            raise RuntimeError('Exactly one enabled test connection is required')
        link = links[0]
        db.execute('''insert into portal_test_chat_state(connection_id,contact_phone)
            values(%s,%s) on conflict(connection_id,contact_phone) do nothing''', (link['id'], phone))
        payload = {'phone': phone, 'text': text, 'media_id': media_id, 'provider_time': provider_time, 'link': link}
        db.execute('''insert into portal_test_events(provider_message_id,status,payload)
            values(%s,'queued',%s) on conflict(provider_message_id) do update set
            status='queued',payload=excluded.payload,available_at=now()
            where portal_test_events.status='retryable' ''', (message_id, Jsonb(payload)))


def claim_message():
    with connection() as db:
        event = db.execute('''update portal_test_events set status='processing',attempts=attempts+1
            where provider_message_id=(select provider_message_id from portal_test_events
                where status='queued' and available_at<=now() order by created_at
                for update skip locked limit 1)
            returning provider_message_id,payload,attempts,created_at''').fetchone()
        if event:
            payload = event['payload']
            link = payload['link']
            db.execute('''insert into portal_messages(customer_id,agent_id,connection_id,contact_phone,direction,body,status,source,provider_message_id,created_at)
                values(%s,%s,%s,%s,'inbound',%s,'received','cloud_api',%s,%s) on conflict do nothing''',
                (link['customer_id'], link['agent_id'], link['id'], payload['phone'], payload['text'], event['provider_message_id'], event['created_at']))
        return event


def finish_message(message_id, status):
    with connection() as db:
        db.execute('''update portal_test_events set status=%s,
            payload=case when %s='queued' then payload else null end,
            available_at=now()+interval '2 seconds' where provider_message_id=%s''',
            (status, status, message_id))


async def process_message(app, event):
    payload = event['payload']
    message_id = event['provider_message_id']
    phone, text, link = payload['phone'], payload['text'], payload['link']
    delivery_state = {'attempted': False}
    bridge_started = False
    try:
        if await asyncio.to_thread(configured_test_connection) != link['id'] or (app.state.allowed is not None and phone not in app.state.allowed):
            await asyncio.to_thread(finish_message, message_id, 'interrupted')
            return
        lock = app.state.locks.setdefault(phone, asyncio.Lock())
        async with lock:
            image = await media_bytes(payload['media_id']) if payload['media_id'] else b''
            manual_cancel_only = await asyncio.to_thread(test_chat_state, link['id'], phone)
            if manual_cancel_only and image:
                await asyncio.to_thread(finish_message, message_id, 'completed')
                return
            recipient_token = test_reply_recipient.set(phone)
            delivery_token = test_delivery_state.set(delivery_state)
            try:
                request = {'connection': link['id'], 'peer': phone, 'recipient': phone + '@s.whatsapp.net', 'sender_phone': phone,
                    'message_id': message_id, 'text': text, 'image_attached': str(bool(image)).lower(), 'audio_attached': 'false',
                    'manual_cancel_only': manual_cancel_only}
                if image:
                    request['image'] = base64.b64encode(image).decode()
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.state.bridge), base_url='http://test') as client:
                    bridge_started = True
                    response = await client.post('/message', json=request, headers={'Authorization': 'Bearer ' + os.environ['LINKED_BRIDGE_SECRET']}, timeout=150)
                    response.raise_for_status()
                result = response.json()
                if result.get('manual_handover'):
                    await asyncio.to_thread(set_test_chat_manual, link['id'], phone, True)
                reply = result.get('reply', '').strip()
                if reply:
                    sent = await whatsapp_api.send_text_message(phone, reply)
                    if not sent:
                        raise RuntimeError('Test reply could not be sent')
                    await DatabaseTools().record_message(link['customer_id'], link['agent_id'], link['id'], phone, reply, 'sent', sent, message_id, source='cloud_api')
                await asyncio.to_thread(finish_message, message_id, 'completed')
                provider_time = payload.get('provider_time')
                logger.info('Test reply completed: queue %.1fs, provider age %s', time.time() - event['created_at'].timestamp(),
                    f'{time.time() - provider_time:.1f}s' if provider_time else 'unknown')
            finally:
                test_delivery_state.reset(delivery_token)
                test_reply_recipient.reset(recipient_token)
    except Exception:
        status = 'ambiguous' if bridge_started or delivery_state['attempted'] else 'queued' if event['attempts'] < 3 else 'interrupted'
        logger.exception('Test message failed with status %s', status)
        await asyncio.to_thread(finish_message, message_id, status)


async def process_queue(app):
    while True:
        app.state.wake.clear()
        try:
            event = await asyncio.to_thread(claim_message)
            if event:
                await process_message(app, event)
                continue
        except (psycopg.Error, OSError, RuntimeError):
            logger.exception('Test queue unavailable')
        try:
            await asyncio.wait_for(app.state.wake.wait(), timeout=1)
        except TimeoutError:
            pass


@app.post('/webhook')
async def webhook(request: Request):
    body = await request.body()
    signature = 'sha256=' + hmac.new(os.environ['WHATSAPP_APP_SECRET'].encode(), body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, request.headers.get('x-hub-signature-256', '')):
        raise HTTPException(403)
    data = json.loads(body)
    if data.get('object') != 'whatsapp_business_account':
        raise HTTPException(400)
    for entry in data.get('entry', []):
        for change in entry.get('changes', []):
            value = change.get('value', {})
            if value.get('metadata', {}).get('phone_number_id') != os.environ['PHONE_NUMBER_ID']:
                continue
            if value.get('calls'):
                if not request.app.state.voice_ready:
                    raise HTTPException(503, 'Test voice is warming up')
                if not await asyncio.to_thread(test_voice_connection):
                    continue
                request.app.state.calls.spawn(request.app.state.calls.handle_change(value))
            for message in value.get('messages', []):
                phone, message_id = message.get('from', ''), message.get('id', '')
                if not re.fullmatch(r'\d{10,15}', phone) or (request.app.state.allowed is not None and phone not in request.app.state.allowed) or not isinstance(message_id, str) or not message_id or len(message_id) > 128:
                    continue
                kind = message.get('type')
                if kind not in ('text', 'image'):
                    continue
                text = ((message.get('text') or {}).get('body') or '') if kind == 'text' else ((message.get('image') or {}).get('caption') or '[Photo attached]')
                if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                    continue
                media_id = str((message.get('image') or {}).get('id', '')) if kind == 'image' else ''
                if kind == 'image' and not re.fullmatch(r'\d+', media_id):
                    continue
                timestamp = str(message.get('timestamp', ''))
                await asyncio.to_thread(queue_message, phone, message_id, text, media_id, int(timestamp) if timestamp.isdigit() else None)
                request.app.state.wake.set()
    return Response('EVENT_RECEIVED')


@app.get('/voice-ready')
async def voice_ready():
    return {'ready': app.state.voice_ready and bool(await asyncio.to_thread(test_voice_connection))}
