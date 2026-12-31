import asyncio
import io
import logging
import os
import re
import wave
from pathlib import Path

import httpx
import phonenumbers
from google import genai
from google.genai import errors as genai_errors
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    FunctionCallResultProperties,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.google.gemini_live.llm import (
    GeminiLiveLLMService,
    GeminiVADParams,
)
from pipecat.services.google.tts import GeminiTTSService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app.config import (
    DEFAULT_VOICE,
    GEMINI_LIVE_MODEL,
    INPUT_SAMPLE_RATE,
    LANGUAGE_CODE,
    OUTPUT_SAMPLE_RATE,
    RECORDING_SAMPLE_RATE,
)
from app.prompts import (
    opening_greeting,
    system_prompt,
)
from app.store import call_state
from app.tools import VOICE_TOOLS, DatabaseTools, valid_order_phone

greeting_audio = {}
prewarm_usage = None
tts_exhausted = False


def greeting_key(text):
    return re.sub(r"[^\w]+", "", text.casefold())


def agent_settings(agent_config, lead_discovery=False):
    return GeminiLiveLLMService.Settings(
        model=GEMINI_LIVE_MODEL,
        voice=agent_config.get("voice", DEFAULT_VOICE),
        language=LANGUAGE_CODE,
        system_instruction=system_prompt(agent_config, lead_discovery),
        vad=GeminiVADParams(disabled=False, silence_duration_ms=600),
    )


class CallGeminiService(GeminiLiveLLMService):
    def __init__(self, context, state=call_state, replicated=False, **kwargs):
        super().__init__(**kwargs)
        self.call_context, self.call_state = context, state
        self.first_speech = asyncio.Event()
        self.replicated = replicated
        self.speaking = False
        self.interrupted = False

    async def process_frame(self, frame, direction):
        if self.replicated and isinstance(frame, BotStartedSpeakingFrame):
            self.speaking, self.interrupted = True, False
        elif self.replicated and isinstance(frame, BotStoppedSpeakingFrame):
            self.speaking, self.interrupted = False, False
        await super().process_frame(frame, direction)

    async def _handle_msg_input_transcription(self, message):
        if message.server_content and message.server_content.input_transcription and message.server_content.input_transcription.text:
            self.first_speech.set()
            if self.replicated and self.speaking and not self.interrupted:
                self.interrupted = True
                await self._handle_interruption()
                await self.broadcast_interruption()
        await super()._handle_msg_input_transcription(message)

    async def _handle_msg_usage_metadata(self, message):
        if message.usage_metadata:
            usage = message.usage_metadata.model_dump(mode="json", exclude_none=True)
            self.call_state.emit(
                self.call_context.call_id,
                "gemini_live.usage",
                {"model": GEMINI_LIVE_MODEL, "total_tokens": usage.get("total_token_count"), "usage": usage},
            )
            self.call_state.persist(self.call_context.call_id)
        await super()._handle_msg_usage_metadata(message)


class LiveSpeechFilter(FrameProcessor):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not tts_exhausted and direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, (TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame, TTSTextFrame)
        ):
            return
        await self.push_frame(frame, direction)


class RecordingDisclosureProcessor(FrameProcessor):
    def __init__(self):
        super().__init__()
        path = Path(__file__).with_name("assets") / "recording-disclosure.wav"
        with wave.open(str(path), "rb") as disclosure:
            self.audio = disclosure.readframes(disclosure.getnframes())
            self.sample_rate = disclosure.getframerate()
            self.channels = disclosure.getnchannels()
            if disclosure.getsampwidth() != 2:
                raise ValueError("Recording disclosure must use 16-bit PCM")
        self.played = False

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, OutputAudioRawFrame) and not self.played:
            self.played = True
            await self.push_frame(OutputAudioRawFrame(self.audio, self.sample_rate, self.channels))
        await self.push_frame(frame, direction)


class NishadiTTSService(GeminiTTSService):
    def __init__(self, call_id, **kwargs):
        super().__init__(**kwargs)
        self.call_id = call_id

    async def run_tts(self, text, context_id):
        global prewarm_usage, tts_exhausted
        if tts_exhausted:
            return
        audio = greeting_audio.get(greeting_key(text))
        if audio:
            usage = prewarm_usage
            call_state.emit(self.call_id, "gemini_tts.usage", {
                "model": self._settings.model,
                "usage": usage,
                "total_tokens": usage.get("total_token_count") if usage else 0,
                "audio_seconds": len(audio) / (OUTPUT_SAMPLE_RATE * 2),
                "request_count": 1 if usage else 0,
                "cached_audio": True,
            })
            prewarm_usage = None
            yield TTSAudioRawFrame(audio, OUTPUT_SAMPLE_RATE, 1, context_id=context_id)
            return
        try:
            self.last_usage = None
            audio_seconds = 0.0
            async for frame in super().run_tts(text, context_id):
                if isinstance(frame, ErrorFrame):
                    tts_exhausted = True
                    call_state.emit(self.call_id, "gemini_tts.error", {
                        "model": self._settings.model,
                        "error": frame.error[:240],
                        "fallback": GEMINI_LIVE_MODEL,
                    })
                    return
                if isinstance(frame, TTSAudioRawFrame):
                    audio_seconds += len(frame.audio) / (frame.sample_rate * 2 * frame.num_channels)
                yield frame
        except (genai_errors.APIError, ValueError, RuntimeError, TimeoutError, OSError) as error:
            tts_exhausted = True
            call_state.emit(self.call_id, "gemini_tts.error", {
                "model": self._settings.model,
                "error": type(error).__name__,
                "fallback": GEMINI_LIVE_MODEL,
            })
            return
        if audio_seconds or self.last_usage:
            usage = self.last_usage
            call_state.emit(self.call_id, "gemini_tts.usage", {
                "model": self._settings.model,
                "usage": usage,
                "total_tokens": usage.get("total_token_count") if usage else 0,
                "audio_seconds": audio_seconds,
                "request_count": 1,
            })

    async def _run_genai_tts(self, text, context_id):
        try:
            model = self._settings.model
            part_kwargs = {"text": text}
            if self._settings.prompt:
                part_kwargs["speech_metadata"] = genai.types.SpeechMetadata(style=self._settings.prompt)
            contents = [genai.types.Content(role="user", parts=[genai.types.Part(**part_kwargs)])]
            config = genai.types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=genai.types.SpeechConfig(
                    voice_config=genai.types.VoiceConfig(voice=self._settings.voice),
                ),
            )
            await self.start_tts_usage_metrics(text)
            response = await self._client.aio.models.generate_content_stream(
                model=model, contents=contents, config=config,
            )
            self.last_usage = None

            async def audio_chunks():
                first_chunk = True
                buffer = bytearray()
                async for chunk in response:
                    if chunk.usage_metadata:
                        self.last_usage = chunk.usage_metadata.model_dump(mode="json", exclude_none=True)
                    parts = chunk.candidates[0].content.parts if chunk.candidates and chunk.candidates[0].content else []
                    for part in parts:
                        if part.inline_data and part.inline_data.data:
                            if first_chunk:
                                await self.stop_ttfb_metrics()
                                first_chunk = False
                            buffer.extend(part.inline_data.data)
                            while len(buffer) >= self.chunk_size:
                                yield bytes(buffer[:self.chunk_size])
                                del buffer[:self.chunk_size]
                if buffer:
                    yield bytes(buffer)

            async for frame in self._stream_audio_frames_from_iterator(
                audio_chunks(), strip_wav_header=True, context_id=context_id,
            ):
                yield frame
        except (genai_errors.APIError, ValueError, RuntimeError, TimeoutError, OSError) as error:
            yield ErrorFrame(error=f"Gemini TTS failed: {type(error).__name__}")


async def prewarm_replicated_voice():
    global prewarm_usage, tts_exhausted
    voice = os.environ.get("SERENDIBAI_REPLICATED_VOICE")
    if not voice:
        return
    greeting = opening_greeting(await DatabaseTools().agent_config())
    if not greeting:
        return
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    try:
        result = await client.aio.models.generate_content(
            model=os.environ.get("REPLICATED_TTS_MODEL", "gemini-3.8-flash-lite-tts"),
            contents=greeting,
            config=genai.types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=genai.types.SpeechConfig(
                    voice_config=genai.types.VoiceConfig(voice=voice),
                ),
            ),
        )
        part = result.candidates[0].content.parts[0]
        audio = part.inline_data.data
        if audio.startswith(b"RIFF"):
            with wave.open(io.BytesIO(audio), "rb") as wav:
                audio = wav.readframes(wav.getnframes())
        greeting_audio[greeting_key(greeting)] = audio
        prewarm_usage = result.usage_metadata.model_dump(mode="json", exclude_none=True) if result.usage_metadata else None
        tts_exhausted = False
    except (genai_errors.APIError, ValueError, RuntimeError, TimeoutError, OSError) as error:
        tts_exhausted = True
        logging.getLogger(__name__).warning("Nishadi TTS unavailable; using Gemini Live: %s", type(error).__name__)
    finally:
        await client.aio.aclose()


async def prewarm():
    await prewarm_replicated_voice()
    async with genai.Client(api_key=os.environ["GEMINI_API_KEY"]).aio.live.connect(
        model=GEMINI_LIVE_MODEL,
        config={
            "response_modalities": ["AUDIO"],
            "speech_config": {
                "voice_config": {"prebuilt_voice_config": {"voice_name": DEFAULT_VOICE}}
            },
        },
    ):
        pass


def build_pipeline(transport, config, context, state=call_state):
    enabled = [tool for tool in VOICE_TOOLS if tool.name in config.get("enabled_tools", [])]
    methods = [item["name"] for item in (config.get("payment_methods") or []) if isinstance(item, dict) and item.get("name")]
    enabled = [
        FunctionSchema(tool.name, tool.description, {
            **tool.properties,
            "payment_method": {"type": "string", "description": "Use the exact configured payment method selected by the customer.", **({"enum": methods} if methods else {})},
        }, tool.required, tool.handler) if tool.name == "create_order" else tool
        for tool in enabled
    ]
    serendib_agent = config.get("company_name", "").strip().casefold() == "serendibai.lk"
    direct = (os.environ.get("SERENDIB_INBOUND") == "1" or serendib_agent) and not context.outbound
    voice = os.environ.get("SERENDIBAI_REPLICATED_VOICE") if direct and serendib_agent else None
    if direct and tts_exhausted:
        voice = None
    instant = bool(voice) and direct
    llm_config = {**config, "replicated_voice": bool(voice)}
    if "create_order" in config.get("enabled_tools", []):
        llm_config["order_caller_number"] = valid_order_phone(context.caller_phone)
    if serendib_agent and not context.outbound:
        try:
            number = phonenumbers.parse("+" + config.get("caller_number", ""), None)
            if phonenumbers.is_valid_number(number):
                llm_config["caller_number"] = phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)
            else:
                llm_config["caller_number"] = ""
        except phonenumbers.NumberParseException:
            llm_config["caller_number"] = ""
    llm = CallGeminiService(
        context,
        state,
        api_key=os.environ["GEMINI_API_KEY"],
        settings=agent_settings(llm_config, serendib_agent and not context.outbound),
        replicated=bool(voice),
        tools=ToolsSchema(standard_tools=enabled),
        inference_on_context_initialization=not context.outbound and not instant,
    )
    llm.replicated = bool(voice)
    llm.instant_greeting = instant
    history = LLMContext(messages=[] if instant else [{"role": "user", "content": "Start the call now."}])
    user, assistant = LLMContextAggregatorPair(
        history, realtime_service_mode=True,
        user_params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
    )
    recording = AudioBufferProcessor(sample_rate=RECORDING_SAMPLE_RATE, num_channels=2)
    processors = [transport.input(), user, llm]
    if voice:
        processors.extend([
            LiveSpeechFilter(),
            NishadiTTSService(
                context.call_id,
                api_key=os.environ["GEMINI_API_KEY"],
                settings=GeminiTTSService.Settings(
                    model=os.environ.get("REPLICATED_TTS_MODEL", "gemini-3.8-flash-lite-tts"), voice=voice, language=None
                ),
            ),
        ])
    if config.get("company_name", "").casefold().startswith("isavra"):
        processors.append(RecordingDisclosureProcessor())
    processors.extend([transport.output(), recording, assistant])
    worker = PipelineWorker(
        Pipeline(processors),
        params=PipelineParams(
            audio_in_sample_rate=INPUT_SAMPLE_RATE,
            audio_out_sample_rate=OUTPUT_SAMPLE_RATE,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        enable_rtvi=False,
        idle_timeout_secs=None,
    )
    manual_handover = {"pending": False}

    async def execute(params):
        state.emit(context.call_id, "tool.call", {"name": params.function_name, "arguments": params.arguments})
        async def waiting_update():
            await asyncio.sleep(5)
            await params.result_callback(
                {"status": "Still working. Briefly tell the caller in their language that this is taking longer and ask them to wait. Do not invent a result."},
                properties=FunctionCallResultProperties(is_final=False, run_llm=True),
            )

        pending = asyncio.create_task(waiting_update()) if params.function_name in ("search_products", "search_knowledge", "send_product_image", "send_knowledge_image", "send_whatsapp_message") else None
        try:
            result = await DatabaseTools().execute(params.function_name, params.arguments, context)
        finally:
            if pending:
                pending.cancel()
        if params.function_name == "create_order" and result.get("ok") and result.get("order", {}).pop("created", False):
            manual_handover["pending"] = bool(context.connection_id and context.peer_jid)
            async def notify_order():
                try:
                    async with httpx.AsyncClient(timeout=30) as client:
                        response = await client.post(
                            "https://portal.serendibai.lk/api/order-notification",
                            headers={"Authorization": f"Bearer {os.environ.get('LINKED_BRIDGE_SECRET', '')}"},
                            json={"order_id": result["order"]["id"]},
                        )
                        response.raise_for_status()
                except httpx.HTTPError:
                    logging.getLogger(__name__).exception("Order notification failed")
            task = asyncio.create_task(notify_order())
            state.archive_tasks.add(task)
            task.add_done_callback(state.archive_tasks.discard)
        if params.function_name == "book_appointment" and result.get("ok"):
            async def notify_appointment():
                try:
                    async with httpx.AsyncClient(timeout=30) as client:
                        response = await client.post(
                            "https://portal.serendibai.lk/api/appointment-notification",
                            headers={"Authorization": f"Bearer {os.environ.get('LINKED_BRIDGE_SECRET', '')}"},
                            json={"appointment_id": result["appointment"]["id"]},
                        )
                        response.raise_for_status()
                except httpx.HTTPError:
                    logging.getLogger(__name__).exception("Appointment notification failed")
            task = asyncio.create_task(notify_appointment())
            state.archive_tasks.add(task)
            task.add_done_callback(state.archive_tasks.discard)
        event_result = {"ok": result.get("ok"), "count": len(result.get("messages", []))} if params.function_name == "read_whatsapp_chat" else result
        state.emit(context.call_id, "tool.result", {"name": params.function_name, "result": event_result})
        state.persist(context.call_id)
        await params.result_callback(result)
        if params.function_name == "end_call":
            if manual_handover["pending"]:
                try:
                    async with httpx.AsyncClient(timeout=8) as client:
                        labeled = await client.post(
                            "http://127.0.0.1:8099/mark-manual",
                            headers={"Authorization": f"Bearer {os.environ.get('LINKED_BRIDGE_SECRET', '')}"},
                            json={"connection": context.connection_id, "peer": context.peer_jid},
                        )
                        labeled.raise_for_status()
                except httpx.HTTPError:
                    logging.getLogger(__name__).exception("Could not hand the order chat to Manual after the call goodbye")
            await worker.stop_when_done()

    for tool in enabled:
        llm.register_function(tool.name, execute, cancel_on_interruption=False)

    @user.event_handler("on_user_turn_message_added")
    async def caller_turn(aggregator, message):
        state.transcript(context.call_id, "caller", message.content or "")

    @assistant.event_handler("on_assistant_turn_stopped")
    async def agent_turn(aggregator, message):
        state.transcript(context.call_id, "assistant", message.content or "")

    @worker.event_handler("on_pipeline_error")
    async def failed(worker, frame):
        state.emit(context.call_id, "pipeline.error", {"error": "Voice processing failed", "fatal": frame.fatal})

    @recording.event_handler("on_audio_data")
    async def archive(processor, audio, sample_rate, channels):
        state.archive(context.call_id, audio)

    return worker, recording, llm


async def run_agent(connection, context, ready, state=call_state, config=None, transport=None):
    tools = DatabaseTools()
    if config:
        history = await tools.voice_chat_history(context)
    else:
        config, history = await asyncio.gather(tools.agent_config(context), tools.voice_chat_history(context))
    config = {**config, "chat_history": history}
    transport = transport or SmallWebRTCTransport(
        connection,
        TransportParams(
            audio_in_enabled=True, audio_out_enabled=True, audio_out_10ms_chunks=2
        ),
    )
    worker, recording, llm = build_pipeline(transport, config, context, state)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    greeting_task = None

    async def begin_outbound():
        try:
            await asyncio.wait_for(llm.first_speech.wait(), 5)
        except TimeoutError:
            pass
        await worker.queue_frames([LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Start the call now."}], run_llm=True)])

    @transport.event_handler("on_client_connected")
    async def connected(transport, client):
        nonlocal greeting_task
        await ready.wait()
        state.active(context.call_id)
        await recording.start_recording()
        if context.outbound:
            greeting_task = asyncio.create_task(begin_outbound())
        elif llm.instant_greeting:
            await worker.queue_frames([LLMRunFrame(), TTSSpeakFrame(opening_greeting(config))])
        else:
            await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def disconnected(transport, client):
        await worker.cancel()

    try:
        await runner.run()
    finally:
        if greeting_task:
            greeting_task.cancel()
        await recording.stop_recording()
        state.end_call(context.call_id)
