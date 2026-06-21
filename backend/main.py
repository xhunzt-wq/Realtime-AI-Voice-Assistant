import asyncio
import base64
import os
import subprocess
import tempfile
import time
import uuid
import wave
from pathlib import Path

import dashscope
from dashscope.audio.qwen_omni import MultiModality, OmniRealtimeCallback, OmniRealtimeConversation
from dashscope.audio.qwen_omni.omni_realtime import TranscriptionParams
from dashscope.audio.tts_v2 import AudioFormat, ResultCallback, SpeechSynthesizer
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import OpenAI
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "generated_audio"
AUDIO_DIR.mkdir(exist_ok=True)

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_COMPAT_BASE_URL = os.getenv(
    "DASHSCOPE_COMPAT_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")
ASR_MODEL = os.getenv("ASR_MODEL", "qwen3-asr-flash-realtime")
TTS_MODEL = os.getenv("TTS_MODEL", "cosyvoice-v3-flash")
TTS_VOICE = os.getenv("TTS_VOICE", "longanyang")

if DASHSCOPE_API_KEY:
    dashscope.api_key = DASHSCOPE_API_KEY

dashscope.base_websocket_api_url = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"

app = FastAPI(title="Qwen ASR + LLM + CosyVoice Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatResponse(BaseModel):
    user_text: str
    answer_text: str
    audio_url: str


class ASRCallback(OmniRealtimeCallback):
    def __init__(self):
        self.final_texts: list[str] = []
        self.partial_text = ""
        self.error: str | None = None

    def on_open(self):
        pass

    def on_close(self, close_status_code, close_msg):
        pass

    def on_event(self, response):
        event_type = response.get("type")
        if event_type == "conversation.item.input_audio_transcription.text":
            self.partial_text = response.get("stash", "")
        elif event_type == "conversation.item.input_audio_transcription.completed":
            self.final_texts.append(response.get("transcript", ""))
        elif event_type == "error":
            self.error = str(response)


class RealtimeASRSession:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.callback = ASRCallback()
        self.conversation = OmniRealtimeConversation(
            model=ASR_MODEL,
            url="wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
            api_key=DASHSCOPE_API_KEY,
            callback=self.callback,
        )

    def start(self):
        self.conversation.connect()
        self.conversation.update_session(
            output_modalities=[MultiModality.TEXT],
            enable_turn_detection=False,
            enable_input_audio_transcription=True,
            transcription_params=TranscriptionParams(
                language="zh",
                sample_rate=self.sample_rate,
                input_audio_format="pcm",
            ),
        )
        time.sleep(0.2)

    def append_pcm(self, pcm_bytes: bytes):
        self.conversation.append_audio(base64.b64encode(pcm_bytes).decode("utf-8"))

    def finish(self) -> str:
        self.conversation.commit()
        self.conversation.end_session(timeout=30)
        if self.callback.error:
            raise RuntimeError(self.callback.error)
        return "".join(self.callback.final_texts).strip()


def ensure_api_key():
    if not DASHSCOPE_API_KEY:
        raise HTTPException(status_code=500, detail="请先设置 DASHSCOPE_API_KEY 环境变量")


def convert_to_pcm_16k(input_bytes: bytes, suffix: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_path = Path(tmp_dir) / f"input{suffix}"
        output_path = Path(tmp_dir) / "output.wav"
        input_path.write_bytes(input_bytes)
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr or "ffmpeg 音频转换失败")
        with wave.open(str(output_path), "rb") as wav_file:
            return wav_file.readframes(wav_file.getnframes())


def recognize_pcm(pcm_bytes: bytes, sample_rate: int = 16000) -> str:
    callback = ASRCallback()
    conversation = OmniRealtimeConversation(
        model=ASR_MODEL,
        url="wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
        api_key=DASHSCOPE_API_KEY,
        callback=callback,
    )
    conversation.connect()
    conversation.update_session(
        output_modalities=[MultiModality.TEXT],
        enable_turn_detection=False,
        enable_input_audio_transcription=True,
        transcription_params=TranscriptionParams(
            language="zh",
            sample_rate=sample_rate,
            input_audio_format="pcm",
        ),
    )
    time.sleep(0.2)
    chunk_size = sample_rate * 2 // 5
    for offset in range(0, len(pcm_bytes), chunk_size):
        chunk = pcm_bytes[offset : offset + chunk_size]
        conversation.append_audio(base64.b64encode(chunk).decode("utf-8"))
        time.sleep(0.2)
    conversation.commit()
    conversation.end_session(timeout=30)
    if callback.error:
        raise RuntimeError(callback.error)
    return "".join(callback.final_texts).strip()


def ask_llm(user_text: str) -> str:
    client = OpenAI(api_key=DASHSCOPE_API_KEY, base_url=DASHSCOPE_COMPAT_BASE_URL)
    completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个简洁友好的中文语音助手，回答控制在两三句话内。"},
            {"role": "user", "content": user_text},
        ],
    )
    return completion.choices[0].message.content.strip()


def stream_llm(user_text: str, abort_event: asyncio.Event):
    client = OpenAI(api_key=DASHSCOPE_API_KEY, base_url=DASHSCOPE_COMPAT_BASE_URL)
    completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个简洁友好的中文语音助手，回答控制在两三句话内。"},
            {"role": "user", "content": user_text},
        ],
        stream=True,
    )
    for chunk in completion:
        if abort_event.is_set():
            break
        delta = chunk.choices[0].delta.content or ""
        if delta:
            yield delta


def next_stream_delta(stream):
    try:
        return next(stream)
    except StopIteration:
        return None


def normalize_user_text(text: str) -> str:
    return "".join(text.split())


class StreamingTTSCallback(ResultCallback):
    def __init__(self, loop: asyncio.AbstractEventLoop, on_audio, on_error):
        self.loop = loop
        self.on_audio = on_audio
        self.on_error = on_error

    def on_data(self, data: bytes):
        if data:
            asyncio.run_coroutine_threadsafe(self.on_audio(data), self.loop)

    def on_error(self, message: str):
        asyncio.run_coroutine_threadsafe(self.on_error(message), self.loop)


def is_sentence_boundary(text: str) -> bool:
    return text.endswith(("。", "！", "？", ".", "!", "?", "；", ";", "\n"))


def create_streaming_tts(loop: asyncio.AbstractEventLoop, on_audio, on_error) -> SpeechSynthesizer:
    return SpeechSynthesizer(
        model=TTS_MODEL,
        voice=TTS_VOICE,
        format=AudioFormat.MP3_22050HZ_MONO_256KBPS,
        callback=StreamingTTSCallback(loop, on_audio, on_error),
    )


def streaming_tts_call(synthesizer: SpeechSynthesizer, text: str):
    synthesizer.streaming_call(text)


def streaming_tts_complete(synthesizer: SpeechSynthesizer):
    synthesizer.streaming_complete()


def synthesize_mp3(text: str) -> Path:
    synthesizer = SpeechSynthesizer(
        model=TTS_MODEL,
        voice=TTS_VOICE,
        format=AudioFormat.MP3_22050HZ_MONO_256KBPS,
    )
    audio = synthesizer.call(text)
    output_path = AUDIO_DIR / f"{uuid.uuid4().hex}.mp3"
    output_path.write_bytes(audio)
    return output_path


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/voice-chat", response_model=ChatResponse)
async def voice_chat(audio: UploadFile = File(...)):
    ensure_api_key()
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="没有收到音频数据")

    suffix = Path(audio.filename or "record.webm").suffix or ".webm"
    try:
        pcm_bytes = await asyncio.to_thread(convert_to_pcm_16k, audio_bytes, suffix)
        user_text = await asyncio.to_thread(recognize_pcm, pcm_bytes, 16000)
        if not user_text:
            raise HTTPException(status_code=400, detail="未识别到有效语音")
        answer_text = await asyncio.to_thread(ask_llm, user_text)
        audio_path = await asyncio.to_thread(synthesize_mp3, answer_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ChatResponse(
        user_text=user_text,
        answer_text=answer_text,
        audio_url=f"/api/audio/{audio_path.name}",
    )


@app.get("/api/audio/{filename}")
async def get_audio(filename: str):
    audio_path = AUDIO_DIR / filename
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="音频文件不存在")
    return FileResponse(audio_path, media_type="audio/mpeg", filename=filename)


@app.websocket("/api/realtime-chat")
async def realtime_chat(websocket: WebSocket):
    await websocket.accept()
    if not DASHSCOPE_API_KEY:
        await websocket.send_json({"type": "error", "message": "请先设置 DASHSCOPE_API_KEY 环境变量"})
        await websocket.close()
        return

    asr_session: RealtimeASRSession | None = None
    generation_task: asyncio.Task | None = None
    abort_event = asyncio.Event()
    send_lock = asyncio.Lock()
    sample_rate = 16000
    segment_index = 0
    last_completed_user_text = ""

    async def safe_send_json(payload: dict):
        async with send_lock:
            await websocket.send_json(payload)

    async def start_segment():
        nonlocal asr_session, segment_index
        if asr_session is not None:
            return
        asr_session = RealtimeASRSession(sample_rate=sample_rate)
        await asyncio.to_thread(asr_session.start)
        segment_index += 1
        await safe_send_json({"type": "segment_started", "segment_index": segment_index})

    async def process_segment(session: RealtimeASRSession, current_index: int):
        nonlocal generation_task, last_completed_user_text
        try:
            await safe_send_json({"type": "status", "message": "正在识别当前语音片段..."})
            user_text = await asyncio.to_thread(session.finish)
            normalized_user_text = normalize_user_text(user_text)
            if not normalized_user_text:
                await safe_send_json({"type": "segment_empty", "segment_index": current_index})
                return
            if normalized_user_text == last_completed_user_text:
                await safe_send_json({"type": "segment_duplicate", "segment_index": current_index})
                return

            await safe_send_json({"type": "asr_result", "segment_index": current_index, "user_text": user_text})
            await safe_send_json({"type": "llm_start", "segment_index": current_index})
            loop = asyncio.get_running_loop()

            async def send_tts_audio(audio_bytes: bytes):
                if abort_event.is_set():
                    return
                await safe_send_json(
                    {
                        "type": "tts_audio",
                        "segment_index": current_index,
                        "format": "mp3",
                        "data": base64.b64encode(audio_bytes).decode("utf-8"),
                    }
                )

            async def send_tts_error(message: str):
                await safe_send_json({"type": "error", "message": message})

            await safe_send_json({"type": "tts_start", "segment_index": current_index, "format": "mp3"})
            tts_synthesizer = create_streaming_tts(loop, send_tts_audio, send_tts_error)
            answer_text = ""
            pending_tts_text = ""
            stream = stream_llm(user_text, abort_event)
            while not abort_event.is_set():
                delta = await asyncio.to_thread(next_stream_delta, stream)
                if delta is None:
                    break
                answer_text += delta
                pending_tts_text += delta
                await safe_send_json({"type": "llm_delta", "segment_index": current_index, "delta": delta})
                if len(pending_tts_text) >= 18 or is_sentence_boundary(pending_tts_text.strip()):
                    await asyncio.to_thread(streaming_tts_call, tts_synthesizer, pending_tts_text)
                    pending_tts_text = ""

            if abort_event.is_set():
                await safe_send_json({"type": "aborted", "segment_index": current_index})
                return

            if pending_tts_text:
                await asyncio.to_thread(streaming_tts_call, tts_synthesizer, pending_tts_text)
            await asyncio.to_thread(streaming_tts_complete, tts_synthesizer)

            if abort_event.is_set():
                await safe_send_json({"type": "aborted", "segment_index": current_index})
                return

            await safe_send_json({"type": "llm_result", "segment_index": current_index, "answer_text": answer_text})
            await safe_send_json(
                {
                    "type": "segment_done",
                    "segment_index": current_index,
                    "user_text": user_text,
                    "answer_text": answer_text,
                }
            )
            last_completed_user_text = normalized_user_text
        except Exception as exc:
            await safe_send_json({"type": "error", "message": str(exc)})
        finally:
            generation_task = None

    async def finish_segment():
        nonlocal asr_session, generation_task, abort_event
        if asr_session is None:
            return
        current_session = asr_session
        current_index = segment_index
        asr_session = None
        abort_event = asyncio.Event()
        generation_task = asyncio.create_task(process_segment(current_session, current_index))
        await start_segment()

    async def discard_segment():
        nonlocal asr_session
        asr_session = None

    async def abort_generation():
        nonlocal generation_task
        abort_event.set()
        if generation_task and not generation_task.done():
            generation_task.cancel()
            try:
                await generation_task
            except asyncio.CancelledError:
                pass
        generation_task = None
        await safe_send_json({"type": "aborted"})

    try:
        while True:
            message = await websocket.receive_json()
            message_type = message.get("type")

            if message_type == "start":
                sample_rate = int(message.get("sample_rate", 16000))
                await start_segment()

            elif message_type == "start_segment":
                await start_segment()

            elif message_type == "audio":
                if asr_session is None:
                    continue
                audio_b64 = message.get("data", "")
                if audio_b64:
                    pcm_bytes = base64.b64decode(audio_b64)
                    await asyncio.to_thread(asr_session.append_pcm, pcm_bytes)

            elif message_type == "segment_end":
                await finish_segment()

            elif message_type == "abort":
                await abort_generation()

            elif message_type == "stop":
                await discard_segment()
                if generation_task:
                    await generation_task
                await safe_send_json({"type": "stopped"})
                await websocket.close()
                return

            elif message_type == "cancel":
                asr_session = None
                await abort_generation()
                await safe_send_json({"type": "cancelled"})

    except WebSocketDisconnect:
        return
    except Exception as exc:
        await safe_send_json({"type": "error", "message": str(exc)})
