import asyncio
import io
import os
import re
from typing import Dict, List, Optional, Tuple

import httpx
import numpy as np
from app.core.config import VLLM_CONFIG
from pedalboard.io import (  # only used if process_audio=True (you said it's off)
    AudioFile,
)

# ------------------- Model/Server Config -------------------
VLLM_SERVERS = {name: cfg.vllm_server.base_url() for name, cfg in VLLM_CONFIG.items()}
MODEL_PATHS = {name: cfg.model_path for name, cfg in VLLM_CONFIG.items()}

# Audio Processing Toggle (kept for API compatibility; you said it's False)
AUDIO_PROCESSING = False


# ------------------- Helpers -------------------
def clean_whisper_output(raw_text: str) -> str:
    return " ".join(re.sub(r"<\|.*?\|>", "", (raw_text or "")).split())


def merge_transcripts(transcripts: List[str], overlap_words: int = 10) -> str:
    merged, prev_words = [], []
    for text in transcripts:
        words = text.split()
        if prev_words:
            k = min(overlap_words, len(words), len(prev_words))
            if k > 0 and words[:k] == prev_words[-k:]:
                words = words[k:]
        merged.append(" ".join(words))
        prev_words = words
    return "\n".join(merged)


def _iter_chunks(audio: np.ndarray, sr: int, chunk_sec: float, overlap_sec: float):
    if chunk_sec <= 0:
        yield audio
        return
    n = audio.shape[0]
    chunk_samples = int(chunk_sec * sr)
    overlap_samples = int(overlap_sec * sr)
    if chunk_samples <= 0:
        yield audio
        return
    start = 0
    while start < n:
        end = min(start + chunk_samples, n)
        yield audio[start:end]
        if end == n:
            break
        start = max(0, end - overlap_samples)


def _read_with_pedalboard(
    data: bytes, *, process_audio: bool, target_sr: Optional[int] = None
) -> Tuple[np.ndarray, int]:
    bio = io.BytesIO(data)
    with AudioFile(bio) as f:
        reader = f
        if process_audio and target_sr and target_sr > 0 and f.samplerate != target_sr:
            reader = f.resampled_to(target_sr)
        audio = reader.read(reader.frames)  # (channels, frames), float32 [-1,1]
        sr = int(reader.samplerate)
    if audio.ndim == 2:
        audio = audio[0]
    audio = audio.astype(np.float32, copy=False)
    return audio, sr


def _encode_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    out = io.BytesIO()
    out.name = "chunk.wav"
    if audio.ndim == 1:
        data = audio[np.newaxis, :]
        channels = 1
    else:
        data = audio
        channels = audio.shape[0]
    with AudioFile(out, "w", samplerate=sr, num_channels=channels, format="wav") as wf:
        wf.write(data.astype(np.float32, copy=False))
    out.seek(0)
    return out.getvalue()


# ------------------- Transcription Service (pure-async HTTP) -------------------
class TranscriptionService:
    """
    Client-only optimization to maximize GPU utilization on the server:
      - Pure async HTTP with httpx.AsyncClient (no threadpool, no SDK blocking calls)
      - Large HTTP/2 connection pool for true parallelism and low head-of-line blocking
    """

    def __init__(self, parallelism: int = 8):
        self.parallelism = max(1, int(parallelism))

        # Big pool, HTTP/2 on by default; tune via env without code changes
        max_conns = int(os.getenv("TS_HTTP_MAX_CONNECTIONS", "1024"))
        use_h2 = os.getenv("TS_HTTP2", "1") not in ("0", "false", "False", "no")
        self._aclient = httpx.AsyncClient(
            limits=httpx.Limits(
                max_keepalive_connections=max_conns, max_connections=max_conns
            ),
            transport=httpx.AsyncHTTPTransport(http2=use_h2, retries=0),
            timeout=httpx.Timeout(None),
        )

        # Pre-resolve per-model endpoints and models (the server is OpenAI-compatible)
        self.servers: Dict[str, str] = dict(VLLM_SERVERS)  # {model_size: base_url}
        self.model_paths: Dict[str, str] = dict(
            MODEL_PATHS
        )  # {model_size: model_id_or_path}
        self.api_key = os.getenv(
            "VLLM_API_KEY", "EMPTY"
        )  # if your server expects Bearer

        # Prebuild headers (adjust if your server does not require Authorization)
        self._base_headers = {
            "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
        }
        if not self._base_headers["Authorization"]:
            self._base_headers.pop("Authorization", None)

    async def aclose(self):
        try:
            await self._aclient.aclose()
        except Exception:
            pass

    def __del__(self):
        # Best-effort close (ok if event loop already gone)
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(self.aclose())
        except Exception:
            pass

    def get_status(self) -> dict:
        return {
            "parallelism": self.parallelism,
            "available_models": list(self.model_paths.keys()),
            "servers": self.servers,
            "model_paths": self.model_paths,
            "http2": isinstance(self._aclient._transport, httpx.AsyncHTTPTransport)
            and getattr(self._aclient._transport, "_http2", False),
        }

    async def _transcribe_bytes_async(
        self, base_url: str, model: str, wav_like_bytes: bytes, language: Optional[str]
    ) -> str:
        """
        Direct async POST to /v1/audio/transcriptions (OpenAI-compatible).
        Avoids blocking SDK & threadpools; minimizes per-request overhead.
        """
        url = base_url.rstrip("/") + "/audio/transcriptions"

        # Build multipart; httpx handles streaming; keep it minimal
        files = {
            "file": ("audio.wav", wav_like_bytes, "audio/wav"),
            "model": (None, model),
        }
        if language:
            files["language"] = (None, language)

        r = await self._aclient.post(url, headers=self._base_headers, files=files)
        # Raise for non-2xx so we don’t silently accept failures
        r.raise_for_status()
        data = r.json()

        # OpenAI-style response: {"text": "..."}; adjust if your server differs
        return clean_whisper_output(data.get("text", ""))

    async def transcribe(
        self,
        file,  # async file-like, must expose .read() -> bytes
        model_size: str = "medium",
        language: Optional[str] = None,
        *,
        process_audio: bool = AUDIO_PROCESSING,
        target_sr: int = 16000,
        chunk_sec: float = 20.0,
        overlap_sec: float = 1.0,
        **_: dict,
    ) -> dict:
        """
        Returns: {"success": bool, "text": str|None, "error": str|None}
        """
        if model_size not in self.servers or model_size not in self.model_paths:
            return {
                "success": False,
                "text": None,
                "error": f"Invalid model_size: {model_size}. Options: {list(self.servers.keys())}",
            }

        # Read original bytes once
        try:
            audio_bytes = await file.read()
            if not audio_bytes:
                return {"success": False, "text": None, "error": "Empty audio"}
        except Exception as e:
            return {"success": False, "text": None, "error": f"Read error: {e}"}

        base_url = self.servers[model_size]
        model_path = self.model_paths[model_size]

        # Fast path: no processing — just forward the bytes
        if not process_audio:
            try:
                text = await self._transcribe_bytes_async(
                    base_url, model_path, audio_bytes, language
                )
                return {"success": True, "text": text, "error": None}
            except httpx.HTTPStatusError as e:
                # If language is rejected, retry once without it (keeps pressure high without double-hitting normal cases)
                if e.response is not None and e.response.status_code in (400, 422):
                    try:
                        text = await self._transcribe_bytes_async(
                            base_url, model_path, audio_bytes, None
                        )
                        return {"success": True, "text": text, "error": None}
                    except Exception as e2:
                        return {
                            "success": False,
                            "text": None,
                            "error": f"{type(e2).__name__}: {e2}",
                        }
                return {
                    "success": False,
                    "text": None,
                    "error": f"{type(e).__name__}: {e}",
                }
            except Exception as e:
                return {
                    "success": False,
                    "text": None,
                    "error": f"{type(e).__name__}: {e}",
                }

        # Processing path (kept for completeness; you said it's OFF)
        try:
            float_audio, sr = _read_with_pedalboard(
                audio_bytes, process_audio=True, target_sr=target_sr
            )
        except Exception as e:
            return {
                "success": False,
                "text": None,
                "error": f"Audio decode/resample failed: {e}",
            }

        sem = asyncio.Semaphore(self.parallelism)
        tasks: List[asyncio.Task] = []

        async def _one_chunk(chunk: np.ndarray):
            async with sem:
                wav_bytes = _encode_wav_bytes(chunk, sr)
                return await self._transcribe_bytes_async(
                    base_url, model_path, wav_bytes, language
                )

        for chunk in _iter_chunks(float_audio, sr, chunk_sec, overlap_sec):
            tasks.append(asyncio.create_task(_one_chunk(chunk)))

        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        except Exception as e:
            return {
                "success": False,
                "text": None,
                "error": f"Parallel run failed: {e}",
            }

        cleaned = [r for r in results if not isinstance(r, Exception) and r]
        if not cleaned:
            first_err = next(
                (str(r) for r in results if isinstance(r, Exception)),
                "All chunks failed",
            )
            return {"success": False, "text": None, "error": first_err}

        merged_text = merge_transcripts(cleaned)
        return {"success": True, "text": merged_text, "error": None}
