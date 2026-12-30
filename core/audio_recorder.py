"""Microphone audio recording (Record -> Send) and Gemini Transcribe 1 client."""

from __future__ import annotations

from dataclasses import dataclass
import base64
import io
import logging
import threading
import wave

import numpy as np
import sounddevice as sd

import config

logger = logging.getLogger("vsion.audio")


@dataclass(frozen=True)
class MicDeviceInfo:
    """Metadata for a usable Windows audio input device."""

    index: int
    name: str
    default_samplerate: int
    channels: int
    is_default: bool = False


@dataclass(frozen=True)
class RecordingResult:
    """In-memory 16-bit PCM WAV audio captured from the microphone."""

    wav_bytes: bytes
    duration_sec: float
    sample_rate: int
    peak_level: float = 0.0


def encode_pcm16_to_wav(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode a 1D or 2D int16 numpy array into mono 16-bit PCM WAV bytes."""
    mono = np.asarray(samples, dtype=np.int16).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(mono.tobytes())
    return buf.getvalue()


class AudioRecorder:
    """Non-blocking microphone recorder for on-demand Record -> Send voice commands."""

    def __init__(self, preferred_sample_rate: int = 16000, channels: int = 1) -> None:
        self.preferred_sample_rate = preferred_sample_rate
        self.sample_rate = preferred_sample_rate
        self.channels = channels
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._recording = False
        self._current_level: float = 0.0
        self._peak_level: float = 0.0
        self._active_device_index: int | None = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def current_level(self) -> float:
        """Return latest normalized microphone amplitude in [0.0, 1.0]."""
        with self._lock:
            return self._current_level if self._recording else 0.0

    def _audio_callback(self, indata: np.ndarray, _frames: int, _time_info, status) -> None:
        if status:
            logger.debug("Audio input status: %s", status)

        # Compute RMS amplitude normalized to [0.0, 1.0] with speech-friendly perceptual boost
        samples = indata.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        level = min(1.0, (rms * 10.0) ** 0.65) if rms > 0.0 else 0.0

        with self._lock:
            if self._recording:
                self._frames.append(indata.copy())
                self._current_level = level
                if level > self._peak_level:
                    self._peak_level = level

    def _open_stream(self, device_index: int | None) -> tuple[sd.InputStream, int]:
        """Open InputStream at preferred rate, falling back to device's native rate if needed."""
        rates_to_try = [self.preferred_sample_rate]
        try:
            dev_info = sd.query_devices(device_index, "input")
            native_rate = int(dev_info.get("default_samplerate", 44100))
            if native_rate not in rates_to_try:
                rates_to_try.append(native_rate)
        except Exception:
            if 44100 not in rates_to_try:
                rates_to_try.append(44100)
            if 48000 not in rates_to_try:
                rates_to_try.append(48000)

        last_err: Exception | None = None
        for rate in rates_to_try:
            try:
                stream = sd.InputStream(
                    device=device_index,
                    samplerate=rate,
                    channels=self.channels,
                    dtype="int16",
                    blocksize=int(rate * 0.04),  # ~40ms blocks for responsive wave graph
                    callback=self._audio_callback,
                )
                stream.start()
                return stream, rate
            except Exception as exc:
                last_err = exc
                logger.debug(
                    "Could not open mic %s at %d Hz (%s); trying fallback rate.",
                    device_index,
                    rate,
                    exc,
                )

        raise RuntimeError(f"Failed to open microphone (device={device_index}): {last_err}")

    def start(self, device_index: int | None = None) -> None:
        """Start capturing microphone input from the chosen device into an in-memory buffer."""
        with self._lock:
            if self._recording:
                return
            self._frames = []
            self._current_level = 0.0
            self._peak_level = 0.0
            self._recording = True
            self._active_device_index = device_index

        try:
            stream, actual_rate = self._open_stream(device_index)
            with self._lock:
                self._stream = stream
                self.sample_rate = actual_rate
            dev_name = "System Default"
            try:
                dev_name = str(sd.query_devices(device_index, "input")["name"])
            except Exception:
                pass
            logger.info("Recording from mic [%s] %s at %d Hz", device_index, dev_name, actual_rate)
        except Exception:
            with self._lock:
                self._recording = False
                self._frames = []
                self._current_level = 0.0
            raise

    def stop(self) -> RecordingResult | None:
        """Stop recording and return WAV bytes, or None if no audio was captured."""
        with self._lock:
            stream = self._stream
            self._stream = None
            was_recording = self._recording
            self._recording = False
            chunks = list(self._frames)
            self._frames = []
            sample_rate = self.sample_rate
            peak = self._peak_level
            self._current_level = 0.0
            self._peak_level = 0.0

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        if not was_recording or not chunks:
            return None

        audio = np.concatenate(chunks, axis=0)
        duration_sec = len(audio) / float(sample_rate)
        wav_bytes = encode_pcm16_to_wav(audio, sample_rate=sample_rate)
        logger.info("Captured %.2fs audio at %d Hz (peak_level=%.2f)", duration_sec, sample_rate, peak)
        return RecordingResult(
            wav_bytes=wav_bytes,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            peak_level=peak,
        )

    def cancel(self) -> None:
        """Immediately abort recording and discard captured audio."""
        self.stop()

    @staticmethod
    def list_input_devices() -> list[MicDeviceInfo]:
        """Return deduplicated Windows audio input devices (preferring the default host API)."""
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        default_input_idx: int | None = None
        preferred_hostapi: int | None = None
        try:
            default_in = sd.default.device[0]
            if default_in is not None and int(default_in) >= 0:
                default_input_idx = int(default_in)
                preferred_hostapi = int(devices[default_input_idx]["hostapi"])
        except Exception:
            pass

        if preferred_hostapi is None:
            # Prefer MME or WASAPI on Windows for reliable mic capture
            for api_idx, api in enumerate(hostapis):
                name = str(api.get("name", "")).lower()
                if "mme" in name or "wasapi" in name:
                    preferred_hostapi = api_idx
                    break

        results: list[MicDeviceInfo] = []
        seen_names: set[str] = set()

        def _collect(filter_hostapi: int | None) -> None:
            for idx, dev in enumerate(devices):
                if dev.get("max_input_channels", 0) <= 0:
                    continue
                if filter_hostapi is not None and int(dev.get("hostapi", -1)) != filter_hostapi:
                    continue
                name = str(dev.get("name", f"Mic {idx}")).strip()
                lower_name = name.lower()
                # Skip generic mapper placeholders when real devices exist
                if lower_name in ("microsoft sound mapper - input", "primary sound capture driver"):
                    continue
                if lower_name in seen_names:
                    continue
                seen_names.add(lower_name)
                results.append(
                    MicDeviceInfo(
                        index=idx,
                        name=name,
                        default_samplerate=int(dev.get("default_samplerate", 16000)),
                        channels=int(dev.get("max_input_channels", 1)),
                        is_default=(idx == default_input_idx),
                    )
                )

        if preferred_hostapi is not None:
            _collect(preferred_hostapi)
        if not results:
            _collect(None)

        # Put system default microphone first for convenience
        results.sort(key=lambda m: (not m.is_default, m.index))
        return results


class GeminiTranscriber:
    """Speech-to-text client powered by Gemini Transcribe 1 via the Interactions API (v1beta)."""

    DEFAULT_CUSTOM_VOCABULARY: tuple[str, ...] = (
        "localhost",
        "Chrome",
        "Ctrl+C",
        "Ctrl+V",
        "VS Code",
        "PowerShell",
        "GitHub",
    )

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        custom_vocabulary: list[str] | tuple[str, ...] | None = None,
        language_codes: list[str] | None = None,
        mode: str | dict = "verbatim",
    ) -> None:
        self.api_key = api_key if api_key is not None else config.GEMINI_API_KEY
        self.model = model or config.GEMINI_STT_MODEL
        self.custom_vocabulary = (
            list(custom_vocabulary)
            if custom_vocabulary is not None
            else list(self.DEFAULT_CUSTOM_VOCABULARY)
        )
        self.language_codes = language_codes
        self.mode = mode
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=<your-key> to your .env file."
            )
        if self._client is None:
            from google import genai

            # gemini-transcribe-1 is exposed on v1beta; google-genai >= 3.0 defaults to v1.
            self._client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": "v1beta"},
            )
        return self._client

    def transcribe(
        self,
        wav_bytes: bytes,
        custom_vocabulary: list[str] | None = None,
        language_codes: list[str] | None = None,
    ) -> str:
        """Send WAV audio bytes to Gemini Transcribe 1 and return the trimmed transcript."""
        if not wav_bytes:
            return ""

        client = self._get_client()
        vocab = custom_vocabulary if custom_vocabulary is not None else self.custom_vocabulary
        langs = language_codes if language_codes is not None else self.language_codes

        transcription_config: dict = {"mode": self.mode}
        if vocab:
            transcription_config["custom_vocabulary"] = list(vocab)
        if langs:
            transcription_config["language_codes"] = list(langs)

        interaction = client.interactions.create(
            model=self.model,
            input=[
                {
                    "type": "audio",
                    "data": base64.b64encode(wav_bytes).decode("ascii"),
                    "mime_type": "audio/wav",
                }
            ],
            generation_config={"transcription_config": transcription_config},
            store=False,
        )
        return (interaction.output_text or "").strip()
