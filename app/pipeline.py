"""リアルタイム マイクVAD -> ASR(speech serve HTTP) -> TTS(speech serve HTTP) -> 仮想マイク出力パイプライン"""
from __future__ import annotations

import collections
import io
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app.audio_io import AudioOutputPlayer, MicInputCapturer
from app.constants import (
    CHIBI_MODEL_FILES,
    build_speech_env,
    get_chibi_data_dir,
    get_chibi_runtime_dir,
    get_chibi_voices_dir,
    get_saved_wav_dir,
    get_speech_exe_path,
    is_chibi_model,
)
from app.input_meter import db_to_rms, rms_to_db
from app.model_manager import VoiceEntry

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _encode_wav_bytes(mono_f32: np.ndarray, sample_rate: int = 16000) -> bytes:
    """float32 モノラル配列を 16bit PCM WAV バイト列へ変換"""
    buf = io.BytesIO()
    pcm = (np.clip(mono_f32, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _decode_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """WAVバイト列をモノラル float32 numpy配列とサンプルレートに変換"""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        arr = (arr - 128.0) / 128.0

    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


def _normalize_speech_loudness(audio: np.ndarray, target_rms: float = 0.16) -> np.ndarray:
    """TTS 発話音声のアクティブ区間 RMS を target_rms (-16 dBFS 相当) へ揃え、VC 側と音量を統一する"""
    if audio.size == 0:
        return audio
    active = audio[np.abs(audio) > 0.01]
    if active.size < 64:
        return audio
    rms = float(np.sqrt(np.mean(active ** 2)))
    if rms < 1e-4:
        return audio
    gain = max(0.4, min(2.5, target_rms / rms))
    y = (audio * gain).astype(np.float32, copy=False)
    peak = float(np.max(np.abs(y)))
    if peak > 0.92:
        y = (np.tanh(y / 0.92) * 0.92).astype(np.float32)
    return y


@dataclass
class TTSResult:
    text: str
    audio: np.ndarray
    sample_rate: int
    tts_ms: float
    audio_duration_s: float

    @property
    def rtfx(self) -> float:
        if self.tts_ms <= 0:
            return 0.0
        return self.audio_duration_s / (self.tts_ms / 1000.0)


@dataclass
class ASRResult:
    text: str
    asr_ms: float
    audio_duration_s: float
    peak_db: float = -60.0
    rms_db: float = -60.0


class ASRServer:
    """speech.exe serve による常駐 ASR (Parakeet JA / ReazonSpeech 等) HTTPサーバー"""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._port: int = 0
        self._loaded_model: str = ""
        self._loaded_device: str = ""
        self._lock = threading.Lock()
        self._stderr_lines: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def matches_config(self, model_id: str, device: str) -> bool:
        eff_dev = "CPU" if is_chibi_model(model_id) else device
        return (
            self.is_running
            and self._loaded_model == model_id
            and self._loaded_device == eff_dev
        )

    def start(
        self,
        model_id: str,
        device: str,
        on_log: Optional[Callable[[str], None]] = None,
        timeout_s: float = 90.0,
    ) -> None:
        with self._lock:
            self.stop_unlocked()
            self._port = _find_free_port()
            self._stderr_lines.clear()

            if is_chibi_model(model_id):
                node = shutil.which("node")
                if not node:
                    raise RuntimeError("chibi-asr の起動には Node.js (v22以上) が必要です。")
                cdir = get_chibi_runtime_dir()
                asr_path = get_chibi_data_dir() / CHIBI_MODEL_FILES[model_id]["filename"]
                if not asr_path.exists():
                    raise RuntimeError(f"chibi-asr モデルが見つかりません: {asr_path}")
                cmd = [
                    node,
                    str(cdir / "chibi_server.mjs"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self._port),
                    "--asr",
                    str(asr_path),
                ]
                eff_dev = "CPU"
                cwd = str(cdir)
                env = os.environ.copy()
                if on_log:
                    on_log(f"chibi-asr サーバー起動中 ({model_id} / CPU・VRAM 0MB)...")
            else:
                cmd = [
                    str(get_speech_exe_path()),
                    "serve",
                    model_id,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self._port),
                    "--device",
                    device,
                ]
                eff_dev = device
                cwd = None
                env = build_speech_env()
                if on_log:
                    on_log(f"ASRサーバー起動中 ({model_id} / device={device})...")

            self._proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=CREATE_NO_WINDOW,
            )

            def drain_stderr():
                assert self._proc is not None and self._proc.stderr is not None
                for line in self._proc.stderr:
                    s = line.strip()
                    if s:
                        self._stderr_lines.append(s)
                        if len(self._stderr_lines) > 80:
                            self._stderr_lines.pop(0)
                        if on_log and any(k in s.lower() for k in ("loaded", "warm", "listen", "error")):
                            on_log(f"[ASR] {s}")

            threading.Thread(target=drain_stderr, daemon=True).start()

            deadline = time.monotonic() + timeout_s
            url = f"http://127.0.0.1:{self._port}/health"
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    tail = "\n".join(self._stderr_lines[-10:])
                    raise RuntimeError(f"ASRサーバーの起動に失敗しました:\n{tail}")
                try:
                    with urllib.request.urlopen(url, timeout=1.5) as resp:
                        if resp.status == 200:
                            self._loaded_model = model_id
                            self._loaded_device = eff_dev
                            if on_log:
                                on_log("ASRサーバーの準備・ウォームアップが完了しました")
                            return
                except Exception:
                    pass
                time.sleep(0.2)

            self.stop_unlocked()
            raise RuntimeError("ASRサーバーの起動がタイムアウトしました")

    def stop(self) -> None:
        with self._lock:
            self.stop_unlocked()

    def stop_unlocked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._loaded_model = ""
        self._loaded_device = ""

    def transcribe(self, audio_f32_16k: np.ndarray) -> ASRResult:
        if not self.is_running:
            raise RuntimeError("ASRサーバーが起動していません")

        dur_s = float(audio_f32_16k.size) / 16000.0
        peak = float(np.max(np.abs(audio_f32_16k))) if audio_f32_16k.size else 0.0
        rms = float(np.sqrt(np.mean(audio_f32_16k ** 2))) if audio_f32_16k.size else 0.0
        peak_db = rms_to_db(peak)
        rms_db = rms_to_db(rms)

        # ノイズを過増幅しないマイルドな正規化（有声レベルのときのみ最大3.5倍まで）
        if 0.008 < peak < 0.55 and rms_db > -48.0:
            gain = min(3.5, 0.65 / peak)
            norm_audio = np.clip(audio_f32_16k * gain, -1.0, 1.0)
        else:
            norm_audio = audio_f32_16k

        wav_bytes = _encode_wav_bytes(norm_audio, 16000)
        boundary = "----IrodoriAsrBoundary982341"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="utterance.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + wav_bytes + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="language"\r\n\r\n'
            f"ja\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="response_format"\r\n\r\n'
            f"json\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/audio/transcriptions",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ASR認識HTTPエラー ({exc.code}): {err_body}") from exc
        asr_ms = (time.perf_counter() - t0) * 1000.0
        text = str(data.get("text", "")).strip()
        return ASRResult(
            text=text,
            asr_ms=asr_ms,
            audio_duration_s=dur_s,
            peak_db=peak_db,
            rms_db=rms_db,
        )


class TTSServer:
    """speech.exe serve による常駐 TTS (Irodori-TTS v5 Small PDD-2step) HTTPサーバー"""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._port: int = 0
        self._loaded_model: str = ""
        self._loaded_device: str = ""
        self._loaded_reader: str = ""
        self._loaded_voices: dict[str, Path] = {}
        self._lock = threading.Lock()
        self._stderr_lines: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def matches_config(
        self,
        model_id: str,
        device: str,
        voices: list[VoiceEntry],
        chibi_reader: str = "mecari",
    ) -> bool:
        if not self.is_running:
            return False
        if is_chibi_model(model_id):
            return self._loaded_model == model_id and self._loaded_reader == chibi_reader
        if self._loaded_model != model_id or self._loaded_device != device:
            return False
        want = {v.id.split(":", 1)[1]: v.path for v in voices if v.is_file_voice and v.path}
        return want == self._loaded_voices

    def start(
        self,
        model_id: str,
        device: str,
        voices: list[VoiceEntry],
        chibi_reader: str = "mecari",
        on_log: Optional[Callable[[str], None]] = None,
        timeout_s: float = 120.0,
    ) -> None:
        with self._lock:
            self.stop_unlocked()
            self._port = _find_free_port()
            self._stderr_lines.clear()

            voice_map: dict[str, Path] = {}
            if is_chibi_model(model_id):
                node = shutil.which("node")
                if not node:
                    raise RuntimeError("chibi-tts の起動には Node.js (v22以上) が必要です。")
                cdir = get_chibi_runtime_dir()
                data_dir = get_chibi_data_dir()
                tts_path = data_dir / CHIBI_MODEL_FILES[model_id]["filename"]
                if not tts_path.exists():
                    raise RuntimeError(f"chibi-tts モデルが見つかりません: {tts_path}")
                cmd = [
                    node,
                    str(cdir / "chibi_server.mjs"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self._port),
                    "--tts",
                    str(tts_path),
                    "--reader",
                    chibi_reader,
                ]
                if chibi_reader == "mecari":
                    cmd.extend(["--mecari-base", str(data_dir)])
                else:
                    yomi_path = data_dir / CHIBI_MODEL_FILES["chibi-yomi:int4"]["filename"]
                    words_path = data_dir / CHIBI_MODEL_FILES["chibi-yomi:words"]["filename"]
                    cmd.extend(["--yomi", str(yomi_path), "--words", str(words_path)])
                for v in voices:
                    if v.id.startswith("chibi_file:") and v.path and v.path.exists():
                        voice_map[v.id.split(":", 1)[1]] = v.path
                eff_dev = "CPU"
                cwd = str(cdir)
                env = os.environ.copy()
                if on_log:
                    reader_disp = "Google Mecari" if chibi_reader == "mecari" else "chibi-yomi"
                    on_log(f"chibi-tts サーバー起動中 ({model_id} / reader={reader_disp} / CPU・VRAM 0MB)...")
            else:
                cmd = [
                    str(get_speech_exe_path()),
                    "serve",
                    model_id,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self._port),
                    "--device",
                    device,
                ]
                for v in voices:
                    if v.is_file_voice and v.path and v.path.exists():
                        vname = v.id.split(":", 1)[1]
                        cmd.extend(["--add-voice", f"{vname}={v.path}"])
                        voice_map[vname] = v.path
                eff_dev = device
                cwd = None
                env = build_speech_env()
                if on_log:
                    on_log(f"TTSサーバー起動中 ({model_id} / device={device} / voices={len(voice_map)})...")

            self._proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=CREATE_NO_WINDOW,
            )

            def drain_stderr():
                assert self._proc is not None and self._proc.stderr is not None
                for line in self._proc.stderr:
                    s = line.strip()
                    if s:
                        self._stderr_lines.append(s)
                        if len(self._stderr_lines) > 100:
                            self._stderr_lines.pop(0)
                        if on_log and any(k in s.lower() for k in ("loaded", "warm", "listen", "error", "voice")):
                            on_log(f"[TTS] {s}")

            threading.Thread(target=drain_stderr, daemon=True).start()

            deadline = time.monotonic() + timeout_s
            url = f"http://127.0.0.1:{self._port}/health"
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    tail = "\n".join(self._stderr_lines[-10:])
                    raise RuntimeError(f"TTSサーバーの起動に失敗しました:\n{tail}")
                try:
                    with urllib.request.urlopen(url, timeout=1.5) as resp:
                        if resp.status == 200:
                            self._loaded_model = model_id
                            self._loaded_device = eff_dev
                            self._loaded_reader = chibi_reader if is_chibi_model(model_id) else ""
                            self._loaded_voices = voice_map
                            if on_log:
                                on_log("TTSサーバーの準備・ウォームアップが完了しました")
                            return
                except Exception:
                    pass
                time.sleep(0.25)

            self.stop_unlocked()
            raise RuntimeError("TTSサーバーの起動がタイムアウトしました")

    def stop(self) -> None:
        with self._lock:
            self.stop_unlocked()

    def stop_unlocked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._loaded_model = ""
        self._loaded_device = ""
        self._loaded_reader = ""
        self._loaded_voices = {}

    def synthesize(
        self,
        text: str,
        voice_id: str,
        voice_caption: str = "",
        instructions: str = "",
        codec_decoder: str = "w384-48k",
        speed: float = 1.0,
    ) -> TTSResult:
        if not self.is_running:
            raise RuntimeError("TTSサーバーが起動していません")

        payload: dict[str, object] = {
            "input": text,
            "response_format": "wav",
        }
        if is_chibi_model(self._loaded_model):
            if voice_id.startswith("chibi_builtin:"):
                payload["voice"] = voice_id.split(":", 1)[1]
            elif voice_id.startswith("chibi_file:"):
                stem = voice_id.split(":", 1)[1]
                gguf_path = self._loaded_voices.get(stem) or (get_chibi_voices_dir() / f"{stem}.gguf")
                payload["model_path"] = str(gguf_path)
                payload["voice"] = stem
            else:
                payload["voice"] = "mio"
            if abs(speed - 1.0) > 1e-3:
                payload["speed"] = round(float(speed), 2)
        else:
            if voice_id.startswith("voice:"):
                payload["voice"] = voice_id.split(":", 1)[1]
            else:
                payload["voice"] = "none"
                if voice_caption.strip():
                    payload["voice_caption"] = voice_caption.strip()

            if instructions.strip():
                payload["instructions"] = instructions.strip()
            if codec_decoder:
                payload["codec_decoder"] = codec_decoder
            if abs(speed - 1.0) > 1e-3:
                payload["speed"] = round(float(speed), 2)

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/audio/speech",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                wav_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"TTS合成HTTPエラー ({exc.code}): {err_body}") from exc
        tts_ms = (time.perf_counter() - t0) * 1000.0

        audio, sr = _decode_wav_bytes(wav_bytes)
        audio = _normalize_speech_loudness(audio, target_rms=0.16)
        dur = float(audio.size) / float(sr) if sr > 0 else 0.0
        return TTSResult(
            text=text,
            audio=audio,
            sample_rate=sr,
            tts_ms=tts_ms,
            audio_duration_s=dur,
        )


def _split_for_low_latency(text: str) -> list[str]:
    """
    長い認識テキストを句読点（。！？や長めの、）で素早くフレーズ分割し、
    最初のフレーズから即TTS生成・発声開始できるようにする。
    """
    text = text.strip()
    if not text:
        return []
    # まず句点・感嘆符・疑問符で分割
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?])", text) if p.strip()]
    result: list[str] = []
    for p in parts:
        # 18文字以上の長い文は読点「、」でも先出し分割（短すぎる断片は結合維持）
        if len(p) >= 18 and "、" in p:
            sub = [s.strip() for s in re.split(r"(?<=、)", p) if s.strip()]
            buf = ""
            for s in sub:
                buf += s
                if len(buf) >= 9:
                    result.append(buf)
                    buf = ""
            if buf:
                if result and len(buf) <= 4:
                    result[-1] += buf
                else:
                    result.append(buf)
        else:
            result.append(p)
    return result or [text]


class SpeechSegmenter:
    """
    超低遅延フレーズ先出しVAD:
    - 短い息継ぎ (min_silence_ms デフォルト 220ms) で即座に最初のフレーズを確定。
    - 息継ぎなく喋り続けても soft_max_s (2.2s) を超えたら 90ms の微小ポーズで即切り出し、
      hard_max_s (3.5s) で必ず先出しする（10秒も溜め込まない）。
    """

    SAMPLE_RATE = 16000

    def __init__(
        self,
        threshold_db: float = -38.0,
        min_silence_ms: int = 220,
        min_speech_ms: int = 180,
        pre_roll_ms: int = 260,
        soft_max_s: float = 2.2,
        max_speech_s: float = 3.5,
    ):
        self.threshold_db = float(threshold_db)
        self.min_silence_ms = int(min_silence_ms)
        self.min_speech_ms = int(min_speech_ms)
        self.pre_roll_ms = int(pre_roll_ms)
        self.soft_max_s = float(soft_max_s)
        self.max_speech_s = float(max_speech_s)

        self._pre_roll: collections.deque[np.ndarray] = collections.deque()
        self._pre_roll_samples = 0
        self._in_speech = False
        self._speech_chunks: list[np.ndarray] = []
        self._speech_samples = 0
        self._voiced_samples = 0
        self._silence_samples = 0

    def reset(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._in_speech = False
        self._speech_chunks.clear()
        self._speech_samples = 0
        self._voiced_samples = 0
        self._silence_samples = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def push(self, frame: np.ndarray) -> tuple[Optional[np.ndarray], Optional[bool]]:
        if frame.size == 0:
            return None, None

        rms = float(np.sqrt(np.mean(frame ** 2)))
        frame_db = rms_to_db(rms)
        # タイトなヒステリシス (-3dB) で息継ぎ・フレーズ区切りを素早く検出
        active_th_db = (self.threshold_db - 3.0) if self._in_speech else self.threshold_db
        is_voiced = frame_db >= active_th_db
        state_change: Optional[bool] = None
        completed: Optional[np.ndarray] = None

        pre_roll_limit = int(self.SAMPLE_RATE * self.pre_roll_ms / 1000)
        min_silence_samples = int(self.SAMPLE_RATE * self.min_silence_ms / 1000)
        micro_pause_samples = int(self.SAMPLE_RATE * 0.09)  # 90ms の微小ポーズ
        min_speech_samples = int(self.SAMPLE_RATE * self.min_speech_ms / 1000)
        soft_max_samples = int(self.SAMPLE_RATE * self.soft_max_s)
        max_speech_samples = int(self.SAMPLE_RATE * self.max_speech_s)

        if not self._in_speech:
            self._pre_roll.append(frame)
            self._pre_roll_samples += frame.size
            while self._pre_roll_samples > pre_roll_limit and len(self._pre_roll) > 1:
                old = self._pre_roll.popleft()
                self._pre_roll_samples -= old.size

            if is_voiced:
                self._in_speech = True
                self._speech_chunks = list(self._pre_roll)
                self._speech_samples = self._pre_roll_samples
                self._voiced_samples = frame.size
                self._silence_samples = 0
                self._pre_roll.clear()
                self._pre_roll_samples = 0
                state_change = True
        else:
            self._speech_chunks.append(frame)
            self._speech_samples += frame.size
            if is_voiced:
                self._voiced_samples += frame.size
                self._silence_samples = 0
            else:
                self._silence_samples += frame.size

            hit_silence = self._silence_samples >= min_silence_samples
            hit_soft_pause = (
                self._speech_samples >= soft_max_samples
                and self._silence_samples >= micro_pause_samples
            )
            hit_hard_max = self._speech_samples >= max_speech_samples

            if hit_silence or hit_soft_pause or hit_hard_max:
                if self._voiced_samples >= min_speech_samples:
                    full = np.concatenate(self._speech_chunks)
                    keep_tail = int(self.SAMPLE_RATE * 0.14)
                    trim_n = max(0, self._silence_samples - keep_tail)
                    completed = full[: max(min_speech_samples, full.size - trim_n)]

                # ハード上限で強制分割した直後は、次のフレーズ用に末尾 120ms をプリロールへ残す
                if hit_hard_max and self._speech_chunks:
                    tail_keep = self._speech_chunks[-4:]
                    self._pre_roll = collections.deque(tail_keep)
                    self._pre_roll_samples = sum(c.size for c in tail_keep)

                self._in_speech = False
                self._speech_chunks = []
                self._speech_samples = 0
                self._voiced_samples = 0
                self._silence_samples = 0
                state_change = False

        return completed, state_change


class VoiceChangerPipeline:
    """入力マイク -> リアルタイムVAD -> ASR HTTP -> TTS HTTP -> 仮想マイク＆モニター出力"""

    def __init__(self):
        self.asr_server = ASRServer()
        self.tts_server = TTSServer()
        self.player = AudioOutputPlayer()
        self.mic = MicInputCapturer()
        self.segmenter = SpeechSegmenter()

        self._utterance_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=16)
        self._tts_queue: queue.Queue[Optional[tuple[str, float]]] = queue.Queue(maxsize=16)
        self._running = False
        self._preview_device_index: Optional[int] = None
        self._echo_suppress = False
        self._is_playing_tts = False
        self._wav_save_enabled = False
        self._wav_save_lock = threading.Lock()
        self._calibrating = False
        self._calib_samples: list[float] = []
        self._last_gpu_activity_t: float = 0.0

        # 動的設定（実行中もリアルタイム反映）
        self._voice_id: str = ""
        self._voice_caption: str = ""
        self._instructions: str = ""
        self._codec_decoder: str = "w384-48k"
        self._speed: float = 1.0

        # コールバック
        self.on_status: Optional[Callable[[str], None]] = None
        self.on_log: Optional[Callable[[str], None]] = None
        self.on_speech_active: Optional[Callable[[bool], None]] = None
        self.on_asr_delta: Optional[Callable[[str], None]] = None
        self.on_utterance_done: Optional[Callable[[str, float, float, float], None]] = None
        self.on_input_level: Optional[Callable[[float], None]] = None
        self.on_output_level: Optional[Callable[[float], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None
        self.on_gpu_state_changed: Optional[Callable[[str], None]] = None
        self.on_wav_saved: Optional[Callable[[Path], None]] = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def wav_save_enabled(self) -> bool:
        return self._wav_save_enabled

    def set_wav_save_enabled(self, enabled: bool) -> None:
        self._wav_save_enabled = bool(enabled)

    def update_vad_params(self, threshold_db: float, min_silence_ms: int) -> None:
        self.segmenter.threshold_db = float(threshold_db)
        self.segmenter.min_silence_ms = int(min_silence_ms)

    def _on_mic_level_raw(self, rms: float) -> None:
        if self._calibrating:
            self._calib_samples.append(rms)
        if self.on_input_level:
            self.on_input_level(rms)

    def _on_mic_audio_f32(self, frame: np.ndarray) -> None:
        if not self._running:
            return
        if self._echo_suppress and self._is_playing_tts:
            frame = np.zeros_like(frame)
        completed, state_change = self.segmenter.push(frame)
        if state_change is not None and self.on_speech_active:
            self.on_speech_active(state_change)
        if completed is not None:
            try:
                self._utterance_queue.put_nowait(completed)
            except queue.Full:
                pass

    def stop_mic_preview(self) -> None:
        """PortAudioデバイス再スキャン前にマイクストリームを安全に閉じる"""
        self.mic.stop()
        self._preview_device_index = None

    def start_mic_preview(self, device_index: int) -> None:
        """変換停止中でも入力レベルバーをリアルタイム表示するためマイク監視を開始"""
        if self._preview_device_index == device_index and self.mic._stream is not None:
            return
        self._preview_device_index = device_index
        try:
            self.mic.start(
                device_index=device_index,
                on_audio_f32=self._on_mic_audio_f32,
                on_level=self._on_mic_level_raw,
                on_error=self._emit_error,
            )
        except Exception as exc:
            self._preview_device_index = None
            self._emit_error(f"マイクプレビュー開始失敗: {exc}")

    def measure_noise_floor_db(self, duration_s: float = 1.5) -> float:
        """現在の環境ノイズの dB を測定し、推奨しきい値 (ノイズ+6dB) を返す"""
        self._calib_samples = []
        self._calibrating = True
        time.sleep(duration_s)
        self._calibrating = False
        if not self._calib_samples:
            return -46.0
        p95 = float(np.percentile(self._calib_samples, 95))
        noise_db = rms_to_db(p95)
        # 環境ノイズの +10 dB 上を有効ラインとして提案（下限 -45 dB で 3.5 秒待ち詰まりを防止）
        return max(-45.0, min(-15.0, round(noise_db + 10.0, 1)))

    def get_gpu_state(self) -> str:
        """現在の常駐状態を返す ('unloaded' | 'cpu_chibi' | 'tts_only' | 'asr_only' | 'asr_and_tts')"""
        asr_alive = self.asr_server.is_running
        tts_alive = self.tts_server.is_running
        if not asr_alive and not tts_alive:
            return "unloaded"
        asr_cpu = (not asr_alive) or is_chibi_model(self.asr_server._loaded_model)
        tts_cpu = (not tts_alive) or is_chibi_model(self.tts_server._loaded_model)
        if asr_cpu and tts_cpu:
            return "cpu_chibi"
        if asr_alive and tts_alive:
            return "asr_and_tts"
        if tts_alive:
            return "tts_only"
        return "asr_only"

    def _emit_gpu_state(self) -> None:
        if self.on_gpu_state_changed:
            self.on_gpu_state_changed(self.get_gpu_state())

    def _maybe_save_wav(self, audio: np.ndarray, sample_rate: int) -> Optional[Path]:
        if not self._wav_save_enabled:
            return None
        with self._wav_save_lock:
            now = datetime.now()
            day_str = now.strftime("%Y%m%d")
            ts_str = now.strftime("%Y%m%d_%H%M%S")
            day_dir = get_saved_wav_dir() / day_str
            day_dir.mkdir(parents=True, exist_ok=True)

            out_path = day_dir / f"{ts_str}.wav"
            seq = 1
            while out_path.exists():
                out_path = day_dir / f"{ts_str}_{seq:02d}.wav"
                seq += 1

            pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm.tobytes())

        if self.on_wav_saved:
            self.on_wav_saved(out_path)
        return out_path

    def update_tts_params(
        self,
        voice_id: str,
        voice_caption: str,
        instructions: str,
        codec_decoder: str,
        speed: float = 1.0,
        echo_suppress: bool = False,
    ) -> None:
        self._voice_id = voice_id
        self._voice_caption = voice_caption
        self._instructions = instructions
        self._codec_decoder = codec_decoder
        self._speed = speed
        self._echo_suppress = echo_suppress

    def update_output_devices(
        self,
        output_device_index: Optional[int],
        monitor_device_index: Optional[int],
        monitor_enabled: bool,
        output_gain: float,
        monitor_gain: float,
    ) -> None:
        self.player.configure(
            output_device_index=output_device_index,
            monitor_device_index=monitor_device_index,
            monitor_enabled=monitor_enabled,
            output_gain=output_gain,
            monitor_gain=monitor_gain,
            on_level=self._handle_output_level,
            on_error=self._emit_error,
        )

    def _handle_output_level(self, lvl: float) -> None:
        self._is_playing_tts = lvl > 0.005
        if self.on_output_level:
            self.on_output_level(lvl)

    def _emit_log(self, msg: str) -> None:
        if self.on_log:
            self.on_log(msg)

    def _emit_status(self, msg: str) -> None:
        if self.on_status:
            self.on_status(msg)

    def _emit_error(self, msg: str) -> None:
        if self.on_error:
            self.on_error(msg)

    def ensure_tts_ready(
        self,
        tts_model: str,
        tts_device: str,
        voices: list[VoiceEntry],
        chibi_reader: str = "mecari",
    ) -> None:
        if not self.tts_server.matches_config(tts_model, tts_device, voices, chibi_reader=chibi_reader):
            self._emit_status("TTSモデル読み込み・ウォームアップ中...")
            self.tts_server.start(
                tts_model,
                tts_device,
                voices,
                chibi_reader=chibi_reader,
                on_log=self._emit_log,
            )
            self._emit_gpu_state()

    def ensure_asr_ready(self, asr_model: str, asr_device: str) -> None:
        if not self.asr_server.matches_config(asr_model, asr_device):
            self._emit_status("ASRモデル読み込み・ウォームアップ中...")
            self.asr_server.start(asr_model, asr_device, on_log=self._emit_log)
            self._emit_gpu_state()

    def speak_text_once(
        self,
        text: str,
        tts_model: str,
        tts_device: str,
        voices: list[VoiceEntry],
        chibi_reader: str = "mecari",
    ) -> TTSResult:
        """テスト発話：指定テキストを即座にTTS合成して仮想マイク＆モニターへ出力"""
        self.ensure_tts_ready(tts_model, tts_device, voices, chibi_reader=chibi_reader)
        self.player.start()
        res = self.tts_server.synthesize(
            text=text,
            voice_id=self._voice_id,
            voice_caption=self._voice_caption,
            instructions=self._instructions,
            codec_decoder=self._codec_decoder,
            speed=self._speed,
        )
        self._maybe_save_wav(res.audio, res.sample_rate)
        self.player.enqueue(res.audio, res.sample_rate)
        if self.on_utterance_done:
            self.on_utterance_done(text, 0.0, res.tts_ms, res.audio_duration_s)
        return res

    def start(
        self,
        input_device_index: int,
        tts_model: str,
        asr_model: str,
        tts_device: str,
        asr_device: str,
        voices: list[VoiceEntry],
        vad_threshold_db: float = -46.0,
        vad_min_silence_ms: int = 500,
        chibi_reader: str = "mecari",
    ) -> None:
        if self._running:
            return

        # 1. TTSサーバーと ASRサーバーを両方常駐・ウォームアップ
        self.ensure_tts_ready(tts_model, tts_device, voices, chibi_reader=chibi_reader)
        self.ensure_asr_ready(asr_model, asr_device)

        # 2. VAD とキュー初期化
        self.segmenter.threshold_db = float(vad_threshold_db)
        self.segmenter.min_silence_ms = int(vad_min_silence_ms)
        self.segmenter.reset()

        for q in (self._utterance_queue, self._tts_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        self._running = True
        self._last_gpu_activity_t = time.monotonic()
        self.player.start()

        threading.Thread(target=self._asr_worker_loop, name="ASRWorker", daemon=True).start()
        threading.Thread(target=self._tts_worker_loop, name="TTSWorker", daemon=True).start()
        if not is_chibi_model(asr_model):
            threading.Thread(target=self._gpu_keepalive_loop, name="GPUKeepAlive", daemon=True).start()

        # 3. マイク入力ストリーム確保（プレビュー中ならそのまま流用、違えば切替）
        self.start_mic_preview(input_device_index)

        self._emit_gpu_state()
        self._emit_status("稼働中（マイク発話を待機中）")
        self._emit_log(
            f"リアルタイム ASR → TTS 変換を開始しました "
            f"(有効ライン={vad_threshold_db:.0f} dB / 無音確定={vad_min_silence_ms}ms)"
        )

    def stop(self, keep_servers: bool = True, keep_mic_preview: bool = True) -> None:
        self._running = False
        if not keep_mic_preview:
            self.mic.stop()
            self._preview_device_index = None
        self.segmenter.reset()

        for q in (self._utterance_queue, self._tts_queue):
            try:
                q.put_nowait(None)
            except Exception:
                pass

        self.player.clear_queue()
        if not keep_servers:
            self.player.stop()
            self.asr_server.stop()
            self.tts_server.stop()

        if self.on_speech_active:
            self.on_speech_active(False)
        self._emit_gpu_state()
        self._emit_status("停止中" if keep_servers else "モデル解放済み (VRAM解放)")

    def release_models(self) -> None:
        """ASR と TTS モデルを両方アンロードし、GPU VRAM を完全に解放する（マイクバー表示は維持）"""
        self.stop(keep_servers=False, keep_mic_preview=True)

    def shutdown(self) -> None:
        self.stop(keep_servers=False, keep_mic_preview=False)

    def _gpu_keepalive_loop(self) -> None:
        """
        ノートPC GPU が約10秒の無操作で省電力スリープ(P8)へ落ちて次の推論が1.5〜2秒遅れるのを防ぐ。
        稼働中、7秒間推論が無ければ 0.1秒の超軽量無音ASRでGPUクロックをアクティブ維持する。
        """
        dummy_silence = np.zeros(1600, dtype=np.float32)  # 0.1s
        while self._running:
            time.sleep(1.0)
            if not self._running:
                break
            idle_s = time.monotonic() - self._last_gpu_activity_t
            if idle_s >= 7.0 and self._utterance_queue.empty() and self._tts_queue.empty():
                try:
                    self.asr_server.transcribe(dummy_silence)
                    self._last_gpu_activity_t = time.monotonic()
                except Exception:
                    pass

    def _asr_worker_loop(self) -> None:
        while self._running:
            try:
                audio = self._utterance_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if audio is None or not self._running:
                break
            try:
                asr_res = self.asr_server.transcribe(audio)
                self._last_gpu_activity_t = time.monotonic()
                text = asr_res.text
                cleaned = re.sub(r"[\s。、,.!?！？・\-_]+", "", text)
                if not cleaned:
                    continue
                # 複数文や長い文は句読点で即分割し、1フレーズ目から先出しTTS生成→残りを再生中に先読み生成！
                phrases = _split_for_low_latency(text)
                if self.on_asr_delta:
                    self.on_asr_delta(f"認識: {text}")
                for idx, ph in enumerate(phrases):
                    self._tts_queue.put((ph, asr_res.asr_ms if idx == 0 else 0.0))
            except Exception as exc:
                self._emit_error(f"ASR認識エラー: {exc}")

    def _tts_worker_loop(self) -> None:
        while self._running:
            try:
                item = self._tts_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None or not self._running:
                break
            text, asr_ms = item
            try:
                res = self.tts_server.synthesize(
                    text=text,
                    voice_id=self._voice_id,
                    voice_caption=self._voice_caption,
                    instructions=self._instructions,
                    codec_decoder=self._codec_decoder,
                    speed=self._speed,
                )
                self._last_gpu_activity_t = time.monotonic()
                if self._running:
                    self._maybe_save_wav(res.audio, res.sample_rate)
                    self.player.enqueue(res.audio, res.sample_rate)
                    if self.on_utterance_done:
                        self.on_utterance_done(text, asr_ms, res.tts_ms, res.audio_duration_s)
            except Exception as exc:
                self._emit_error(f"TTS生成エラー: {exc}")
