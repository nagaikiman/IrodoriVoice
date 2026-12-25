"""リアルタイム VC (Beatrice v2 VST3 直接ホスト・Python不要・CPU超軽量) パイプライン"""
from __future__ import annotations

import gc
import queue
import re
import struct
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from app.audio_io import AudioOutputPlayer, MicInputCapturer
from app.constants import get_saved_wav_dir
from app.input_meter import rms_to_db
from app.vc_constants import (
    BEATRICE_SAMPLE_RATE,
    find_beatrice_model_toml_candidates,
    find_beatrice_vst3_candidates,
    parse_beatrice_toml_voices,
    resolve_beatrice_vst3_path,
)

_JUCE_B64_ALPHA = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
_JUCE_B64_TABLE = {c: i for i, c in enumerate(_JUCE_B64_ALPHA)}


def _juce_b64_decode(enc: str) -> bytes:
    n_str, body = enc.split(".", 1)
    n = int(n_str)
    out = bytearray()
    v = 0
    bits = 0
    for c in body:
        val = _JUCE_B64_TABLE.get(c)
        if val is None:
            continue
        v |= val << bits
        bits += 6
        while bits >= 8:
            out.append(v & 0xFF)
            v >>= 8
            bits -= 8
    return bytes(out[:n])


def _juce_b64_encode(raw: bytes) -> str:
    out: list[str] = []
    v = 0
    bits = 0
    for b in raw:
        v |= b << bits
        bits += 8
        while bits >= 6:
            out.append(_JUCE_B64_ALPHA[v & 0x3F])
            v >>= 6
            bits -= 6
    if bits > 0:
        out.append(_JUCE_B64_ALPHA[v & 0x3F])
    return f"{len(raw)}." + "".join(out)


def _inject_beatrice_model_toml(plugin: Any, toml_path: Path) -> bool:
    """
    Beatrice v2 VST3 の JUCE VST3PluginState (<IComponent>) 内 id=1 (model path) へ
    .toml パスを直接注入してモデルをロードさせる。
    """
    state: bytes = plugin.raw_state
    m = re.search(rb"<IComponent>(.*?)</IComponent>", state, re.S)
    if not m:
        return False
    raw = _juce_b64_decode(m.group(1).decode("ascii"))
    if len(raw) < 14 or raw[4:10] != b"\x01\x00\x02\x00\x00\x00":
        return False
    old_len = struct.unpack("<I", raw[10:14])[0]
    if 14 + old_len > len(raw):
        return False
    pb = str(toml_path.resolve()).encode("utf-8")
    new_payload = b"\x01\x00\x02\x00\x00\x00" + struct.pack("<I", len(pb)) + pb + raw[14 + old_len :]
    new_raw = struct.pack("<I", len(new_payload)) + new_payload
    new_xml = state[: m.start(1)] + _juce_b64_encode(new_raw).encode("ascii") + state[m.end(1) :]
    if new_xml.startswith(b"VC2!") and len(new_xml) >= 8:
        xml_part = new_xml[8:]
        new_state = b"VC2!" + struct.pack("<I", len(xml_part)) + xml_part
    else:
        new_state = new_xml
    plugin.raw_state = new_state
    return True


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    dst_n = max(1, int(round(audio.size * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, dst_n, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class VCModelManager:
    """Beatrice v2 (.vst3 / モデル .toml / 話者一覧) の自動探索"""

    def list_beatrice_vst3(self) -> list[Path]:
        return find_beatrice_vst3_candidates()

    def list_beatrice_models(self, vst3_path: Optional[Path] = None) -> list[Path]:
        return find_beatrice_model_toml_candidates(vst3_path)

    def list_beatrice_voices(self, toml_path: Optional[Path]) -> list[tuple[int, str]]:
        if toml_path is None:
            return []
        return parse_beatrice_toml_voices(toml_path)


class BeatriceV2Host:
    """Beatrice v2 VST3 をインプロセスで直接ロード・推論するホスト (Python / 外部サーバー不要)"""

    TARGET_RMS = 0.16  # TTS (-16 dBFS 相当) と完全に揃える目標出力レベル

    def __init__(self):
        self._lock = threading.Lock()
        self._plugin: Any = None
        self._loaded_engine: str = ""
        self._loaded_device: str = ""
        self._vst3_path: str = ""
        self._toml_path: str = ""
        self._agc_gain: float = 4.0  # 初期ゲイン (+12 dB 相当)

    @property
    def is_running(self) -> bool:
        return self._plugin is not None

    @property
    def loaded_engine(self) -> str:
        return self._loaded_engine if self._plugin is not None else ""

    @property
    def loaded_device(self) -> str:
        return self._loaded_device if self._plugin is not None else ""

    def load_engine(self, cfg: dict[str, Any], on_log: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
        with self._lock:
            self.unload_unlocked()

            raw_vst = str(cfg.get("vst3_path", "")).strip()
            resolved_vst = resolve_beatrice_vst3_path(Path(raw_vst)) if raw_vst else None
            if resolved_vst is None:
                cands = find_beatrice_vst3_candidates()
                if cands:
                    resolved_vst = cands[0]
            if resolved_vst is None:
                raise FileNotFoundError(
                    "Beatrice v2 VST3 プラグイン (.vst3) が見つかりません。\n"
                    "公式サイト (https://prj-beatrice.com/) からダウンロードし、voices フォルダに配置するか「参照...」で選択してください。"
                )

            raw_toml = str(cfg.get("model_toml_path", "")).strip()
            toml_path = Path(raw_toml) if raw_toml and Path(raw_toml).is_file() else None
            if toml_path is None:
                toml_cands = find_beatrice_model_toml_candidates(resolved_vst)
                if toml_cands:
                    toml_path = toml_cands[0]
            if toml_path is None:
                raise FileNotFoundError(
                    "Beatrice v2 のモデルファイル (.toml) が見つかりません。\n"
                    "Beatrice v2 同梱のモデルフォルダ (例: beatrice_paraphernalia_jvs/*.toml) を配置または選択してください。"
                )

            try:
                from pedalboard import load_plugin
            except ImportError as exc:
                raise RuntimeError(
                    f"VST3 ホスト (pedalboard) が読み込めませんでした: {exc}"
                ) from exc

            if on_log:
                on_log(f"Beatrice v2 をロード中: {resolved_vst.name} / モデル: {toml_path.name}")

            plugin = load_plugin(str(resolved_vst))
            injected = _inject_beatrice_model_toml(plugin, toml_path)
            if not injected:
                raise RuntimeError(
                    f"Beatrice v2 へモデル ({toml_path.name}) を設定できませんでした。"
                )

            # モデル展開が落ち着くまで軽く待機し、パラメータを適用
            time.sleep(0.15)
            self._plugin = plugin
            self._vst3_path = str(resolved_vst)
            self._toml_path = str(toml_path)
            self._loaded_engine = "beatrice_v2"
            self._loaded_device = "CPU (Beatrice v2 / VRAM 0MB)"
            self._agc_gain = 4.0
            # 小さなマイク入力でも F0/音素抽出が安定するよう入力ゲインを +6 dB に設定
            if "input_gain_db" in self._plugin.parameters:
                try:
                    setattr(self._plugin, "input_gain_db", 6.0)
                except Exception:
                    pass
            self._apply_params_unlocked(cfg)

            info = {
                "engine": self._loaded_engine,
                "device": self._loaded_device,
                "vst3": resolved_vst.name,
                "model": toml_path.name,
            }
            if on_log:
                on_log(f"Beatrice v2 ロード完了 ({toml_path.name} / CPU VRAM 0MB)")
            return info

    def _apply_params_unlocked(self, cfg: dict[str, Any]) -> None:
        if self._plugin is None:
            return
        params = self._plugin.parameters
        if "speaker_id" in cfg and "voice" in params:
            spk = max(0, int(cfg["speaker_id"]))
            val = f"ID {spk}"
            valid = getattr(params["voice"], "valid_values", None)
            if not valid or val in valid:
                try:
                    setattr(self._plugin, "voice", val)
                except Exception:
                    pass
        if "pitch_shift" in cfg:
            val_f = max(-24.0, min(24.0, float(cfg["pitch_shift"])))
            for name in ("pitch_shift_st", "pitch_shift"):
                if name in params:
                    try:
                        setattr(self._plugin, name, val_f)
                    except Exception:
                        pass
                    break
        if "formant_shift" in cfg:
            val_f = max(-2.0, min(2.0, float(cfg["formant_shift"])))
            for name in ("formant_shift_st", "formant_shift"):
                if name in params:
                    try:
                        setattr(self._plugin, name, val_f)
                    except Exception:
                        pass
                    break

    def update_params(self, cfg: dict[str, Any]) -> None:
        with self._lock:
            self._apply_params_unlocked(cfg)

    def convert(
        self,
        mono_f32: np.ndarray,
        sample_rate: int = 16000,
        is_voiced: bool = True,
    ) -> tuple[np.ndarray, int, float]:
        with self._lock:
            if self._plugin is None:
                raise RuntimeError("Beatrice v2 がロードされていません")
            t0 = time.perf_counter()
            inp_48k = _resample_linear(mono_f32, int(sample_rate), BEATRICE_SAMPLE_RATE)
            out = self._plugin(inp_48k[np.newaxis, :], float(BEATRICE_SAMPLE_RATE), reset=False)
            out = np.asarray(out, dtype=np.float32)
            if out.ndim == 2:
                out = out[0]

            # 発話チャンクのみリアルタイム AGC で目標 RMS (0.16 = TTS と同等) へ滑らかに揃える
            if is_voiced and out.size > 0:
                prev_gain = self._agc_gain
                out_rms = float(np.sqrt(np.mean(out ** 2)))
                if out_rms > 0.002:
                    desired = max(0.5, min(16.0, self.TARGET_RMS / out_rms))
                    alpha = 0.45 if desired < prev_gain else 0.25
                    self._agc_gain = prev_gain + alpha * (desired - prev_gain)
                if abs(self._agc_gain - prev_gain) > 1e-4:
                    ramp = np.linspace(prev_gain, self._agc_gain, out.size, dtype=np.float32)
                    out = out * ramp
                else:
                    out = out * self._agc_gain
                peak = float(np.max(np.abs(out)))
                if peak > 0.92:
                    out = (np.tanh(out / 0.92) * 0.92).astype(np.float32)

            ms = (time.perf_counter() - t0) * 1000.0
            return out, BEATRICE_SAMPLE_RATE, ms

    def unload(self) -> None:
        with self._lock:
            self.unload_unlocked()

    def stop(self) -> None:
        self.unload()

    def unload_unlocked(self) -> None:
        self._plugin = None
        self._loaded_engine = ""
        self._loaded_device = ""
        self._vst3_path = ""
        self._toml_path = ""
        gc.collect()


class RealtimeVCPipeline:
    """
    マイク (16kHz) -> チャンク切出し -> Beatrice v2 直接ホスト (48kHz CPU推論)
    -> 仮想マイク＆モニター出力
    """

    SAMPLE_RATE = 16000

    def __init__(self, player: AudioOutputPlayer):
        self.server = BeatriceV2Host()
        self.player = player
        self.mic = MicInputCapturer()

        self._running = False
        self._chunk_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=4)
        self._in_buf = np.zeros(0, dtype=np.float32)

        # パラメータ
        self._threshold_db: float = -38.0
        self._chunk_ms: int = 160
        self._wav_save_enabled: bool = False
        self._echo_suppress: bool = False

        # コールバック
        self.on_log: Optional[Callable[[str], None]] = None
        self.on_status: Optional[Callable[[str], None]] = None
        self.on_input_level: Optional[Callable[[float], None]] = None
        self.on_infer_done: Optional[Callable[[float, int], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None
        self.on_wav_saved: Optional[Callable[[Path], None]] = None

    @property
    def is_running(self) -> bool:
        return self._running

    def set_wav_save_enabled(self, enabled: bool) -> None:
        self._wav_save_enabled = bool(enabled)

    def update_stream_params(
        self,
        threshold_db: float,
        chunk_ms: int,
        extra_ms: int = 0,
        crossfade_ms: int = 0,
        echo_suppress: bool = False,
    ) -> None:
        self._threshold_db = float(threshold_db)
        self._chunk_ms = max(60, min(500, int(chunk_ms)))
        self._echo_suppress = bool(echo_suppress)

    def _on_mic_audio(self, frame: np.ndarray) -> None:
        if not self._running or frame.size == 0:
            return
        self._in_buf = np.concatenate([self._in_buf, frame])
        chunk_samples = int(self.SAMPLE_RATE * self._chunk_ms / 1000)
        if self._in_buf.size >= chunk_samples:
            chunk = self._in_buf[:chunk_samples]
            self._in_buf = self._in_buf[chunk_samples:]
            try:
                self._chunk_queue.put_nowait(chunk)
            except queue.Full:
                try:
                    self._chunk_queue.get_nowait()
                    self._chunk_queue.put_nowait(chunk)
                except Exception:
                    pass

    def _on_mic_level(self, rms: float) -> None:
        if self.on_input_level:
            self.on_input_level(rms)

    def start(self, input_device_index: int, load_cfg: dict[str, Any]) -> dict[str, Any]:
        if self._running:
            return {}
        info = self.server.load_engine(load_cfg, on_log=self.on_log)
        self._in_buf = np.zeros(0, dtype=np.float32)
        while not self._chunk_queue.empty():
            try:
                self._chunk_queue.get_nowait()
            except queue.Empty:
                break

        self._running = True
        self.player.start()
        threading.Thread(target=self._worker_loop, name="VCWorker", daemon=True).start()
        self.mic.start(
            device_index=input_device_index,
            on_audio_f32=self._on_mic_audio,
            on_level=self._on_mic_level,
            on_error=lambda m: self.on_error(m) if self.on_error else None,
        )
        if self.on_status:
            self.on_status(f"VC稼働中 ({info.get('device')})")
        return info

    def stop(self, unload: bool = False) -> None:
        self._running = False
        self.mic.stop()
        try:
            self._chunk_queue.put_nowait(None)
        except Exception:
            pass
        self.player.clear_queue()
        if unload:
            self.server.unload()

    def release_models(self) -> None:
        self.stop(unload=True)

    def _worker_loop(self) -> None:
        while self._running:
            try:
                chunk = self._chunk_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if chunk is None or not self._running:
                break

            rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
            db = rms_to_db(rms)
            is_silent = db < self._threshold_db

            chunk_to_send = np.zeros_like(chunk) if is_silent else chunk
            try:
                out, sr_out, ms = self.server.convert(
                    chunk_to_send, self.SAMPLE_RATE, is_voiced=not is_silent
                )
            except Exception as exc:
                if self.on_error:
                    self.on_error(f"VC推論エラー: {exc}")
                continue

            if is_silent:
                continue

            if self._running and out.size > 0:
                self.player.enqueue(out, sr_out)
                if self.on_infer_done:
                    self.on_infer_done(ms, self._chunk_ms)

    def test_convert_wav(self, wav_path: Path, load_cfg: dict[str, Any]) -> tuple[Path, float, float]:
        """既存WAVファイルを Beatrice v2 で変換し、再生＆WAV保存して実測を返す"""
        self.server.load_engine(load_cfg, on_log=self.on_log)
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        if arr.size > sr * 10:
            arr = arr[: sr * 10]

        out, sr_out, infer_ms = self.server.convert(arr, sr)
        dur_s = float(out.size) / float(sr_out) if sr_out > 0 else 0.0

        self.player.start()
        self.player.enqueue(out, sr_out)

        now = datetime.now()
        day_dir = get_saved_wav_dir() / now.strftime("%Y%m%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        out_path = day_dir / f"vc_beatrice_{now.strftime('%H%M%S')}.wav"
        pcm = (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr_out))
            wf.writeframes(pcm.tobytes())
        if self.on_wav_saved:
            self.on_wav_saved(out_path)
        return out_path, infer_ms, dur_s
