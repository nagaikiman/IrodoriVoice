"""オーディオ入出力（入力マイク録音 / 仮想マイク＆モニター出力再生）"""
from __future__ import annotations

import queue
import threading
from typing import Callable, Optional

import numpy as np
import sounddevice as sd


def resample_mono(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """float32 1次元配列を src_sr -> dst_sr に高速リサンプリング"""
    if src_sr == dst_sr or samples.size == 0:
        return samples.astype(np.float32, copy=False)

    x = samples.astype(np.float32, copy=False)
    # ダウンサンプリング時の簡易アンチエイリアシング（移動平均フィルタ）
    if dst_sr < src_sr:
        ratio = max(1, int(round(src_sr / dst_sr)))
        if ratio >= 2 and x.size >= ratio:
            kernel = np.ones(ratio, dtype=np.float32) / float(ratio)
            x = np.convolve(x, kernel, mode="same")

    dst_len = max(1, int(round(x.size * dst_sr / src_sr)))
    src_pos = np.linspace(0.0, float(x.size - 1), num=dst_len, dtype=np.float64)
    idx0 = np.floor(src_pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, x.size - 1)
    frac = (src_pos - idx0).astype(np.float32)
    return (x[idx0] * (1.0 - frac) + x[idx1] * frac).astype(np.float32)


def _format_for_device(mono: np.ndarray, src_sr: int, dst_sr: int, channels: int, gain: float) -> np.ndarray:
    """モノラル float32 音声を出力デバイスのレート・チャンネル・音量に整形"""
    y = resample_mono(mono, src_sr, dst_sr)
    if gain != 1.0:
        y = y * float(gain)
    # クリッピング防止 (ソフトリミッタ)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.98:
        y = np.tanh(y) * 0.98
    y = np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)
    if channels <= 1:
        return y.reshape(-1, 1)
    return np.tile(y.reshape(-1, 1), (1, channels))


class AudioOutputPlayer:
    """仮想マイク出力＋任意のモニタースピーカーへの非同期連続再生"""

    def __init__(self):
        self._queue: queue.Queue[Optional[tuple[np.ndarray, int]]] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._stop_current = threading.Event()
        self._output_device_index: Optional[int] = None
        self._monitor_device_index: Optional[int] = None
        self._monitor_enabled = False
        self._output_gain = 1.0
        self._monitor_gain = 0.7
        self._on_level: Optional[Callable[[float], None]] = None
        self._on_error: Optional[Callable[[str], None]] = None

    def configure(
        self,
        output_device_index: Optional[int],
        monitor_device_index: Optional[int] = None,
        monitor_enabled: bool = False,
        output_gain: float = 1.0,
        monitor_gain: float = 0.7,
        on_level: Optional[Callable[[float], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._output_device_index = output_device_index
        self._monitor_device_index = monitor_device_index
        self._monitor_enabled = monitor_enabled
        self._output_gain = output_gain
        self._monitor_gain = monitor_gain
        self._on_level = on_level
        self._on_error = on_error

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop_current.clear()
        self._thread = threading.Thread(target=self._worker, name="AudioOutputPlayer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._stop_current.set()
        self.clear_queue()
        self._queue.put(None)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def clear_queue(self) -> None:
        self._stop_current.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def enqueue(self, mono_float32: np.ndarray, sample_rate: int) -> None:
        if not self._running:
            self.start()
        self._queue.put((mono_float32, sample_rate))

    def _play_to_device(
        self,
        device_index: int,
        mono: np.ndarray,
        src_sr: int,
        gain: float,
        emit_level: bool,
    ) -> None:
        info = sd.query_devices(device_index)
        dst_sr = int(info.get("default_samplerate", 48000)) or 48000
        max_ch = int(info.get("max_output_channels", 2))
        channels = 2 if max_ch >= 2 else 1
        data = _format_for_device(mono, src_sr, dst_sr, channels, gain)
        if data.shape[0] == 0:
            return

        block_frames = max(256, int(dst_sr * 0.04))  # 40ms ブロック
        with sd.OutputStream(
            device=device_index,
            samplerate=dst_sr,
            channels=channels,
            dtype="float32",
            blocksize=block_frames,
        ) as stream:
            pos = 0
            total = data.shape[0]
            while pos < total and not self._stop_current.is_set() and self._running:
                end = min(pos + block_frames, total)
                chunk = data[pos:end]
                stream.write(chunk)
                if emit_level and self._on_level:
                    rms = float(np.sqrt(np.mean(chunk[:, 0] ** 2))) if chunk.size else 0.0
                    self._on_level(min(1.0, rms * 3.5))
                pos = end

        if emit_level and self._on_level:
            self._on_level(0.0)

    def _worker(self) -> None:
        """
        キューに連続して音声が積まれている間は OutputStream を閉じずにシームレス連続再生する。
        フレーズ間のデバイス再オープン遅延 (80〜150ms) をゼロにする。
        """
        out_stream: Optional[sd.OutputStream] = None
        mon_stream: Optional[sd.OutputStream] = None
        open_out_idx: Optional[int] = None
        open_mon_idx: Optional[int] = None
        out_sr, out_ch = 48000, 2
        mon_sr, mon_ch = 48000, 2

        def close_streams() -> None:
            nonlocal out_stream, mon_stream, open_out_idx, open_mon_idx
            for st in (out_stream, mon_stream):
                if st is not None:
                    try:
                        st.stop()
                        st.close()
                    except Exception:
                        pass
            out_stream = None
            mon_stream = None
            open_out_idx = None
            open_mon_idx = None
            if self._on_level:
                self._on_level(0.0)

        def ensure_stream(dev_idx: int) -> tuple[sd.OutputStream, int, int]:
            info = sd.query_devices(dev_idx)
            dst_sr = int(info.get("default_samplerate", 48000)) or 48000
            max_ch = int(info.get("max_output_channels", 2))
            ch = 2 if max_ch >= 2 else 1
            block_frames = max(256, int(dst_sr * 0.032))
            st = sd.OutputStream(
                device=dev_idx,
                samplerate=dst_sr,
                channels=ch,
                dtype="float32",
                blocksize=block_frames,
            )
            st.start()
            return st, dst_sr, ch

        try:
            while self._running:
                try:
                    # キューが空のまま 0.6秒経ったらストリームを閉じて省リソース化
                    item = self._queue.get(timeout=0.6 if (out_stream or mon_stream) else 0.2)
                except queue.Empty:
                    if out_stream or mon_stream:
                        close_streams()
                    continue

                if item is None:
                    break

                mono, sr = item
                self._stop_current.clear()

                want_out = self._output_device_index
                want_mon = self._monitor_device_index if self._monitor_enabled else None
                if want_mon == want_out:
                    want_mon = None

                # デバイス設定が変わっていたら開き直す
                if want_out != open_out_idx or want_mon != open_mon_idx:
                    close_streams()
                    try:
                        if want_out is not None:
                            out_stream, out_sr, out_ch = ensure_stream(want_out)
                            open_out_idx = want_out
                        if want_mon is not None:
                            mon_stream, mon_sr, mon_ch = ensure_stream(want_mon)
                            open_mon_idx = want_mon
                    except Exception as exc:
                        close_streams()
                        if self._on_error:
                            self._on_error(f"出力ストリーム開始エラー: {exc}")
                        continue

                errors: list[str] = []
                threads: list[threading.Thread] = []

                def write_chunked(
                    st: sd.OutputStream,
                    dst_sr: int,
                    ch: int,
                    gain: float,
                    emit_lvl: bool,
                ) -> None:
                    try:
                        data = _format_for_device(mono, sr, dst_sr, ch, gain)
                        block = max(256, int(dst_sr * 0.032))
                        pos = 0
                        total = data.shape[0]
                        while pos < total and not self._stop_current.is_set() and self._running:
                            end = min(pos + block, total)
                            chunk = data[pos:end]
                            st.write(chunk)
                            if emit_lvl and self._on_level:
                                rms = float(np.sqrt(np.mean(chunk[:, 0] ** 2))) if chunk.size else 0.0
                                self._on_level(min(1.0, rms * 3.5))
                            pos = end
                    except Exception as exc:
                        errors.append(str(exc))

                if out_stream is not None:
                    t1 = threading.Thread(
                        target=write_chunked,
                        args=(out_stream, out_sr, out_ch, self._output_gain, True),
                        daemon=True,
                    )
                    threads.append(t1)
                    t1.start()

                if mon_stream is not None:
                    t2 = threading.Thread(
                        target=write_chunked,
                        args=(mon_stream, mon_sr, mon_ch, self._monitor_gain, out_stream is None),
                        daemon=True,
                    )
                    threads.append(t2)
                    t2.start()

                for t in threads:
                    t.join()

                if errors:
                    close_streams()
                    if self._on_error:
                        self._on_error(" / ".join(errors))
                elif self._queue.empty() and self._on_level:
                    self._on_level(0.0)
        finally:
            close_streams()


class MicInputCapturer:
    """
    選択された入力マイクから OS の高品質リサンプラ (WASAPI auto_convert=True 等) を用いて
    直接 16kHz float32 mono を劣化・境界ノイズゼロでキャプチャする。
    """

    TARGET_SR = 16000

    def __init__(self):
        self._stream: Optional[sd.InputStream] = None
        self._src_sr = 16000
        self._needs_sw_resample = False
        self._prev_tail: Optional[np.ndarray] = None
        self._on_audio_f32: Optional[Callable[[np.ndarray], None]] = None
        self._on_level: Optional[Callable[[float], None]] = None
        self._on_error: Optional[Callable[[str], None]] = None

    def start(
        self,
        device_index: int,
        on_audio_f32: Callable[[np.ndarray], None],
        on_level: Optional[Callable[[float], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.stop()
        self._on_audio_f32 = on_audio_f32
        self._on_level = on_level
        self._on_error = on_error
        self._prev_tail = None

        info = sd.query_devices(device_index)
        hostapis = sd.query_hostapis()
        api_name = hostapis[info["hostapi"]]["name"] if info["hostapi"] < len(hostapis) else ""
        native_sr = int(info.get("default_samplerate", 48000)) or 48000
        max_ch = max(1, int(info.get("max_input_channels", 1)))

        def callback(indata, frames, time_info, status):
            try:
                if indata.ndim > 1 and indata.shape[1] > 1:
                    mono = np.mean(indata, axis=1, dtype=np.float32)
                else:
                    mono = (indata[:, 0] if indata.ndim > 1 else indata).astype(np.float32, copy=True)

                if self._on_level:
                    rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
                    self._on_level(rms)

                if self._on_audio_f32:
                    if not self._needs_sw_resample:
                        self._on_audio_f32(mono)
                    else:
                        # チャンク境界の連続性を保ったリサンプリング
                        if self._prev_tail is not None and self._prev_tail.size > 0:
                            ext = np.concatenate([self._prev_tail, mono])
                            pad_n = self._prev_tail.size
                        else:
                            ext = mono
                            pad_n = 0
                        self._prev_tail = mono[-6:].copy() if mono.size >= 6 else mono.copy()
                        res_ext = resample_mono(ext, self._src_sr, self.TARGET_SR)
                        drop = int(round(pad_n * self.TARGET_SR / self._src_sr))
                        self._on_audio_f32(res_ext[drop:])
            except Exception as exc:
                if self._on_error:
                    self._on_error(f"マイク入力処理エラー: {exc}")

        # 第1優先: OSネイティブ高品質 16kHz 直接オープン (WASAPI auto_convert 対応)
        wasapi_extra = sd.WasapiSettings(auto_convert=True) if "WASAPI" in api_name else None
        for ch_try in ([1, 2] if max_ch >= 2 else [1]):
            try:
                self._src_sr = self.TARGET_SR
                self._needs_sw_resample = False
                self._stream = sd.InputStream(
                    device=device_index,
                    samplerate=self.TARGET_SR,
                    channels=ch_try,
                    dtype="float32",
                    blocksize=512,  # 16kHz でちょうど 32ms
                    extra_settings=wasapi_extra,
                    callback=callback,
                )
                self._stream.start()
                return
            except Exception:
                self._stream = None

        # フォールバック: ネイティブサンプルレートで開いて連続リサンプリング
        self._src_sr = native_sr
        self._needs_sw_resample = True
        blocksize = max(256, int(native_sr * 0.032))
        for ch_try in ([1, 2] if max_ch >= 2 else [1]):
            try:
                self._stream = sd.InputStream(
                    device=device_index,
                    samplerate=native_sr,
                    channels=ch_try,
                    dtype="float32",
                    blocksize=blocksize,
                    callback=callback,
                )
                self._stream.start()
                return
            except Exception:
                self._stream = None

        raise RuntimeError(f"入力マイクを開けませんでした: {info.get('name')}")

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._prev_tail = None
        if self._on_level:
            self._on_level(0.0)
