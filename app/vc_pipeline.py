"""リアルタイム VC / RVC (RVC v2 / Seed-VC / Beatrice v2) クライアント・モデル管理・ストリーミングパイプライン"""
from __future__ import annotations

import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from app.audio_io import AudioOutputPlayer, MicInputCapturer
from app.constants import get_saved_wav_dir
from app.input_meter import rms_to_db
from app.vc_constants import (
    SEED_VC_REPO_URL,
    find_beatrice_vst3_candidates,
    get_seed_vc_ref_dirs,
    get_vc_models_dirs,
    get_vc_runtime_dir,
    get_vc_tools_dir,
)
from app.vc_server_template import VC_SERVER_PY

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
ProgressCallback = Callable[[str, int], None]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_python_exe() -> Optional[str]:
    """VC サーバー実行用の Python (CUDA PyTorch / rvc-python が入った環境を優先)"""
    vc_venv = get_vc_tools_dir() / ".venv" / "Scripts" / "python.exe"
    if vc_venv.exists():
        return str(vc_venv)
    if not getattr(sys, "frozen", False):
        return sys.executable
    for cand in (
        shutil.which("python"),
        shutil.which("py"),
        str(Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python310" / "python.exe"),
        str(Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python311" / "python.exe"),
    ):
        if cand and Path(cand).exists():
            return cand
    return None


@dataclass
class RVCModelEntry:
    name: str
    pth_path: Path
    index_path: Optional[Path] = None


class VCModelManager:
    """RVC v2 (.pth/.index)・Seed-VC (参照WAV)・Beatrice v2 (.vst3) の探索とセットアップ"""

    def list_rvc_models(self) -> list[RVCModelEntry]:
        entries: list[RVCModelEntry] = []
        seen: set[str] = set()
        for root in get_vc_models_dirs():
            if not root.exists():
                continue
            for pth in sorted(root.rglob("*.pth")):
                if "__macosx" in str(pth).lower() or pth.name.startswith("._"):
                    continue
                key = str(pth.resolve()).lower()
                if key in seen:
                    continue
                seen.add(key)
                # 同フォルダの .index を自動ペアリング
                idx_candidates = [
                    p for p in sorted(pth.parent.glob("*.index"))
                    if not p.name.startswith("._") and "__macosx" not in str(p).lower()
                ]
                idx = idx_candidates[0] if idx_candidates else None
                rel_label = f"{pth.parent.name}/{pth.stem}" if pth.parent != root else pth.stem
                entries.append(RVCModelEntry(name=rel_label, pth_path=pth, index_path=idx))
        return entries

    def list_seed_vc_refs(self) -> list[Path]:
        refs: list[Path] = []
        seen: set[str] = set()
        for root in get_seed_vc_ref_dirs():
            if not root.exists():
                continue
            pattern = "*.wav"
            it = root.glob(pattern) if root == root.parent else root.rglob(pattern)
            for wav in sorted(it):
                if wav.name.startswith("._") or "__macosx" in str(wav).lower():
                    continue
                # 親フォルダ直下の .wav だけ拾う（output_tts/ など大量の一時ファイルを除外）
                if root.name == "RVCDT" and wav.parent != root:
                    continue
                key = str(wav.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    refs.append(wav)
                if len(refs) >= 60:
                    break
        return refs

    def list_beatrice_vst3(self) -> list[Path]:
        return find_beatrice_vst3_candidates()

    def get_seed_vc_repo_dir(self) -> Path:
        return get_vc_tools_dir() / "seed-vc"

    def is_seed_vc_ready(self) -> bool:
        if not (self.get_seed_vc_repo_dir() / "seed_vc_wrapper.py").exists():
            return False
        py_exe = _find_python_exe()
        if not py_exe:
            return False
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import torch, munch, einops"],
                capture_output=True,
                creationflags=CREATE_NO_WINDOW,
                timeout=15,
            )
            return chk.returncode == 0
        except Exception:
            return False

    def is_rvc_ready(self) -> bool:
        py_exe = _find_python_exe()
        if not py_exe:
            return False
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import torch, rvc_python"],
                capture_output=True,
                creationflags=CREATE_NO_WINDOW,
                timeout=15,
            )
            return chk.returncode == 0
        except Exception:
            return False

    def ensure_torch(
        self,
        on_progress: Optional[ProgressCallback] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> str:
        """既存Python（無ければ uv で tools/vc/.venv）を確認し、torch が未導入のときだけ導入する（二重導入なし）"""
        py_exe = _find_python_exe()
        if not py_exe:
            uv_exe = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv.exe")
            if not Path(uv_exe).exists() and not shutil.which("uv"):
                raise RuntimeError(
                    "Python (3.10/3.11) も uv も見つかりません。\n"
                    "Python 3.10 または uv (https://docs.astral.sh/uv/) をインストールしてください。"
                )
            venv_dir = get_vc_tools_dir() / ".venv"
            venv_dir.parent.mkdir(parents=True, exist_ok=True)
            if on_progress:
                on_progress("Python 3.10 仮想環境 (tools/vc/.venv) を作成中...", 15)
            p_venv = subprocess.run(
                [uv_exe, "venv", str(venv_dir), "--python", "3.10"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
                timeout=180,
            )
            if p_venv.returncode != 0:
                raise RuntimeError(f"仮想環境の作成に失敗しました:\n{p_venv.stderr[-400:]}")
            py_exe = str(venv_dir / "Scripts" / "python.exe")

        chk_torch = subprocess.run(
            [py_exe, "-c", "import torch"],
            capture_output=True,
            creationflags=CREATE_NO_WINDOW,
            timeout=15,
        )
        if chk_torch.returncode != 0:
            has_nv = shutil.which("nvidia-smi") is not None
            if on_progress:
                on_progress(f"PyTorch ({'CUDA' if has_nv else 'CPU'}) を自動導入中（初回のみ数分かかります）...", 30)
            cmd = [py_exe, "-m", "pip", "install", "--quiet", "torch", "torchaudio"]
            if has_nv:
                cmd.extend(["--index-url", "https://download.pytorch.org/whl/cu124"])
            p_t = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
                timeout=600,
            )
            if p_t.returncode != 0:
                raise RuntimeError(f"PyTorch 導入に失敗しました:\n{p_t.stderr[-400:]}")
            if on_log:
                on_log(f"PyTorch ({'CUDA' if has_nv else 'CPU'}) を導入しました")
        return py_exe

    def setup_rvc_v2(
        self,
        on_progress: Optional[ProgressCallback] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> None:
        """既存Python（無ければ uv で tools/vc/.venv）へ torch + rvc-python を自動導入"""
        py_exe = self.ensure_torch(on_progress=on_progress, on_log=on_log)

        # rvc-python と scipy の導入（すでに導入済みなら絶対に二重インストールしない）
        chk_rvc = subprocess.run(
            [py_exe, "-c", "import rvc_python, scipy"],
            capture_output=True,
            creationflags=CREATE_NO_WINDOW,
            timeout=15,
        )
        if chk_rvc.returncode != 0:
            if on_progress:
                on_progress("rvc-python / scipy を導入中...", 75)
            p_rvc = subprocess.run(
                [py_exe, "-m", "pip", "install", "--quiet", "rvc-python", "scipy"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
                timeout=300,
            )
            if p_rvc.returncode != 0:
                raise RuntimeError(f"rvc-python 導入に失敗しました:\n{p_rvc.stderr[-400:]}")
        elif on_log:
            on_log("rvc-python / scipy はすでに導入済みのためスキップしました")
        if on_progress:
            on_progress("RVC v2 環境の準備が完了しました", 100)

    def setup_seed_vc(
        self,
        on_progress: Optional[ProgressCallback] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> Path:
        """Plachtaa/seed-vc を tools/vc/seed-vc へ取得し、不足パッケージ（torch含む）のみ自動導入"""
        git_exe = shutil.which("git")
        if not git_exe:
            raise RuntimeError("Seed-VC の自動取得には git が必要です。")
        py_exe = self.ensure_torch(on_progress=on_progress, on_log=on_log)

        repo = self.get_seed_vc_repo_dir()
        repo.parent.mkdir(parents=True, exist_ok=True)
        if not repo.exists():
            if on_progress:
                on_progress("Plachtaa/seed-vc をクローン中...", 15)
            proc = subprocess.run(
                [git_exe, "clone", "--depth", "1", SEED_VC_REPO_URL, str(repo)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
                timeout=180,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"seed-vc のクローンに失敗しました:\n{proc.stderr[-400:]}")
            if on_log:
                on_log(f"Seed-VC を取得しました: {repo}")

        # 軽量な不足パッケージのみインストール（torchは既存CUDA環境を壊さないよう上書きしない）
        if on_progress:
            on_progress("Seed-VC 依存パッケージを確認・導入中...", 55)
        deps = ["munch", "einops", "PyYAML", "huggingface_hub", "transformers", "descript-audio-codec"]
        proc2 = subprocess.run(
            [py_exe, "-m", "pip", "install", "--quiet", *deps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=300,
        )
        if proc2.returncode != 0 and on_log:
            on_log(f"依存導入警告: {proc2.stderr[-300:]}")

        if on_progress:
            on_progress("Seed-VC の準備が完了しました（初回変換時にモデル自動DL）", 100)
        return repo

    def is_pedalboard_ready(self) -> bool:
        py_exe = _find_python_exe()
        if not py_exe:
            return False
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import pedalboard"],
                capture_output=True,
                creationflags=CREATE_NO_WINDOW,
                timeout=15,
            )
            return chk.returncode == 0
        except Exception:
            return False

    def ensure_pedalboard(self, on_progress: Optional[ProgressCallback] = None) -> None:
        """Beatrice v2 VST3 ホスト用の pedalboard を導入"""
        py_exe = _find_python_exe()
        if not py_exe:
            raise RuntimeError("Python が見つかりません。")
        chk = subprocess.run(
            [py_exe, "-c", "import pedalboard"],
            capture_output=True,
            creationflags=CREATE_NO_WINDOW,
            timeout=15,
        )
        if chk.returncode == 0:
            return
        if on_progress:
            on_progress("Beatrice v2 VST3 ホスト用 pedalboard を導入中...", 40)
        proc = subprocess.run(
            [py_exe, "-m", "pip", "install", "--quiet", "pedalboard"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pedalboard のインストールに失敗しました:\n{proc.stderr[-400:]}")
        if on_progress:
            on_progress("pedalboard 導入完了", 100)


class VCServerClient:
    """runtime/vc/vc_server.py を常駐管理して HTTP で推論するクライアント"""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._port: int = 0
        self._lock = threading.Lock()
        self._loaded_engine: str = ""
        self._loaded_device: str = ""
        self._stderr_lines: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def loaded_engine(self) -> str:
        return self._loaded_engine if self.is_running else ""

    @property
    def loaded_device(self) -> str:
        return self._loaded_device if self.is_running else ""

    def ensure_started(self, on_log: Optional[Callable[[str], None]] = None, timeout_s: float = 30.0) -> None:
        with self._lock:
            if self.is_running:
                return
            py_exe = _find_python_exe()
            if not py_exe:
                raise RuntimeError("VC サーバー起動用の Python (3.10/3.11) が見つかりません。")

            vdir = get_vc_runtime_dir()
            vdir.mkdir(parents=True, exist_ok=True)
            srv_py = vdir / "vc_server.py"
            if not srv_py.exists() or srv_py.read_text(encoding="utf-8", errors="ignore") != VC_SERVER_PY:
                srv_py.write_text(VC_SERVER_PY, encoding="utf-8")

            self._port = _find_free_port()
            self._stderr_lines.clear()
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"

            if on_log:
                on_log(f"VC 推論サーバーを起動中 ({Path(py_exe).name})...")

            self._proc = subprocess.Popen(
                [py_exe, str(srv_py), "--host", "127.0.0.1", "--port", str(self._port)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=CREATE_NO_WINDOW,
            )

            def drain():
                assert self._proc is not None and self._proc.stderr is not None
                for line in self._proc.stderr:
                    s = line.strip()
                    if s:
                        self._stderr_lines.append(s)
                        if len(self._stderr_lines) > 80:
                            self._stderr_lines.pop(0)
                        if on_log and ("[vc]" in s or "[vc-error]" in s):
                            on_log(s)

            threading.Thread(target=drain, daemon=True).start()

            deadline = time.monotonic() + timeout_s
            url = f"http://127.0.0.1:{self._port}/health"
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    tail = "\n".join(self._stderr_lines[-10:])
                    raise RuntimeError(f"VC サーバー起動に失敗しました:\n{tail}")
                try:
                    with urllib.request.urlopen(url, timeout=1.5) as r:
                        if r.status == 200:
                            return
                except Exception:
                    pass
                time.sleep(0.15)
            self.stop_unlocked()
            raise RuntimeError("VC サーバー起動がタイムアウトしました")

    def _post_json(self, path: str, payload: dict[str, Any], timeout_s: float = 180.0) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            err = exc.read().decode("utf-8", errors="replace")
            try:
                err_msg = json.loads(err).get("error", err)
            except Exception:
                err_msg = err
            raise RuntimeError(f"VC サーバーエラー: {err_msg}") from exc

    def load_engine(self, cfg: dict[str, Any], on_log: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
        self.ensure_started(on_log=on_log)
        res = self._post_json("/v1/vc/load", cfg, timeout_s=240.0)
        self._loaded_engine = str(res.get("engine", cfg.get("engine", "")))
        self._loaded_device = str(res.get("device", ""))
        return res

    def update_params(self, cfg: dict[str, Any]) -> None:
        if not self.is_running or not self._loaded_engine:
            return
        try:
            self._post_json("/v1/vc/params", cfg, timeout_s=5.0)
        except Exception:
            pass

    def convert(self, mono_f32: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, int, float]:
        if not self.is_running:
            raise RuntimeError("VC サーバーが起動していません")
        raw = mono_f32.astype("<f4", copy=False).tobytes()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/vc/convert",
            data=raw,
            headers={
                "Content-Type": "application/octet-stream",
                "X-Sample-Rate": str(int(sample_rate)),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                sr_out = int(resp.headers.get("X-Sample-Rate") or str(sample_rate))
                infer_ms = float(resp.headers.get("X-Infer-Ms") or "0")
                data = resp.read()
                return np.frombuffer(data, dtype="<f4").copy(), sr_out, infer_ms
        except urllib.error.HTTPError as exc:
            err = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VC 変換エラー: {err}") from exc

    def unload(self) -> None:
        if self.is_running:
            try:
                self._post_json("/v1/vc/unload", {}, timeout_s=10.0)
            except Exception:
                pass
        self._loaded_engine = ""
        self._loaded_device = ""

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
        self._loaded_engine = ""
        self._loaded_device = ""


class RealtimeVCPipeline:
    """
    マイク -> スライディングウィンドウ (extra + chunk) -> VCServerClient (RVC v2 / Seed-VC / Beatrice v2)
    -> クロスフェード結合 -> 仮想マイク＆モニター出力
    """

    SAMPLE_RATE = 16000

    def __init__(self, player: AudioOutputPlayer):
        self.server = VCServerClient()
        self.player = player
        self.mic = MicInputCapturer()

        self._running = False
        self._chunk_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=4)
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._context_buf = np.zeros(0, dtype=np.float32)
        self._prev_tail: Optional[np.ndarray] = None

        # パラメータ
        self._threshold_db: float = -38.0
        self._chunk_ms: int = 320
        self._extra_ms: int = 400
        self._crossfade_ms: int = 40
        self._wav_save_enabled: bool = False
        self._wav_save_lock = threading.Lock()
        self._echo_suppress: bool = False

        # コールバック
        self.on_log: Optional[Callable[[str], None]] = None
        self.on_status: Optional[Callable[[str], None]] = None
        self.on_input_level: Optional[Callable[[float], None]] = None
        self.on_infer_done: Optional[Callable[[float, int], None]] = None  # (infer_ms, chunk_ms)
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
        extra_ms: int,
        crossfade_ms: int,
        echo_suppress: bool = False,
    ) -> None:
        self._threshold_db = float(threshold_db)
        self._chunk_ms = max(80, int(chunk_ms))
        self._extra_ms = max(0, int(extra_ms))
        self._crossfade_ms = max(10, min(150, int(crossfade_ms)))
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
                # 遅延蓄積を防ぐため古いチャンクを破棄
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
        self._context_buf = np.zeros(0, dtype=np.float32)
        self._prev_tail = None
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
            self.on_status(f"VC稼働中 ({info.get('engine')} / {info.get('device')})")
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
            self.server.stop()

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
            is_beatrice = self.server.loaded_engine == "beatrice_v2"

            # コンテキスト更新（Beatrice v2 は内部状態持ちのストリーミングなのでチャンクそのまま渡す）
            if is_beatrice:
                if db < self._threshold_db:
                    chunk_to_send = np.zeros_like(chunk)
                else:
                    chunk_to_send = chunk
                try:
                    out, sr_out, ms = self.server.convert(chunk_to_send, self.SAMPLE_RATE)
                except Exception as exc:
                    if self.on_error:
                        self.on_error(f"VC推論エラー: {exc}")
                    continue
                if db < self._threshold_db:
                    continue
            else:
                extra_samples = int(self.SAMPLE_RATE * self._extra_ms / 1000)
                if extra_samples > 0:
                    full_in = np.concatenate([self._context_buf, chunk])
                    self._context_buf = full_in[-extra_samples:]
                else:
                    full_in = chunk

                # ノイズゲート未満なら無音出力＆推論スキップでGPU負荷とノイズを削減
                if db < self._threshold_db:
                    self._prev_tail = None
                    continue

                try:
                    out_full, sr_out, ms = self.server.convert(full_in, self.SAMPLE_RATE)
                except Exception as exc:
                    if self.on_error:
                        self.on_error(f"VC推論エラー: {exc}")
                    continue

                # 末尾の現在チャンク分だけ切り出し＋クロスフェードで継ぎ目ノイズを消す
                out_chunk_len = max(1, int(round(chunk.size * sr_out / self.SAMPLE_RATE)))
                cf_len = max(1, int(round(sr_out * self._crossfade_ms / 1000)))
                if out_full.size > out_chunk_len + cf_len:
                    out = out_full[-(out_chunk_len + cf_len):]
                elif out_full.size > out_chunk_len:
                    out = out_full[-out_chunk_len:]
                else:
                    out = out_full

                if self._prev_tail is not None and out.size > cf_len and self._prev_tail.size >= cf_len:
                    fade_in = np.linspace(0.0, 1.0, cf_len, dtype=np.float32)
                    fade_out = 1.0 - fade_in
                    out[:cf_len] = self._prev_tail[-cf_len:] * fade_out + out[:cf_len] * fade_in
                if out.size > cf_len:
                    self._prev_tail = out[-cf_len:].copy()
                    out = out[:-cf_len]

            if self._running and out.size > 0:
                self.player.enqueue(out, sr_out)
                if self.on_infer_done:
                    self.on_infer_done(ms, self._chunk_ms)

    def test_convert_wav(self, wav_path: Path, load_cfg: dict[str, Any]) -> tuple[Path, float, float]:
        """既存WAVファイルを指定エンジンで変換し、再生＆WAV保存して実測を返す"""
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
        # テストは長すぎるファイルを避けるため最大10秒
        if arr.size > sr * 10:
            arr = arr[: sr * 10]

        out, sr_out, infer_ms = self.server.convert(arr, sr)
        dur_s = float(out.size) / float(sr_out) if sr_out > 0 else 0.0

        self.player.start()
        self.player.enqueue(out, sr_out)

        now = datetime.now()
        day_dir = get_saved_wav_dir() / now.strftime("%Y%m%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        out_path = day_dir / f"vc_{load_cfg.get('engine', 'vc')}_{now.strftime('%H%M%S')}.wav"
        pcm = (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr_out))
            wf.writeframes(pcm.tobytes())
        if self.on_wav_saved:
            self.on_wav_saved(out_path)
        return out_path, infer_ms, dur_s
