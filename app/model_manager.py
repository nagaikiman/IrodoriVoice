"""ランタイム(speech.cpp)・モデル(RDD2/ASR/VAD)・カスタムTTSボイスの管理"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from app.chibi_server_template import CHIBI_SERVER_MJS
from app.constants import (
    CHIBI_BUILTIN_VOICES,
    CHIBI_MODEL_FILES,
    SPEECH_CPP_WINDOWS_ZIP_URL,
    VAD_MODEL_ID,
    build_speech_env,
    get_chibi_data_dir,
    get_chibi_runtime_dir,
    get_chibi_voices_dir,
    get_runtime_dir,
    get_speech_exe_path,
    get_voices_dir,
    is_chibi_model,
)

ProgressCallback = Callable[[str, int], None]  # (message, percent 0-100 or -1)

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


@dataclass
class VoiceEntry:
    id: str  # "voice:<stem>" or "caption:<id>"
    name: str
    path: Optional[Path] = None
    caption: str = ""

    @property
    def is_file_voice(self) -> bool:
        return self.path is not None


@dataclass
class ComputeDevice:
    id: str  # "auto", "Vulkan1", "Vulkan0", "CPU" など
    label: str


class ModelManager:
    """speech.cpp ランタイム・GGUFモデル・ボイスファイルのダウンロードと管理"""

    def is_runtime_ready(self) -> bool:
        exe = get_speech_exe_path()
        return exe.exists() and (get_runtime_dir() / "ggml.dll").exists()

    def is_node_available(self) -> bool:
        return shutil.which("node") is not None

    def is_chibi_runtime_ready(self, require_mecari: bool = False) -> bool:
        cdir = get_chibi_runtime_dir()
        base_ok = (
            self.is_node_available()
            and (cdir / "chibi_server.mjs").exists()
            and (cdir / "node_modules" / "chibi-runtime").exists()
        )
        if not base_ok:
            return False
        if require_mecari:
            return (cdir / "node_modules" / "chibi-runtime-mecari").exists()
        return True

    def ensure_chibi_runtime(
        self,
        force: bool = False,
        include_mecari: bool = True,
        on_progress: Optional[ProgressCallback] = None,
    ) -> None:
        """runtime/chibi/ に chibi_server.mjs と npm パッケージ (chibi-runtime / chibi-runtime-mecari) を整備"""
        if not self.is_node_available():
            raise RuntimeError(
                "chibi-tts / chibi-asr の実行には Node.js (v22以上) が必要です。\n"
                "https://nodejs.org/ からインストールしてください。"
            )
        cdir = get_chibi_runtime_dir()
        cdir.mkdir(parents=True, exist_ok=True)
        # サーバー本体は常に最新テンプレートで同期
        server_js = cdir / "chibi_server.mjs"
        if force or not server_js.exists() or server_js.read_text(encoding="utf-8", errors="ignore") != CHIBI_SERVER_MJS:
            server_js.write_text(CHIBI_SERVER_MJS, encoding="utf-8")

        pkg_json = cdir / "package.json"
        if not pkg_json.exists():
            pkg_json.write_text(
                '{\n  "name": "irodorivoice-chibi-runtime",\n  "private": true,\n  "type": "module"\n}\n',
                encoding="utf-8",
            )

        need_install = force or not self.is_chibi_runtime_ready(require_mecari=include_mecari)
        if not need_install:
            return

        npm = shutil.which("npm.cmd") or shutil.which("npm")
        if not npm:
            raise RuntimeError("npm が見つかりません。Node.js (v22以上) をインストールしてください。")

        pkgs = ["chibi-runtime"]
        if include_mecari:
            pkgs.append("chibi-runtime-mecari")

        if on_progress:
            on_progress(f"chibi-runtime ({', '.join(pkgs)}) をインストール中...", 15)

        proc = subprocess.run(
            [npm, "install", *pkgs, "--no-audit", "--no-fund"],
            cwd=str(cdir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"chibi-runtime のインストールに失敗しました:\n{proc.stderr[-500:]}")
        if on_progress:
            on_progress("chibi-runtime の準備が完了しました", 100)

    def get_chibi_file_path(self, key: str) -> Path:
        info = CHIBI_MODEL_FILES[key]
        return get_chibi_data_dir() / info["filename"]

    def _required_chibi_keys_for_model(self, model_id: str, chibi_reader: str = "mecari") -> list[str]:
        if model_id.startswith("chibi-tts:"):
            keys = [model_id]
            if chibi_reader == "mecari":
                keys.append("mecari:model")
            else:
                keys.extend(["chibi-yomi:int4", "chibi-yomi:words"])
            return keys
        if model_id.startswith("chibi-asr:"):
            return [model_id]
        return []

    def is_chibi_model_fetched(self, model_id: str, chibi_reader: str = "mecari") -> bool:
        keys = self._required_chibi_keys_for_model(model_id, chibi_reader=chibi_reader)
        if not keys:
            return False
        for k in keys:
            p = self.get_chibi_file_path(k)
            expected = int(CHIBI_MODEL_FILES[k].get("size", 0))
            if not p.exists() or (expected > 0 and p.stat().st_size < expected * 0.95):
                return False
        return True

    def download_chibi_file(
        self,
        key: str,
        force_redownload: bool = False,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Path:
        info = CHIBI_MODEL_FILES[key]
        dst = self.get_chibi_file_path(key)
        expected = int(info.get("size", 0))
        if not force_redownload and dst.exists() and (expected == 0 or dst.stat().st_size >= expected * 0.95):
            if on_progress:
                on_progress(f"取得済みを確認: {key}", 100)
            return dst

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_suffix(dst.suffix + ".part")
        if on_progress:
            on_progress(f"chibi モデル取得中: {key} ...", 0)

        req = urllib.request.Request(
            info["url"],
            headers={"User-Agent": "IrodoriVoice/1.1"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            total = int(resp.headers.get("Content-Length") or expected or 0)
            downloaded = 0
            chunk_size = 256 * 1024
            with open(tmp_dst, "wb") as f:
                while True:
                    buf = resp.read(chunk_size)
                    if not buf:
                        break
                    f.write(buf)
                    downloaded += len(buf)
                    if on_progress and total > 0:
                        pct = min(99, int(downloaded * 100 / total))
                        mb_done = downloaded / (1024 * 1024)
                        mb_tot = total / (1024 * 1024)
                        on_progress(f"[{key}] {mb_done:.1f} / {mb_tot:.1f} MB ({pct}%)", pct)

        tmp_dst.replace(dst)
        if on_progress:
            on_progress(f"取得完了: {key}", 100)
        return dst

    def ensure_runtime(
        self,
        force: bool = False,
        on_progress: Optional[ProgressCallback] = None,
    ) -> None:
        """speech.exe 一式が無ければ（またはforce=Trueなら）同じフォルダの runtime/ に取得する"""
        if self.is_runtime_ready() and not force:
            return

        runtime_dir = get_runtime_dir()
        runtime_dir.mkdir(parents=True, exist_ok=True)

        if on_progress:
            on_progress("speech.cpp ランタイムをダウンロード中...", 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "speech_runtime.zip"
            req = urllib.request.Request(
                SPEECH_CPP_WINDOWS_ZIP_URL,
                headers={"User-Agent": "IrodoriVoice/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                chunk_size = 256 * 1024
                with open(zip_path, "wb") as f:
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        f.write(buf)
                        downloaded += len(buf)
                        if on_progress and total > 0:
                            pct = min(99, int(downloaded * 100 / total))
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = total / (1024 * 1024)
                            on_progress(
                                f"ランタイム取得中: {mb_done:.1f} / {mb_tot:.1f} MB ({pct}%)",
                                pct,
                            )

            if on_progress:
                on_progress("ランタイムを展開中...", 95)

            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(runtime_dir)

        if on_progress:
            on_progress("ランタイムの準備が完了しました", 100)

    def get_fetched_models(self) -> dict[str, bool]:
        """speech models の出力から各モデルのダウンロード済み状態を取得"""
        result: dict[str, bool] = {}
        if not self.is_runtime_ready():
            return result
        try:
            proc = subprocess.run(
                [str(get_speech_exe_path()), "models"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=build_speech_env(),
                creationflags=CREATE_NO_WINDOW,
                timeout=15,
            )
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3] in ("yes", "no"):
                    result[parts[0]] = parts[3] == "yes"
                elif len(parts) >= 6 and parts[4] in ("yes", "no"):
                    # 例: "1.76 GB" が2トークンに分かれるため parts[4] が yes/no
                    result[parts[0]] = parts[4] == "yes"
        except Exception:
            pass
        return result

    def is_model_fetched(self, model_id: str) -> bool:
        return self.get_fetched_models().get(model_id, False)

    def list_compute_devices(self) -> list[ComputeDevice]:
        """利用可能な推論デバイス (Vulkan GPU / CPU) 一覧を取得"""
        devices = [ComputeDevice("auto", "自動 (推奨GPUを自動選択)")]
        if not self.is_runtime_ready():
            return devices
        try:
            proc = subprocess.run(
                [str(get_speech_exe_path()), "devices"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=build_speech_env(),
                creationflags=CREATE_NO_WINDOW,
                timeout=10,
            )
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 2)
                if len(parts) >= 3:
                    dev_id = parts[0]
                    kind = parts[1]
                    desc = parts[2]
                    devices.append(ComputeDevice(dev_id, f"{dev_id} ({kind}) - {desc}"))
        except Exception:
            pass
        return devices

    def get_recommended_gpu_device(self) -> str:
        """専用GPU (gpu, NVIDIA等) があればそのデバイスIDを返す"""
        devs = self.list_compute_devices()
        for d in devs:
            if "(gpu)" in d.label:
                return d.id
        for d in devs:
            if "(igpu)" in d.label:
                return d.id
        return "auto"

    def remove_model(self, model_id: str) -> None:
        if not self.is_runtime_ready():
            return
        subprocess.run(
            [str(get_speech_exe_path()), "rm", model_id],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=build_speech_env(),
            creationflags=CREATE_NO_WINDOW,
            timeout=60,
        )

    def pull_model(
        self,
        model_id: str,
        force_redownload: bool = False,
        on_progress: Optional[ProgressCallback] = None,
    ) -> str:
        """モデルをダウンロード（force_redownload=True なら既存削除して再取得）"""
        self.ensure_runtime(on_progress=on_progress)

        if force_redownload and self.is_model_fetched(model_id):
            if on_progress:
                on_progress(f"既存モデルを削除して再取得します: {model_id}", 0)
            self.remove_model(model_id)

        if on_progress:
            on_progress(f"モデル取得中: {model_id} ...", 0)

        proc = subprocess.Popen(
            [str(get_speech_exe_path()), "pull", model_id],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=build_speech_env(),
            creationflags=CREATE_NO_WINDOW,
        )

        pct_pattern = re.compile(r"(\d+)%")
        last_err_lines: list[str] = []
        assert proc.stderr is not None
        for raw_line in proc.stderr:
            line = raw_line.strip()
            if not line:
                continue
            last_err_lines.append(line)
            if len(last_err_lines) > 20:
                last_err_lines.pop(0)
            m = pct_pattern.search(line)
            pct = int(m.group(1)) if m else -1
            if on_progress:
                on_progress(f"[{model_id}] {line}", pct)

        stdout_text = proc.stdout.read().strip() if proc.stdout else ""
        ret = proc.wait()
        if ret != 0:
            err_tail = "\n".join(last_err_lines[-5:])
            raise RuntimeError(f"モデル {model_id} の取得に失敗しました (exit={ret}):\n{err_tail}")

        if on_progress:
            on_progress(f"取得完了: {model_id}", 100)
        return stdout_text

    def ensure_all_required(
        self,
        tts_model: str,
        asr_model: str,
        force_redownload: bool = False,
        chibi_reader: str = "mecari",
        on_progress: Optional[ProgressCallback] = None,
    ) -> None:
        """選択中のエンジン (speech.cpp / chibi-runtime) に必要なランタイムとモデルを一括取得/再取得"""
        use_speech_tts = not is_chibi_model(tts_model)
        use_speech_asr = not is_chibi_model(asr_model)
        use_chibi_tts = is_chibi_model(tts_model)
        use_chibi_asr = is_chibi_model(asr_model)

        if use_speech_tts or use_speech_asr:
            self.ensure_runtime(force=False, on_progress=on_progress)
            fetched = self.get_fetched_models()
            speech_targets: list[str] = [VAD_MODEL_ID]
            if use_speech_asr:
                speech_targets.append(asr_model)
            if use_speech_tts:
                speech_targets.append(tts_model)
            for model_id in speech_targets:
                need = force_redownload or (not fetched.get(model_id, False))
                if need:
                    self.pull_model(
                        model_id,
                        force_redownload=force_redownload,
                        on_progress=on_progress,
                    )
                elif on_progress:
                    on_progress(f"取得済みを確認: {model_id}", 100)

        if use_chibi_tts or use_chibi_asr:
            need_mecari = use_chibi_tts and (chibi_reader == "mecari")
            self.ensure_chibi_runtime(
                force=force_redownload,
                include_mecari=need_mecari,
                on_progress=on_progress,
            )
            chibi_keys: list[str] = []
            if use_chibi_tts:
                chibi_keys.extend(self._required_chibi_keys_for_model(tts_model, chibi_reader=chibi_reader))
            if use_chibi_asr:
                chibi_keys.extend(self._required_chibi_keys_for_model(asr_model, chibi_reader=chibi_reader))
            for k in chibi_keys:
                self.download_chibi_file(k, force_redownload=force_redownload, on_progress=on_progress)

    def list_chibi_voices(self) -> list[VoiceEntry]:
        """chibi-tts 用ボイス一覧（標準 mio/yamato + voices/chibi/*.gguf カスタムボイス）"""
        chibi_dir = get_chibi_voices_dir()
        chibi_dir.mkdir(parents=True, exist_ok=True)
        entries: list[VoiceEntry] = []
        for p in sorted(chibi_dir.glob("*.gguf")):
            stem = p.stem
            entries.append(
                VoiceEntry(
                    id=f"chibi_file:{stem}",
                    name=f"chibiカスタム: {stem} (.gguf / CPU)",
                    path=p,
                )
            )
        for v in CHIBI_BUILTIN_VOICES:
            entries.append(
                VoiceEntry(
                    id=v["id"],
                    name=v["name"],
                    path=None,
                )
            )
        return entries

    def list_custom_voices(self) -> list[VoiceEntry]:
        """voices/ フォルダ内の .voice.gguf と .wav を列挙"""
        voices_dir = get_voices_dir()
        voices_dir.mkdir(parents=True, exist_ok=True)

        entries: list[VoiceEntry] = []
        seen_stems: set[str] = set()

        # .voice.gguf を優先（事前エンコード済みで高速）
        for p in sorted(voices_dir.glob("*.voice.gguf")):
            stem = p.name[:-len(".voice.gguf")]
            seen_stems.add(stem.lower())
            entries.append(
                VoiceEntry(
                    id=f"voice:{stem}",
                    name=f"登録ボイス: {stem} (.voice.gguf / 高速)",
                    path=p,
                )
            )

        # 未変換の .wav があればそれも表示
        for p in sorted(voices_dir.glob("*.wav")):
            stem = p.stem
            if stem.lower() in seen_stems:
                continue
            entries.append(
                VoiceEntry(
                    id=f"voice:{stem}",
                    name=f"参照WAV: {stem} (.wav)",
                    path=p,
                )
            )
        return entries

    def create_voice_from_audio(
        self,
        audio_paths: list[Path],
        voice_name: str,
        tts_model: str,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Path:
        """WAV/MP3等の音声ファイルから Irodori-TTS 用 .voice.gguf を生成する"""
        if not audio_paths:
            raise ValueError("音声ファイルが指定されていません")
        safe_name = re.sub(r'[\\/:*?"<>|\s]+', "_", voice_name.strip())
        if not safe_name:
            raise ValueError("ボイス名を入力してください")

        self.ensure_runtime(on_progress=on_progress)
        voices_dir = get_voices_dir()
        voices_dir.mkdir(parents=True, exist_ok=True)
        out_path = voices_dir / f"{safe_name}.voice.gguf"

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_args: list[str] = []
            for idx, src in enumerate(audio_paths):
                if src.suffix.lower() == ".wav":
                    wav_args.append(str(src))
                else:
                    # MP3/FLAC/M4A 等は ffmpeg で 48kHz mono WAV に変換
                    ffmpeg = shutil.which("ffmpeg")
                    if not ffmpeg:
                        raise RuntimeError(
                            f"WAV以外のファイル ({src.name}) の変換には ffmpeg が必要です。"
                            "WAVファイルを選択するか、ffmpegをインストールしてください。"
                        )
                    if on_progress:
                        on_progress(f"WAVへ変換中: {src.name}", 20)
                    tmp_wav = Path(tmpdir) / f"ref_{idx}.wav"
                    conv = subprocess.run(
                        [
                            ffmpeg,
                            "-y",
                            "-i",
                            str(src),
                            "-ac",
                            "1",
                            "-ar",
                            "48000",
                            "-t",
                            "12",  # 参照音声は10〜12秒程度が速度とクローン品質の最適点
                            str(tmp_wav),
                        ],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=CREATE_NO_WINDOW,
                        timeout=60,
                    )
                    if conv.returncode != 0:
                        raise RuntimeError(f"音声変換に失敗しました: {conv.stderr[-300:]}")
                    wav_args.append(str(tmp_wav))

            if on_progress:
                on_progress(f"TTSボイスを作成中 ({safe_name}.voice.gguf)...", 50)

            cmd = [
                str(get_speech_exe_path()),
                "voice",
                tts_model,
                *wav_args,
                str(out_path),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=build_speech_env(),
                creationflags=CREATE_NO_WINDOW,
                timeout=180,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ボイス作成に失敗しました (exit={proc.returncode}):\n{proc.stderr}"
                )

        if on_progress:
            on_progress(f"ボイス作成完了: {out_path.name}", 100)
        return out_path
