"""chibi-tts カスタムTTSボイス作成ビルダー (simulacra-inc/chibi-tts add-voice + chibi-runtime GGUF変換)"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from app.constants import (
    build_speech_env,
    get_chibi_data_dir,
    get_chibi_tools_dir,
    get_chibi_voices_dir,
    get_runtime_dir,
)

ProgressCallback = Callable[[str, int], None]
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _run_stream(
    cmd: list[str],
    cwd: Optional[Path] = None,
    env: Optional[dict] = None,
    on_log: Optional[Callable[[str], None]] = None,
) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=CREATE_NO_WINDOW,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.strip()
        if not line:
            continue
        tail.append(line)
        if len(tail) > 30:
            tail.pop(0)
        if on_log:
            on_log(line)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"コマンド失敗 (exit={ret}): {' '.join(cmd[:4])}\n" + "\n".join(tail[-8:]))


class ChibiVoiceTrainer:
    """
    参照音声(10〜30秒のWAV/MP3等)から simulacra-inc/chibi-tts の `add-voice` で
    専用ボイスをファインチューニングし、chibi-runtime 用の超軽量 GGUF (int4/int8) を生成する。
    """

    @staticmethod
    def _find_uv() -> Optional[str]:
        found = shutil.which("uv")
        if found:
            return found
        for cand in (
            Path.home() / ".local" / "bin" / "uv.exe",
            Path.home() / ".cargo" / "bin" / "uv.exe",
        ):
            if cand.exists():
                return str(cand)
        return None

    @classmethod
    def check_prerequisites(cls) -> tuple[bool, str]:
        uv = cls._find_uv()
        git = shutil.which("git")
        missing = []
        if not uv:
            missing.append("uv (https://docs.astral.sh/uv/)")
        if not git:
            missing.append("git")
        if missing:
            return False, f"chibi-tts ボイス作成には {', '.join(missing)} が必要です。"
        return True, "OK"

    def create_chibi_voice(
        self,
        ref_audio: Path,
        voice_name: str,
        quant: str = "q4",
        preview_only: bool = False,
        on_progress: Optional[ProgressCallback] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> Path:
        return self.build_chibi_voice(
            audio_path=ref_audio,
            voice_name=voice_name,
            quant=quant,
            preview_only=preview_only,
            on_progress=on_progress,
            on_log=on_log,
        )

    def build_chibi_voice(
        self,
        audio_path: Path,
        voice_name: str,
        quant: str = "q4",  # "q4" (int4, ~3.1MB) or "q8" (int8, ~5.0MB)
        preview_only: bool = False,
        on_progress: Optional[ProgressCallback] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> Path:
        """
        1. simulacra-inc/chibi-tts & chibi-runtime を tools/chibi/ へセットアップ
        2. base/ (450MB) と chibi-yomi PyTorch チェックポイントを取得
        3. 参照音声を 24kHz mono WAV に変換
        4. `uv run chibi-tts add-voice` でボイス学習
        5. `chibi-runtime/reference/tts/convert.py` で GGUF 変換して voices/chibi/<name>.gguf に保存
        """
        ok, msg = self.check_prerequisites()
        if not ok:
            raise RuntimeError(msg)

        if quant == "int4":
            quant = "q4"
        elif quant == "int8":
            quant = "q8"

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", voice_name.strip()).strip("_").lower()
        if not safe_name:
            safe_name = "custom_voice"

        uv_exe = self._find_uv() or "uv"
        git_exe = shutil.which("git") or "git"

        tools_dir = get_chibi_tools_dir()
        tools_dir.mkdir(parents=True, exist_ok=True)
        tts_repo = tools_dir / "chibi-tts"
        rt_repo = tools_dir / "chibi-runtime"
        train_data = get_chibi_data_dir() / "train_assets"
        base_dir = train_data / "base"
        yomi_pt_dir = train_data / "chibi-yomi-base"
        words_tsv = train_data / "words.tsv"
        work_dir = tools_dir / "work" / safe_name

        # speech.exe を PATH に通し、専用GPU (NVIDIA等) があれば GGML_VK_VISIBLE_DEVICES で優先指定する
        env = build_speech_env()
        env["PATH"] = f"{get_runtime_dir()}{os.pathsep}{env.get('PATH', '')}"
        if "GGML_VK_VISIBLE_DEVICES" not in env:
            try:
                from app.model_manager import ModelManager
                rec_dev = ModelManager().get_recommended_gpu_device()
                m_vk = re.match(r"^Vulkan(\d+)$", rec_dev)
                if m_vk:
                    env["GGML_VK_VISIBLE_DEVICES"] = m_vk.group(1)
            except Exception:
                pass

        # 1. リポジトリ取得
        if not tts_repo.exists():
            if on_progress:
                on_progress("[1/5] simulacra-inc/chibi-tts を取得中...", 5)
            _run_stream(
                [git_exe, "clone", "--depth", "1", "https://github.com/simulacra-inc/chibi-tts.git", str(tts_repo)],
                env=env,
                on_log=on_log,
            )

        # 6GB〜8GB GPU で VRAM 溢れ→PCIeスラッシングを防ぐため、VRAM<10GB時は micro_batch_frames=2250 を自動適用
        ds_py = tts_repo / "src" / "chibi_tts" / "prepare" / "dataset.py"
        if ds_py.exists():
            ds_txt = ds_py.read_text(encoding="utf-8")
            marker = "total_memory < 10 * (1024 ** 3)"
            anchor = '            if default_device() == "cpu":\n                (run.parent / "recipe.json").write_text(json.dumps({"micro_batch_frames": CPU_MICRO_BATCH_FRAMES}))\n                arguments += ["--recipe", run.parent / "recipe.json"]'
            if marker not in ds_txt and anchor in ds_txt:
                patch = (
                    anchor
                    + '\n            else:\n'
                    + '                import torch as _torch\n'
                    + '                if _torch.cuda.is_available() and _torch.cuda.get_device_properties(0).total_memory < 10 * (1024 ** 3):\n'
                    + '                    (run.parent / "recipe.json").write_text(json.dumps({"micro_batch_frames": 2250}))\n'
                    + '                    arguments += ["--recipe", run.parent / "recipe.json"]'
                )
                ds_py.write_text(ds_txt.replace(anchor, patch, 1), encoding="utf-8")

        if not rt_repo.exists():
            if on_progress:
                on_progress("[1/5] simulacra-inc/chibi-runtime を取得中...", 10)
            _run_stream(
                [git_exe, "clone", "--depth", "1", "https://github.com/simulacra-inc/chibi-runtime.git", str(rt_repo)],
                env=env,
                on_log=on_log,
            )

        # 2. uv 環境同期（NVIDIA GPUがあれば CUDA版 PyTorch を導入して高速化）
        if not (tts_repo / ".venv").exists():
            if on_progress:
                on_progress("[2/5] chibi-tts 学習環境 (uv sync --extra data) を構築中...", 18)
            _run_stream([uv_exe, "sync", "--extra", "data"], cwd=tts_repo, env=env, on_log=on_log)
            if shutil.which("nvidia-smi"):
                if on_progress:
                    on_progress("[2/5] NVIDIA GPU向けに CUDA版 PyTorch を導入中...", 22)
                _run_stream(
                    [
                        uv_exe, "pip", "install",
                        "--python", str(tts_repo / ".venv" / "Scripts" / "python.exe"),
                        "--reinstall", "torch", "torchaudio",
                        "--index-url", "https://download.pytorch.org/whl/cu128",
                    ],
                    cwd=tts_repo,
                    env=env,
                    on_log=on_log,
                )

        # 3. 学習用ベースモデル(450MB) と chibi-yomi PyTorch チェックポイント取得
        train_data.mkdir(parents=True, exist_ok=True)
        if not (base_dir / "last.pt").exists():
            if on_progress:
                on_progress("[3/5] chibi-tts 学習用ベースモデル (約450MB) をダウンロード中...", 28)
            _run_stream(
                [
                    uv_exe, "run", "hf", "download",
                    "simulacra-inc/chibi-tts", "--include", "base/*",
                    "--local-dir", str(train_data),
                ],
                cwd=tts_repo,
                env=env,
                on_log=on_log,
            )

        if not (yomi_pt_dir / "model.safetensors").exists():
            if on_progress:
                on_progress("[3/5] chibi-yomi チェックポイントと辞書をダウンロード中...", 38)
            _run_stream(
                [
                    uv_exe, "run", "hf", "download",
                    "simulacra-inc/chibi-yomi", "model.safetensors", "config.json",
                    "--local-dir", str(yomi_pt_dir),
                ],
                cwd=tts_repo,
                env=env,
                on_log=on_log,
            )
            _run_stream(
                [
                    uv_exe, "run", "hf", "download",
                    "simulacra-inc/chibi-yomi", "words.tsv",
                    "--local-dir", str(train_data),
                ],
                cwd=tts_repo,
                env=env,
                on_log=on_log,
            )

        # 4. 参照音声を WAV (24kHz mono, 最大25秒) へ整形して add-voice 実行
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_wav = Path(tmpdir) / f"{safe_name}.wav"
            if audio_path.suffix.lower() == ".wav":
                shutil.copy2(audio_path, ref_wav)
            else:
                ffmpeg = shutil.which("ffmpeg")
                if not ffmpeg:
                    raise RuntimeError("WAV以外の音声変換には ffmpeg が必要です。WAVファイルを選択してください。")
                _run_stream(
                    [ffmpeg, "-y", "-i", str(audio_path), "-ac", "1", "-ar", "24000", "-t", "25", str(ref_wav)],
                    env=env,
                    on_log=on_log,
                )

            if on_progress:
                step_txt = (
                    "[4/5] 試聴用2文を生成中 (--stop-after reference)..."
                    if preview_only
                    else f"[4/5] chibi-tts ボイス「{safe_name}」を学習中（教師700文生成＋ファインチューニング）..."
                )
                on_progress(step_txt, 50)

            cmd = [
                uv_exe, "run", "--no-sync", "chibi-tts", "add-voice",
                "--voice", safe_name,
                "--reference", str(ref_wav),
                "--base", str(base_dir),
                "--work", str(work_dir),
                "--yomi", str(yomi_pt_dir),
                "--yomi-words", str(words_tsv),
            ]
            if preview_only:
                cmd.extend(["--stop-after", "reference"])

            # 中断された未完了の run/ があると FileExistsError になるため、未完了ならクリアして再開
            run_dir = work_dir / "run"
            if run_dir.exists() and not (run_dir / "model.safetensors").exists() and not (work_dir / "model" / "model.safetensors").exists():
                shutil.rmtree(run_dir, ignore_errors=True)

            _run_stream(cmd, cwd=tts_repo, env=env, on_log=on_log)

        if preview_only:
            if on_progress:
                on_progress("試聴サンプルの生成が完了しました", 100)
            return work_dir

        # 5. 学習済みチェックポイントを chibi-runtime 用 GGUF へ変換
        ckpt_dir = work_dir / "model"
        if not ckpt_dir.exists():
            # runs/ 配下等に出力された場合のフォールバック探索
            found = list(work_dir.rglob("model.safetensors"))
            if not found:
                raise RuntimeError(f"学習済みチェックポイントが見つかりません: {work_dir}")
            ckpt_dir = found[0].parent

        out_dir = get_chibi_voices_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "int4" if quant == "q4" else "int8"
        out_gguf = out_dir / f"{safe_name}-{suffix}.gguf"

        if on_progress:
            on_progress(f"[5/5] GGUF ({suffix}) へ変換中: {out_gguf.name} ...", 88)

        conv_dir = rt_repo / "reference" / "tts"
        _run_stream(
            [uv_exe, "run", "python", "convert.py", str(ckpt_dir), str(out_gguf), "--weights", quant],
            cwd=conv_dir,
            env=env,
            on_log=on_log,
        )

        if on_progress:
            on_progress(f"chibi用TTSボイス作成完了: {out_gguf.name}", 100)
        return out_gguf
