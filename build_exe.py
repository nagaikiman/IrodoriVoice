"""単体EXE (IrodoriVoice.exe) ビルドスクリプト (PyInstaller --onefile)"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build() -> None:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        "IrodoriVoice",
        "--paths",
        str(ROOT),
        # 不要な大型ライブラリ（同Python環境に入っているtorch等）を除外して軽量単体EXE化
        "--exclude-module",
        "torch",
        "--exclude-module",
        "torchaudio",
        "--exclude-module",
        "torchvision",
        "--exclude-module",
        "scipy",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "PIL",
        "--exclude-module",
        "cv2",
        "--exclude-module",
        "pandas",
        "--exclude-module",
        "sklearn",
        "--exclude-module",
        "gradio",
        "--exclude-module",
        "gradio_client",
        "--exclude-module",
        "huggingface_hub",
        "--exclude-module",
        "fairseq",
        "--exclude-module",
        "faiss",
        "--exclude-module",
        "librosa",
        "--exclude-module",
        "numba",
        "--exclude-module",
        "llvmlite",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "PyQt5",
        "--exclude-module",
        "PyQt6",
        str(ROOT / "main.py"),
    ]
    print("実行コマンド:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    built_exe = ROOT / "dist" / "IrodoriVoice.exe"
    target_exe = ROOT / "IrodoriVoice.exe"
    if built_exe.exists():
        if target_exe.exists():
            try:
                target_exe.unlink()
            except PermissionError:
                backup = ROOT / "IrodoriVoice_prev.exe"
                if backup.exists():
                    try:
                        backup.unlink()
                    except OSError:
                        pass
                target_exe.rename(backup)
        shutil.copy2(built_exe, target_exe)
        size_mb = target_exe.stat().st_size / (1024 * 1024)
        print(f"\nビルド完了: {target_exe} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    build()
