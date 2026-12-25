"""リアルタイム VC / RVC (RVC v2 / Seed-VC / Beatrice v2) 定数・パス定義"""
from __future__ import annotations

from pathlib import Path

from app.constants import get_app_base_dir, get_runtime_dir

# VC エンジン選択肢
VC_ENGINES = [
    {
        "id": "rvc_v2",
        "label": "1. RVC v2 (.pth / .index — 定番高品質・GPU)",
        "description": "学習済み RVC v2 モデル (.pth / .index) を CUDA GPU でリアルタイム変換します。",
    },
    {
        "id": "seed_vc",
        "label": "3. Seed-VC (ゼロショット・参照WAV 1本のみ・GPU)",
        "description": "学習不要！Irodori用と同じ参照WAV 1本だけでリアルタイム声質変換を行います。",
    },
    {
        "id": "beatrice_v2",
        "label": "4. Beatrice v2 (VST3ホスト・CPU超軽量 / VRAM 0MB)",
        "description": "公式 Beatrice v2 VST3 プラグインを CPU のみ・超低遅延で直接ホスト変換します。",
    },
]

# RVC v2 F0 ピッチ抽出器選択肢
RVC_F0_METHODS = [
    ("rmvpe", "rmvpe (推奨・高精度＆高速)"),
    ("fcpe", "fcpe (超低遅延・リアルタイム向け)"),
    ("pm", "pm (最軽量CPU・やや粗い)"),
    ("harvest", "harvest (高音質・やや重い)"),
]

BEATRICE_OFFICIAL_URL = "https://prj-beatrice.com/"
SEED_VC_REPO_URL = "https://github.com/Plachtaa/seed-vc.git"


def get_vc_runtime_dir() -> Path:
    return get_runtime_dir() / "vc"


def get_vc_tools_dir() -> Path:
    return get_app_base_dir() / "tools" / "vc"


def get_vc_models_dirs() -> list[Path]:
    """RVC (.pth/.index) モデルの検索先フォルダ（自アプリ配下 + 親ワークスペースの RVC/）"""
    base = get_app_base_dir()
    dirs = [base / "voices" / "rvc"]
    parent_rvc = base.parent / "RVC"
    if parent_rvc.exists():
        dirs.append(parent_rvc)
    return dirs


def get_seed_vc_ref_dirs() -> list[Path]:
    """Seed-VC 参照WAVの検索先フォルダ（voices/・saved_wav/・親ワークスペース）"""
    base = get_app_base_dir()
    dirs = [base / "voices", base / "voices" / "seed_vc", base / "saved_wav"]
    if base.parent.exists():
        dirs.append(base.parent)
    return dirs


def find_beatrice_vst3_candidates() -> list[Path]:
    """Windows 標準 VST3 フォルダおよびアプリ配下から Beatrice v2 VST3 を自動探索"""
    roots = [
        Path(r"C:\Program Files\Common Files\VST3"),
        Path(r"C:\Program Files (x86)\Common Files\VST3"),
        get_app_base_dir() / "voices" / "beatrice",
        get_vc_runtime_dir() / "beatrice",
    ]
    found: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*.vst3"):
            if "beatrice" in p.name.lower():
                key = str(p.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    found.append(p)
    return sorted(found, key=lambda x: x.name.lower())
