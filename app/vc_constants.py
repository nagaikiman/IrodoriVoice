"""リアルタイム VC (Beatrice v2 VST3 直接ホスト) 定数・パス自動探索"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from app.constants import get_app_base_dir, get_runtime_dir

BEATRICE_OFFICIAL_URL = "https://prj-beatrice.com/"
BEATRICE_SAMPLE_RATE = 48000


def get_vc_runtime_dir() -> Path:
    return get_runtime_dir() / "vc"


def resolve_beatrice_vst3_path(path: Path) -> Optional[Path]:
    """
    Beatrice v2 の .vst3 バンドルフォルダまたは DLL 実体ファイルを受け取り、
    pedalboard.load_plugin() が確実にロードできる実体 .vst3 ファイルパスへ解決する。
    """
    if not path.exists():
        return None
    if path.is_file() and path.suffix.lower() == ".vst3":
        return path
    if path.is_dir():
        win_dir = path / "Contents" / "x86_64-win"
        if win_dir.is_dir():
            for f in sorted(win_dir.glob("*.vst3")):
                if f.is_file():
                    return f
        for f in sorted(path.rglob("*.vst3")):
            if f.is_file():
                return f
    return None


def find_beatrice_vst3_candidates() -> list[Path]:
    """アプリ配下 (voices/ 全体含む) および Windows 標準 VST3 フォルダから Beatrice v2 .vst3 を自動探索"""
    base = get_app_base_dir()
    roots = [
        base / "voices",
        get_vc_runtime_dir() / "beatrice",
        Path(r"C:\Program Files\Common Files\VST3"),
        Path(r"C:\Program Files (x86)\Common Files\VST3"),
    ]
    found: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        if not r.exists():
            continue
        for p in sorted(r.rglob("*.vst3")):
            if "beatrice" not in p.name.lower():
                continue
            resolved = resolve_beatrice_vst3_path(p)
            if not resolved:
                continue
            key = str(resolved.resolve()).lower()
            if key not in seen:
                seen.add(key)
                found.append(resolved)
    return found


def is_beatrice_model_toml(toml_path: Path) -> bool:
    """Beatrice v2 モデル定義 .toml かどうかを軽量チェック"""
    if not toml_path.is_file() or toml_path.suffix.lower() != ".toml":
        return False
    try:
        head = toml_path.read_text(encoding="utf-8", errors="ignore")[:4096]
        return "[model]" in head and "[voice." in head
    except Exception:
        return False


def find_beatrice_model_toml_candidates(vst3_path: Optional[Path] = None) -> list[Path]:
    """Beatrice v2 モデル定義 .toml を .vst3 周辺および voices/ 配下から自動探索"""
    roots: list[Path] = []
    if vst3_path is not None and vst3_path.exists():
        # Contents/x86_64-win/foo.vst3 の場合はバンドル親の親（展開ルート）を優先探索
        cur = vst3_path.parent
        for _ in range(4):
            if cur.name.lower() in ("x86_64-win", "contents") or cur.suffix.lower() == ".vst3":
                cur = cur.parent
            else:
                break
        roots.append(cur)

    base = get_app_base_dir()
    roots.extend([
        base / "voices",
        get_vc_runtime_dir() / "beatrice",
    ])

    found: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        if not r.exists():
            continue
        for p in sorted(r.rglob("*.toml")):
            if p.name.startswith("._") or "__macosx" in str(p).lower():
                continue
            key = str(p.resolve()).lower()
            if key in seen:
                continue
            if is_beatrice_model_toml(p):
                seen.add(key)
                found.append(p)
    return found


def parse_beatrice_toml_voices(toml_path: Path) -> list[tuple[int, str]]:
    """Beatrice v2 モデル .toml から (voice_id, name) 一覧を抽出する"""
    voices: list[tuple[int, str]] = []
    if not toml_path or not toml_path.is_file():
        return voices
    try:
        text = toml_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return voices

    cur_id: Optional[int] = None
    cur_name: Optional[str] = None
    sec_re = re.compile(r"^\s*\[voice\.(\d+)\]\s*$")
    any_sec_re = re.compile(r"^\s*\[.+\]\s*$")
    name_re = re.compile(r'^\s*name\s*=\s*"([^"]*)"')

    for line in text.splitlines():
        m_sec = sec_re.match(line)
        if m_sec:
            if cur_id is not None:
                voices.append((cur_id, cur_name or f"Voice {cur_id}"))
            cur_id = int(m_sec.group(1))
            cur_name = None
            continue
        if any_sec_re.match(line):
            if cur_id is not None:
                voices.append((cur_id, cur_name or f"Voice {cur_id}"))
                cur_id = None
                cur_name = None
            continue
        if cur_id is not None and cur_name is None:
            m_name = name_re.match(line)
            if m_name:
                cur_name = m_name.group(1).strip()

    if cur_id is not None:
        voices.append((cur_id, cur_name or f"Voice {cur_id}"))
    return voices
