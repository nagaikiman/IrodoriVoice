"""設定の読み込み・保存管理"""
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from app.constants import get_config_path

DEFAULT_CONFIG: dict[str, Any] = {
    "devices": {
        "input_mic_id": "__os_default_input__",
        "output_mic_id": "",
        "monitor_speaker_id": "__os_default_output__",
        "monitor_enabled": True,
        "output_gain": 1.0,
        "monitor_gain": 1.0,
    },
    "models": {
        "preset": "recommended_gpu",
        "tts_model": "irodori-tts-v5-pdd2",
        "asr_model": "haas-ja-v1.5",
        "chibi_reader": "mecari",
        "codec_decoder": "w384-48k",
        "tts_device": "",
        "asr_device": "",
    },
    "tts": {
        "selected_voice": "",
        "custom_caption": "明るく澄んだ声の若い女性",
        "instructions": "",
        "speed": 1.0,
    },
    "vad": {
        "threshold_db": -38.0,
        "min_silence_ms": 220,
        "speech_pad_ms": 260,
        "min_speech_ms": 180,
        "max_speech_s": 3.5,
    },
    "vc": {
        "engine": "rvc_v2",
        "rvc_model_path": "",
        "rvc_index_path": "",
        "rvc_f0_method": "rmvpe",
        "rvc_index_rate": 0.5,
        "rvc_protect": 0.33,
        "rvc_rms_mix_rate": 0.25,
        "seed_vc_ref_path": "",
        "seed_vc_steps": 10,
        "seed_vc_cfg_rate": 0.7,
        "seed_vc_auto_f0": True,
        "beatrice_vst3_path": "",
        "beatrice_speaker_id": 0,
        "beatrice_formant": 0.0,
        "pitch_shift": 0,
        "chunk_ms": 320,
        "extra_ms": 400,
        "crossfade_ms": 40,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


class ConfigManager:
    """JSON設定ファイル管理"""

    def __init__(self, path: Path | None = None):
        self._path = path or get_config_path()
        self._data = deepcopy(DEFAULT_CONFIG)
        self.load()

    def load(self) -> None:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = _deep_merge(DEFAULT_CONFIG, raw)
            except Exception:
                self._data = deepcopy(DEFAULT_CONFIG)

    def save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def get(self, dotted_key: str, default: Any = None) -> Any:
        cur: Any = self._data
        for part in dotted_key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    def set(self, dotted_key: str, value: Any, autosave: bool = True) -> None:
        parts = dotted_key.split(".")
        cur = self._data
        for part in parts[:-1]:
            if part not in cur or not isinstance(cur[part], dict):
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = value
        if autosave:
            self.save()
