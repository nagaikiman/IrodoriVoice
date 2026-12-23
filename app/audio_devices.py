"""
オーディオデバイスの検出・選択管理 (sounddevice)
- 重複や不要ドライバ (MME / DirectSound / WDM-KS / サウンドマッパー / CABLE In 16ch 等) を排除し、
  Windows WASAPI の実デバイスのみをクリーンに1つずつ表示する。
- USB / Bluetooth ヘッドセットの抜き差しを即座に反映する PortAudio 再初期化機能を備える。
- Windows の「現在使っている既定デバイス」を自動検出して ★ マーク表示＆優先選択する。
"""
from dataclasses import dataclass
from typing import Optional
import sounddevice as sd


DEFAULT_INPUT_ID = "__os_default_input__"
DEFAULT_OUTPUT_ID = "__os_default_output__"


@dataclass
class AudioDevice:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    hostapi: int
    hostapi_name: str
    is_os_default: bool = False

    @property
    def is_input(self) -> bool:
        return self.max_input_channels > 0

    @property
    def is_output(self) -> bool:
        return self.max_output_channels > 0

    @property
    def display_name(self) -> str:
        prefix = "★ [現在使用中/既定] " if self.is_os_default else ""
        return f"{prefix}{self.name}"

    @property
    def device_id(self) -> str:
        return f"{self.name}|{self.hostapi_name}"


class AudioDeviceManager:
    """入力マイク・仮想マイク出力・モニター出力のクリーンなデバイス管理"""

    def __init__(self):
        self._input_devices: list[AudioDevice] = []
        self._output_devices: list[AudioDevice] = []
        self.refresh(reinit_portaudio=False)

    @staticmethod
    def _get_os_default_name_prefix(kind: str) -> str:
        """Windows 既定の入出力デバイス名（MME 31文字切り詰め考慮で先頭20文字比較用）を取得"""
        try:
            dev = sd.query_devices(kind=kind)
            if isinstance(dev, dict):
                name = str(dev.get("name", "")).strip()
                if name and "サウンド マッパー" not in name and "Primary" not in name:
                    return name[:22].lower()
        except Exception:
            pass
        return ""

    @staticmethod
    def _is_noise_device(name: str) -> bool:
        """一覧を汚す仮想サブデバイス・システムダミーデバイスを除外"""
        low = name.lower()
        ignore_keywords = (
            "microsoft サウンド マッパー",
            "microsoft sound mapper",
            "プライマリ サウンド",
            "primary sound",
            "cable in 16ch",
        )
        return any(k in low for k in ignore_keywords)

    @staticmethod
    def _is_virtual_mic_output(name: str) -> bool:
        low = name.lower()
        return any(k in low for k in ("cable input", "vb-audio", "voicemeeter", "virtual"))

    def refresh(self, reinit_portaudio: bool = False) -> None:
        """
        デバイス一覧を更新する。
        reinit_portaudio=True のときは PortAudio を再初期化し、後から接続した USB ヘッドセット等も確実に検出する。
        ※ 呼び出し側でアクティブなストリームを閉じてから reinit_portaudio=True で呼ぶこと。
        """
        if reinit_portaudio:
            try:
                sd._terminate()
                sd._initialize()
            except Exception:
                pass

        self._input_devices.clear()
        self._output_devices.clear()
        try:
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
        except Exception:
            return

        def_in_prefix = self._get_os_default_name_prefix("input")
        def_out_prefix = self._get_os_default_name_prefix("output")

        # Windows WASAPI のみを抽出（フル名称・低遅延・重複なし）
        target_api = "Windows WASAPI"
        has_wasapi = any(
            h.get("name") == target_api for h in hostapis
        )

        inputs: list[AudioDevice] = []
        outputs: list[AudioDevice] = []

        for idx, dev in enumerate(devices):
            api_name = hostapis[dev["hostapi"]]["name"] if dev["hostapi"] < len(hostapis) else ""
            if has_wasapi and api_name != target_api:
                continue
            if not has_wasapi and "MME" not in api_name:
                continue

            name = str(dev["name"]).strip()
            if self._is_noise_device(name):
                continue

            in_ch = int(dev["max_input_channels"])
            out_ch = int(dev["max_output_channels"])

            if in_ch > 0:
                is_def = bool(def_in_prefix and name.lower().startswith(def_in_prefix))
                inputs.append(
                    AudioDevice(
                        index=idx,
                        name=name,
                        max_input_channels=in_ch,
                        max_output_channels=out_ch,
                        default_samplerate=float(dev["default_samplerate"]),
                        hostapi=int(dev["hostapi"]),
                        hostapi_name=api_name,
                        is_os_default=is_def,
                    )
                )

            if out_ch > 0:
                is_def = bool(def_out_prefix and name.lower().startswith(def_out_prefix))
                outputs.append(
                    AudioDevice(
                        index=idx,
                        name=name,
                        max_input_channels=in_ch,
                        max_output_channels=out_ch,
                        default_samplerate=float(dev["default_samplerate"]),
                        hostapi=int(dev["hostapi"]),
                        hostapi_name=api_name,
                        is_os_default=is_def,
                    )
                )

        # 入力マイク並び順: 1. Windows既定マイク -> 2. 実マイク(非CABLE) -> 3. CABLE Output
        self._input_devices = sorted(
            inputs,
            key=lambda d: (
                0 if d.is_os_default else 1,
                1 if "cable" in d.name.lower() else 0,
                d.name.lower(),
            ),
        )
        # 出力デバイス並び順: 1. Windows既定 -> 2. 仮想マイク -> 3. その他
        self._output_devices = sorted(
            outputs,
            key=lambda d: (
                0 if d.is_os_default else 1,
                0 if self._is_virtual_mic_output(d.name) else 1,
                d.name.lower(),
            ),
        )

    def get_input_devices(self) -> list[AudioDevice]:
        return list(self._input_devices)

    def get_output_devices(self) -> list[AudioDevice]:
        return list(self._output_devices)

    def get_os_default_input(self) -> Optional[AudioDevice]:
        for d in self._input_devices:
            if d.is_os_default:
                return d
        return self.get_recommended_input()

    def get_os_default_output(self) -> Optional[AudioDevice]:
        for d in self._output_devices:
            if d.is_os_default:
                return d
        return self.get_recommended_monitor_output()

    def find_by_id(self, device_id: str, is_input: bool) -> Optional[AudioDevice]:
        if not device_id:
            return None
        if is_input and device_id == DEFAULT_INPUT_ID:
            return self.get_os_default_input()
        if not is_input and device_id == DEFAULT_OUTPUT_ID:
            return self.get_os_default_output()
        pool = self._input_devices if is_input else self._output_devices
        for d in pool:
            if d.device_id == device_id:
                return d
        name_only = device_id.split("|")[0]
        for d in pool:
            if d.name == name_only:
                return d
        return None

    def get_recommended_input(self) -> Optional[AudioDevice]:
        for d in self._input_devices:
            if d.is_os_default and "cable" not in d.name.lower():
                return d
        for d in self._input_devices:
            if "cable" not in d.name.lower():
                return d
        return self._input_devices[0] if self._input_devices else None

    def get_recommended_virtual_output(self) -> Optional[AudioDevice]:
        for d in self._output_devices:
            if "cable input" in d.name.lower():
                return d
        for d in self._output_devices:
            if self._is_virtual_mic_output(d.name):
                return d
        return self._output_devices[0] if self._output_devices else None

    def get_recommended_monitor_output(self) -> Optional[AudioDevice]:
        for d in self._output_devices:
            if d.is_os_default and not self._is_virtual_mic_output(d.name):
                return d
        for d in self._output_devices:
            if not self._is_virtual_mic_output(d.name):
                return d
        return self._output_devices[0] if self._output_devices else None
