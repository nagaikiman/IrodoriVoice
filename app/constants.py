"""アプリケーション定数・パス解決・プリセット・モデル定義"""
import os
import sys
from pathlib import Path

APP_NAME = "IrodoriVoice Studio"
APP_VERSION = "1.2.0"

# speech.cpp リリース情報 (exeと同じフォルダに無ければ自動DL)
SPEECH_CPP_VERSION = "v0.20.0"
SPEECH_CPP_WINDOWS_ZIP_URL = (
    "https://github.com/nyosegawa/speech.cpp/releases/download/"
    "v0.20.0/speech-0.20.0-windows-x64-vulkan.zip"
)

# 動作プリセット定義（お薦め高精度GPU / 超軽量CPU chibi）
ENGINE_PRESETS = [
    {
        "id": "recommended_gpu",
        "label": "★ お薦め（高品質・GPU）— Irodori-TTS v5 PDD2 + Haas JA v1.5",
        "tts_model": "irodori-tts-v5-pdd2",
        "asr_model": "haas-ja-v1.5",
        "description": "48kHz高音質＆ゼロショット声クローン対応。XRIFTやGPUに余裕がある環境向け。",
    },
    {
        "id": "lightweight_chibi",
        "label": "⚡ 超軽量（CPU・VRAM 0MB）— chibi-tts + Mecari/chibi-yomi + chibi-asr",
        "tts_model": "chibi-tts:int4",
        "asr_model": "chibi-asr:int8",
        "description": "合計約38〜63MB・VRAM消費0MB・起動約1秒。VRChat同時起動や低スペックPC向け。",
    },
]

# TTS モデル定義 (Irodori-TTS v5 Small PDD-2step / PDD-4step + 超軽量 chibi-tts)
TTS_MODELS = [
    {
        "id": "irodori-tts-v5-pdd2",
        "label": "Irodori-TTS v5 Small PDD-2step (Q8_0 / お薦め最速GPU・1.76GB)",
        "size_gb": 1.76,
        "engine": "speech",
    },
    {
        "id": "irodori-tts-v5-pdd4",
        "label": "Irodori-TTS v5 Small PDD-4step (Q8_0 / 高品質バランスGPU・1.76GB)",
        "size_gb": 1.76,
        "engine": "speech",
    },
    {
        "id": "irodori-tts-v5-pdd4:q6_k",
        "label": "Irodori-TTS v5 Small PDD-4step (Q6_K / 軽量高品質GPU・1.50GB)",
        "size_gb": 1.50,
        "engine": "speech",
    },
    {
        "id": "irodori-tts-v5-pdd4:q4_k",
        "label": "Irodori-TTS v5 Small PDD-4step (Q4_K / 最軽量4step GPU・1.22GB)",
        "size_gb": 1.22,
        "engine": "speech",
    },
    {
        "id": "irodori-tts-v5-pdd4:f16",
        "label": "Irodori-TTS v5 Small PDD-4step (F16 / 最高精度4step GPU・2.85GB)",
        "size_gb": 2.85,
        "engine": "speech",
    },
    {
        "id": "irodori-tts-v5-pdd2:q6_k",
        "label": "Irodori-TTS v5 Small PDD-2step (Q6_K / 軽量GPU・1.50GB)",
        "size_gb": 1.50,
        "engine": "speech",
    },
    {
        "id": "irodori-tts-v5-pdd2:q4_k",
        "label": "Irodori-TTS v5 Small PDD-2step (Q4_K / 最軽量GPU・1.22GB)",
        "size_gb": 1.22,
        "engine": "speech",
    },
    {
        "id": "irodori-tts-v5-pdd2:f16",
        "label": "Irodori-TTS v5 Small PDD-2step (F16 / 最高精度2step GPU・2.85GB)",
        "size_gb": 2.85,
        "engine": "speech",
    },
    {
        "id": "chibi-tts:int4",
        "label": "chibi-tts int4 (超軽量・CPU/VRAM 0MB・約3MB + 読み推定)",
        "size_gb": 0.01,
        "engine": "chibi",
    },
    {
        "id": "chibi-tts:int8",
        "label": "chibi-tts int8 (軽量高音質・CPU/VRAM 0MB・約5MB + 読み推定)",
        "size_gb": 0.016,
        "engine": "chibi",
    },
]

# ASR モデル定義 (Whisper以外の高精度・高速日本語ASR + 超軽量 chibi-asr)
ASR_MODELS = [
    {
        "id": "haas-ja-v1.5",
        "label": "Haas JA v1.5 (お薦め・日本語最高峰精度＆雑音耐性・実測53ms・0.68GB)",
        "size_gb": 0.68,
        "engine": "speech",
    },
    {
        "id": "chibi-asr:int8",
        "label": "chibi-asr int8 (超軽量・CPU/VRAM 0MB・約30MB・VRChat同時起動向け)",
        "size_gb": 0.03,
        "engine": "chibi",
    },
    {
        "id": "chibi-asr:int4",
        "label": "chibi-asr int4 (最軽量・CPU/VRAM 0MB・約18MB)",
        "size_gb": 0.018,
        "engine": "chibi",
    },
    {
        "id": "parakeet-tdt_ctc-0.6b-ja-dialogue",
        "label": "Parakeet 0.6B JA Dialogue (超高速低遅延・日本語会話・実測43ms・0.66GB)",
        "size_gb": 0.66,
        "engine": "speech",
    },
    {
        "id": "nemotron-3.5-asr-streaming-0.6b-ja-dialogue",
        "label": "Nemotron 3.5 JA Dialogue (NVIDIA×DeNA 日本語相づち・対話特化・0.68GB)",
        "size_gb": 0.68,
        "engine": "speech",
    },
    {
        "id": "cohere-transcribe-2.0-nano",
        "label": "Cohere Transcribe 2.0 Nano (2026年12月最新・軽量多言語・0.49GB)",
        "size_gb": 0.49,
        "engine": "speech",
    },
    {
        "id": "qwen3-asr-0.6b",
        "label": "Qwen3-ASR 0.6B (LLMデコーダ多言語・0.84GB)",
        "size_gb": 0.84,
        "engine": "speech",
    },
    {
        "id": "qwen3-asr-1.7b:q5_k",
        "label": "Qwen3-ASR 1.7B Q5_K (LLM大型高精度・1.41GB)",
        "size_gb": 1.41,
        "engine": "speech",
    },
    {
        "id": "reazonspeech-v2",
        "label": "ReazonSpeech v2 (純国産日本語コーパス・0.66GB)",
        "size_gb": 0.66,
        "engine": "speech",
    },
    {
        "id": "kanaria-v1.0",
        "label": "Kanaria v1.0 (超軽量日本語GPU・0.28GB)",
        "size_gb": 0.28,
        "engine": "speech",
    },
]

# chibi-runtime カタログ (simulacra-inc 公式 Hugging Face ピン留めリビジョン)
CHIBI_MODEL_FILES = {
    "chibi-tts:int4": {
        "filename": "chibi-tts-int4.gguf",
        "url": "https://huggingface.co/simulacra-inc/chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95/chibi-runtime/chibi-tts-int4.gguf",
        "size": 3100096,
    },
    "chibi-tts:int8": {
        "filename": "chibi-tts-int8.gguf",
        "url": "https://huggingface.co/simulacra-inc/chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95/chibi-runtime/chibi-tts-int8.gguf",
        "size": 5050656,
    },
    "chibi-yomi:int4": {
        "filename": "chibi-yomi-int4.gguf",
        "url": "https://huggingface.co/simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd/chibi-runtime/chibi-yomi-int4.gguf",
        "size": 6764960,
    },
    "chibi-yomi:int8": {
        "filename": "chibi-yomi-int8.gguf",
        "url": "https://huggingface.co/simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd/chibi-runtime/chibi-yomi-int8.gguf",
        "size": 11232544,
    },
    "chibi-yomi:words": {
        "filename": "words.tsv",
        "url": "https://huggingface.co/simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd/words.tsv",
        "size": 193974,
    },
    "chibi-asr:int8": {
        "filename": "chibi-asr-int8.gguf",
        "url": "https://huggingface.co/simulacra-inc/chibi-asr/resolve/bee9f64dd4298ae1edae0ddcab22ff058512387f/chibi-runtime/chibi-asr-int8.gguf",
        "size": 30045184,
    },
    "chibi-asr:int4": {
        "filename": "chibi-asr-int4.gguf",
        "url": "https://huggingface.co/simulacra-inc/chibi-asr/resolve/bee9f64dd4298ae1edae0ddcab22ff058512387f/chibi-runtime/chibi-asr-int4.gguf",
        "size": 17991840,
    },
    "mecari:model": {
        "filename": "mecari-web/models/mecari_prons_pitch.bin.xz",
        "url": "https://huggingface.co/simulacra-inc/mecari-web/resolve/41b8a8faf84375525da1f8103066c6da9a260897/models/mecari_prons_pitch.bin.xz",
        "size": 25312888,
    },
}

# chibi-tts 読み・アクセント推定エンジン選択肢
CHIBI_READERS = [
    ("mecari", "Google Mecari (25MB・高速＆高精度アクセント推奨)"),
    ("yomi", "chibi-yomi (6.8MB・辞書レス超軽量ニューラル)"),
]

# chibi-tts 標準ボイス
CHIBI_BUILTIN_VOICES = [
    {"id": "chibi_builtin:mio", "name": "chibi標準: mio（女性声・超軽量CPU）", "voice": "mio"},
    {"id": "chibi_builtin:yamato", "name": "chibi標準: yamato（男性声・超軽量CPU）", "voice": "yamato"},
]

VAD_MODEL_ID = "silero-vad"

# Irodori キャプションによる組み込みTTSプリセット（参照音声なしでも即利用可能）
BUILTIN_CAPTION_VOICES = [
    {
        "id": "caption:bright_female",
        "name": "プリセット: 明るく元気な若い女性",
        "caption": "明るく元気で親しみやすい若い女性の声",
    },
    {
        "id": "caption:calm_female",
        "name": "プリセット: 落ち着いた丁寧な女性",
        "caption": "落ち着いた穏やかなトーンの若い女性の声",
    },
    {
        "id": "caption:cute_anime",
        "name": "プリセット: 高めで可愛らしいアニメ声",
        "caption": "高めで可愛らしく表情豊かなアニメ調の女の子の声",
    },
    {
        "id": "caption:calm_male",
        "name": "プリセット: 落ち着いた低めの男性",
        "caption": "落ち着いた低めの声の男性アナウンサー",
    },
    {
        "id": "caption:custom",
        "name": "プリセット: カスタム声質キャプション（下欄で指定）",
        "caption": "明るく澄んだ声の若い女性",
    },
]

# 蒸留デコーダ選択肢 (Irodori-TTS専用)
CODEC_DECODERS = [
    ("w384-48k", "w384-48k (最速・1秒未満推奨 / 48kHz)"),
    ("w768-48k", "w768-48k (バランス・高速高音質 / 48kHz)"),
    ("original", "original (標準・最高音質 / やや重い)"),
]


def is_chibi_model(model_id: str) -> bool:
    return str(model_id or "").startswith("chibi-")


def get_app_base_dir() -> Path:
    """実行ファイル（またはスクリプト）と同じベースディレクトリを返す"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_runtime_dir() -> Path:
    """speech.exe と DLL を格納するフォルダ"""
    return get_app_base_dir() / "runtime"


def get_chibi_runtime_dir() -> Path:
    """chibi-runtime (Node.js WASM サーバー) を格納するフォルダ"""
    return get_runtime_dir() / "chibi"


def get_speech_exe_path() -> Path:
    return get_runtime_dir() / "speech.exe"


def get_data_dir() -> Path:
    """speech.cpp のモデルキャッシュ用 LOCALAPPDATA 相当ディレクトリ"""
    return get_app_base_dir() / "data"


def get_chibi_data_dir() -> Path:
    """chibi-tts / chibi-yomi / chibi-asr の GGUF モデル格納ディレクトリ"""
    return get_data_dir() / "chibi"


def get_models_dir() -> Path:
    return get_data_dir() / "speech.cpp" / "models"


def get_voices_dir() -> Path:
    """Irodori用 .voice.gguf / .wav を格納するディレクトリ"""
    return get_app_base_dir() / "voices"


def get_chibi_voices_dir() -> Path:
    """作成・インポートした chibi-tts カスタムボイス (.gguf) を格納するディレクトリ"""
    return get_voices_dir() / "chibi"


def get_chibi_tools_dir() -> Path:
    """chibi-tts 学習・GGUF変換ツール一式 (simulacra-inc/chibi-tts, chibi-runtime) 格納フォルダ"""
    return get_app_base_dir() / "tools" / "chibi"


def get_saved_wav_dir() -> Path:
    """WAV保存機能で生成音声を格納するルートディレクトリ (配下に YYYYMMDD/ を作成)"""
    return get_app_base_dir() / "saved_wav"


def get_config_path() -> Path:
    return get_app_base_dir() / "config.json"


def build_speech_env() -> dict:
    """speech.exe に渡す環境変数（モデル保存先をexeと同じフォルダに固定）"""
    env = os.environ.copy()
    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    env["LOCALAPPDATA"] = str(data_dir)
    env["PYTHONUTF8"] = "1"
    return env
