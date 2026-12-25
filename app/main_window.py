"""IrodoriVoice メインウィンドウ — 見切れゼロ・製品レベル軽量スタジオUI (PySide6)"""
from __future__ import annotations

import os
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.audio_devices import (
    DEFAULT_INPUT_ID,
    DEFAULT_OUTPUT_ID,
    AudioDeviceManager,
)
from app.chibi_trainer import ChibiVoiceTrainer
from app.config import ConfigManager
from app.constants import (
    APP_VERSION,
    ASR_MODELS,
    BUILTIN_CAPTION_VOICES,
    CHIBI_READERS,
    CODEC_DECODERS,
    ENGINE_PRESETS,
    TTS_MODELS,
    VAD_MODEL_ID,
    get_app_base_dir,
    get_chibi_voices_dir,
    get_saved_wav_dir,
    get_voices_dir,
    is_chibi_model,
)
from app.input_meter import InputThresholdMeter
from app.model_manager import ModelManager, VoiceEntry
from app.pipeline import VoiceChangerPipeline
from app.vc_pipeline import RealtimeVCPipeline
from app.vc_tab import RealtimeVCTab


class NoWheelComboBox(QComboBox):
    """
    - マウスホイールによる勝手な値変更を完全ブロック
    - 長いデバイス名・モデル名でもウィンドウ右端が絶対に見切れない伸縮ポリシー
    - 開いたドロップダウンリストは幅広でフル名称を表示
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(32)
        self.view().setMinimumWidth(460)

    def wheelEvent(self, event) -> None:
        event.ignore()


class NoWheelSlider(QSlider):
    """マウスホイールによる勝手なスライド移動を完全ブロックするスライダー"""

    def __init__(self, orientation: Qt.Orientation, parent: Optional[QWidget] = None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def wheelEvent(self, event) -> None:
        event.ignore()


def _field_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("role", "field-label")
    return lbl


class UiBridge(QObject):
    """ワーカースレッド -> Qt UIスレッド安全なシグナル橋渡し"""

    log_line = Signal(str)
    status_text = Signal(str)
    progress = Signal(str, int)
    speech_active = Signal(bool)
    asr_delta = Signal(str)
    utterance_done = Signal(str, float, float, float)
    input_level = Signal(float)
    output_level = Signal(float)
    error_msg = Signal(str)
    download_finished = Signal(bool, str)
    voice_created = Signal(bool, str, str)
    pipeline_started = Signal(bool, str)
    test_speak_done = Signal(bool, str)
    gpu_state_changed = Signal(str)
    wav_saved = Signal(str)
    noise_calib_done = Signal(float)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"IrodoriVoice Studio v{APP_VERSION} — 高精度ASR → Irodori-TTS v5 PDD2 仮想マイク")
        self.setMinimumSize(840, 740)
        self.resize(960, 880)

        self._config = ConfigManager()
        self._dev_mgr = AudioDeviceManager()
        self._model_mgr = ModelManager()
        self._chibi_trainer = ChibiVoiceTrainer()
        self._pipeline = VoiceChangerPipeline()
        self._vc_pipeline = RealtimeVCPipeline(self._pipeline.player)
        self._bridge = UiBridge()

        self._all_voices: list[VoiceEntry] = []
        self._busy_task = False
        self._saved_wav_count = 0
        self._initializing = True
        self._log_file_path = get_app_base_dir() / "irodori_voice.log"
        try:
            self._log_file_path.write_text("", encoding="utf-8")
        except Exception:
            pass

        self._build_ui()
        self._connect_signals()
        self._populate_initial_data()

    # ──────────────────────────────────────────────────────────
    # UI構築（見切れゼロ・上部固定ヘッダー＋スタジオカード構成）
    # ──────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 上部固定ヘッダーバー
        outer.addWidget(self._build_header_bar())

        # ダウンロード進捗バー（実行時のみ表示）
        prog_wrap = QWidget()
        prog_lay = QVBoxLayout(prog_wrap)
        prog_lay.setContentsMargins(16, 4, 16, 0)
        prog_lay.setSpacing(3)
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        self._lbl_progress = QLabel("")
        self._lbl_progress.setProperty("role", "muted")
        self._lbl_progress.setVisible(False)
        prog_lay.addWidget(self._progress_bar)
        prog_lay.addWidget(self._lbl_progress)
        outer.addWidget(prog_wrap)

        # メインスクロール領域（横スクロール不要・右余白十分で見切れゼロ）
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll, 1)

        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(16, 10, 20, 14)
        root.setSpacing(10)

        # 共通オーディオ入出力デバイス（タブ1・タブ2で共有）
        root.addWidget(self._build_device_card())

        # タブ切替: タブ1 = ASR->TTS (Irodori/chibi), タブ2 = リアルタイム VC/RVC
        self._tabs = QTabWidget()

        tab_tts = QWidget()
        tts_lay = QVBoxLayout(tab_tts)
        tts_lay.setContentsMargins(6, 6, 6, 6)
        tts_lay.setSpacing(10)
        tts_lay.addWidget(self._build_live_control_card())
        tts_lay.addWidget(self._build_voice_and_engine_card())
        tts_lay.addWidget(self._build_test_and_log_card())
        tts_lay.addStretch(1)
        self._tabs.addTab(tab_tts, "🗣 ASR → TTS 変換（Irodori / chibi）")

        self._vc_tab = RealtimeVCTab(
            config=self._config,
            vc_pipeline=self._vc_pipeline,
            get_input_device_index=self._get_current_input_device_index,
            get_threshold_db=lambda: self._input_meter.threshold_db,
            get_echo_suppress=lambda: self._chk_echo.isChecked(),
            before_start_callback=self._prepare_for_vc_start,
            on_log=self._append_log,
            on_progress=self._on_vc_progress,
            on_state_changed=self._on_vc_state_changed,
        )
        self._tabs.addTab(self._vc_tab, "🎙 リアルタイム VC（Beatrice v2 — CPU超軽量）")

        root.addWidget(self._tabs)
        root.addStretch(1)

        scroll.setWidget(container)
        self.statusBar().showMessage(f"準備完了  |  データフォルダ: {get_app_base_dir()}")

    def _build_header_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("HeaderBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        lbl_title = QLabel(f"IRODORI VOICE  v{APP_VERSION}")
        lbl_title.setObjectName("AppTitle")
        lbl_sub = QLabel("Realtime ASR → Irodori-TTS v5 PDD2 Virtual Mic Studio")
        lbl_sub.setObjectName("AppSubTitle")
        title_col.addWidget(lbl_title)
        title_col.addWidget(lbl_sub)
        lay.addLayout(title_col)

        lay.addStretch(1)

        self._lbl_model_status = QLabel("モデル確認中...")
        self._lbl_model_status.setProperty("role", "badge-idle")
        lay.addWidget(self._lbl_model_status)

        self._lbl_gpu_state = QLabel("GPU: 未ロード")
        self._lbl_gpu_state.setProperty("role", "badge-idle")
        lay.addWidget(self._lbl_gpu_state)

        self._btn_release = QPushButton("🗑 モデル解放")
        self._btn_release.setToolTip("GPU上のASR・TTSモデルをアンロードしてVRAMを0に解放します")
        self._btn_release.setMinimumHeight(32)
        self._btn_release.setEnabled(False)
        lay.addWidget(self._btn_release)

        self._btn_download_rdd2 = QPushButton("⬇ モデル取得（再取得）")
        self._btn_download_rdd2.setToolTip("選択中のエンジン（Irodori RDD2 / chibi-tts + Mecari / ASR）をダウンロードまたは再取得します")
        self._btn_download_rdd2.setProperty("role", "accent")
        self._btn_download_rdd2.setMinimumHeight(32)
        lay.addWidget(self._btn_download_rdd2)

        return bar

    def _build_live_control_card(self) -> QGroupBox:
        box = QGroupBox("ライブ変換コントロール & リアルタイム字幕")
        lay = QVBoxLayout(box)
        lay.setSpacing(8)

        # 上段ボタン列
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        self._btn_start = QPushButton("▶ リアルタイム変換 開始")
        self._btn_start.setProperty("role", "primary")
        self._btn_start.setMinimumHeight(40)

        self._btn_stop = QPushButton("■ 停止")
        self._btn_stop.setProperty("role", "danger")
        self._btn_stop.setMinimumHeight(40)
        self._btn_stop.setEnabled(False)

        self._btn_clear_q = QPushButton("再生クリア")
        self._btn_clear_q.setMinimumHeight(40)

        self._btn_wav_save = QPushButton("● WAV保存: OFF")
        self._btn_wav_save.setCheckable(True)
        self._btn_wav_save.setMinimumHeight(40)

        self._btn_open_wav_dir = QPushButton("保存先")
        self._btn_open_wav_dir.setMinimumHeight(40)

        ctrl_row.addWidget(self._btn_start, 3)
        ctrl_row.addWidget(self._btn_stop, 1)
        ctrl_row.addWidget(self._btn_clear_q, 1)
        ctrl_row.addWidget(self._btn_wav_save, 2)
        ctrl_row.addWidget(self._btn_open_wav_dir, 1)
        lay.addLayout(ctrl_row)

        # メトリクス列
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(8)
        self._lbl_vad_state = QLabel("停止中")
        self._lbl_vad_state.setProperty("role", "badge-idle")
        self._lbl_asr_ms = QLabel("ASR: --- ms")
        self._lbl_asr_ms.setProperty("role", "metric")
        self._lbl_tts_ms = QLabel("TTS: --- ms")
        self._lbl_tts_ms.setProperty("role", "metric")
        self._lbl_total_ms = QLabel("合計: --- ms")
        self._lbl_total_ms.setProperty("role", "metric")
        self._lbl_rtfx = QLabel("音声: --- s")
        self._lbl_rtfx.setProperty("role", "metric")

        metrics_row.addWidget(self._lbl_vad_state)
        metrics_row.addWidget(self._lbl_asr_ms, 1)
        metrics_row.addWidget(self._lbl_tts_ms, 1)
        metrics_row.addWidget(self._lbl_total_ms, 1)
        metrics_row.addWidget(self._lbl_rtfx, 1)
        lay.addLayout(metrics_row)

        # ライブ認識・変換テキスト表示 + コピーボタン
        live_row = QHBoxLayout()
        live_row.setSpacing(8)
        self._last_recognized_text = ""
        self._lbl_live_text = QLabel("待機中 — 「▶ 変換開始」を押してマイクに話しかけると、認識テキストがここに表示されます")
        self._lbl_live_text.setObjectName("LiveTranscript")
        self._lbl_live_text.setWordWrap(True)
        self._lbl_live_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._btn_copy_live_text = QPushButton("📋 コピー")
        self._btn_copy_live_text.setToolTip("認識されたテキストをクリップボードへコピーします")
        self._btn_copy_live_text.setMinimumHeight(36)
        self._btn_copy_live_text.setMinimumWidth(86)
        self._btn_copy_live_text.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        live_row.addWidget(self._lbl_live_text, 1)
        live_row.addWidget(self._btn_copy_live_text)
        lay.addLayout(live_row)

        return box

    def _build_device_card(self) -> QGroupBox:
        box = QGroupBox("オーディオ入出力デバイス & 有効入力レベル指定")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        # 0行目: 入力マイク + 再スキャン
        grid.addWidget(_field_label("入力マイク:"), 0, 0)
        self._cmb_input_mic = NoWheelComboBox()
        grid.addWidget(self._cmb_input_mic, 0, 1)
        self._btn_refresh_dev = QPushButton("🔄 デバイス再スキャン")
        self._btn_refresh_dev.setToolTip("後から接続したUSBヘッドセットやマイクをOSから再検出します")
        self._btn_refresh_dev.setMinimumHeight(32)
        grid.addWidget(self._btn_refresh_dev, 0, 2)

        # 1行目: 入力レベル＆有効ラインバー + ノイズ自動調整
        grid.addWidget(_field_label("有効入力ライン:"), 1, 0)
        self._input_meter = InputThresholdMeter(initial_threshold_db=-38.0)
        grid.addWidget(self._input_meter, 1, 1)
        self._btn_auto_noise = QPushButton("ノイズ自動調整")
        self._btn_auto_noise.setToolTip("1.5秒間黙った状態で押すと、環境ノイズの少し上に黄色い縦ラインを自動設定します")
        self._btn_auto_noise.setMinimumHeight(32)
        grid.addWidget(self._btn_auto_noise, 1, 2)

        # 2行目: 出力マイク (仮想マイク) + 未導入時のみ表示される VB-CABLE 案内ボタン
        grid.addWidget(_field_label("出力マイク (仮想):"), 2, 0)
        out_mic_row = QHBoxLayout()
        out_mic_row.setSpacing(8)
        self._cmb_output_mic = NoWheelComboBox()
        self._btn_install_vbcable = QPushButton("⬇ VB-CABLE導入")
        self._btn_install_vbcable.setProperty("role", "accent")
        self._btn_install_vbcable.setToolTip(
            "仮想マイク (VB-CABLE) が検出されませんでした。クリックすると公式ダウンロードページを開きます"
        )
        self._btn_install_vbcable.setMinimumHeight(32)
        self._btn_install_vbcable.setVisible(False)
        out_mic_row.addWidget(self._cmb_output_mic, 1)
        out_mic_row.addWidget(self._btn_install_vbcable)
        grid.addLayout(out_mic_row, 2, 1, 1, 2)

        # 3行目: モニター出力 ON/OFF + モニター先ヘッドセット/スピーカー
        self._chk_monitor = QPushButton("🔊 モニター: ON")
        self._chk_monitor.setCheckable(True)
        self._chk_monitor.setMinimumHeight(32)
        grid.addWidget(self._chk_monitor, 3, 0)
        self._cmb_monitor = NoWheelComboBox()
        grid.addWidget(self._cmb_monitor, 3, 1)
        self._chk_echo = QPushButton("エコー防止: OFF")
        self._chk_echo.setCheckable(True)
        self._chk_echo.setToolTip("スピーカー再生音がマイクに回り込む場合にONにすると再生中マイク入力をミュートします")
        self._chk_echo.setMinimumHeight(32)
        grid.addWidget(self._chk_echo, 3, 2)

        # 4行目: 出力レベル & 仮想マイク音量 / モニター音量（完全独立・1%〜200%）
        grid.addWidget(_field_label("出力レベル / 音量:"), 4, 0)
        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        self._bar_out_level = QProgressBar()
        self._bar_out_level.setRange(0, 100)
        self._bar_out_level.setValue(0)
        self._bar_out_level.setTextVisible(False)
        self._bar_out_level.setFixedHeight(12)
        self._bar_out_level.setMinimumWidth(56)

        self._lbl_out_gain = QLabel("仮想 100%")
        self._lbl_out_gain.setMinimumWidth(68)
        self._sld_out_gain = NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_out_gain.setRange(1, 200)
        self._sld_out_gain.setValue(100)
        self._sld_out_gain.setToolTip("仮想マイク (VB-CABLE等) へ送る音量のみを調整します (1%〜200%)")

        self._lbl_mon_gain = QLabel("モニター 100%")
        self._lbl_mon_gain.setMinimumWidth(88)
        self._sld_mon_gain = NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_mon_gain.setRange(1, 200)
        self._sld_mon_gain.setValue(100)
        self._sld_mon_gain.setToolTip("自分のヘッドホン/スピーカーへ聴くモニター音量のみを調整します (1%〜200% / 仮想マイクには影響しません)")

        out_row.addWidget(self._bar_out_level, 1)
        out_row.addWidget(self._lbl_out_gain)
        out_row.addWidget(self._sld_out_gain, 2)
        out_row.addWidget(self._lbl_mon_gain)
        out_row.addWidget(self._sld_mon_gain, 2)
        grid.addLayout(out_row, 4, 1, 1, 2)

        grid.setColumnStretch(1, 1)
        return box

    def _build_voice_and_engine_card(self) -> QGroupBox:
        box = QGroupBox("動作プリセット・TTS ボイス選択 & 音声認識 (ASR) / 推論エンジン設定")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        # 0行目: 動作プリセット (★ お薦めGPU / ⚡ 超軽量CPU chibi)
        grid.addWidget(_field_label("動作プリセット:"), 0, 0)
        self._cmb_preset = NoWheelComboBox()
        for p in ENGINE_PRESETS:
            self._cmb_preset.addItem(p["label"], p["id"])
        self._cmb_preset.addItem("カスタム設定（モデルを個別選択）", "custom")
        grid.addWidget(self._cmb_preset, 0, 1)

        # 1行目: TTS選択 + ボイス追加 + フォルダ
        grid.addWidget(_field_label("TTS ボイス選択:"), 1, 0)
        voice_row = QHBoxLayout()
        voice_row.setSpacing(8)
        self._cmb_voice = NoWheelComboBox()
        self._btn_add_voice = QPushButton("+ 音声からTTS作成")
        self._btn_add_voice.setProperty("role", "accent")
        self._btn_add_voice.setMinimumHeight(32)
        self._btn_open_voices = QPushButton("voicesフォルダ")
        self._btn_open_voices.setMinimumHeight(32)
        voice_row.addWidget(self._cmb_voice, 1)
        voice_row.addWidget(self._btn_add_voice)
        voice_row.addWidget(self._btn_open_voices)
        grid.addLayout(voice_row, 1, 1)

        # 2行目: ASRモデル選択
        grid.addWidget(_field_label("ASR 音声認識モデル:"), 2, 0)
        self._cmb_asr_model = NoWheelComboBox()
        for m in ASR_MODELS:
            self._cmb_asr_model.addItem(m["label"], m["id"])
        grid.addWidget(self._cmb_asr_model, 2, 1)

        # 3行目: TTSモデル + デコーダ (Irodori時) または 読み推定 (chibi時)
        grid.addWidget(_field_label("TTSモデル / 補助:"), 3, 0)
        tts_dec_row = QHBoxLayout()
        tts_dec_row.setSpacing(8)
        self._cmb_tts_model = NoWheelComboBox()
        for m in TTS_MODELS:
            self._cmb_tts_model.addItem(m["label"], m["id"])
        self._cmb_decoder = NoWheelComboBox()
        for dec_id, dec_label in CODEC_DECODERS:
            self._cmb_decoder.addItem(dec_label, dec_id)
        self._cmb_chibi_reader = NoWheelComboBox()
        for r_id, r_label in CHIBI_READERS:
            self._cmb_chibi_reader.addItem(r_label, r_id)
        self._cmb_chibi_reader.setToolTip("chibi-tts の漢字読み・アクセント推定エンジン（Google Mecari または chibi-yomi）")
        self._cmb_chibi_reader.setVisible(False)
        tts_dec_row.addWidget(self._cmb_tts_model, 3)
        tts_dec_row.addWidget(self._cmb_decoder, 2)
        tts_dec_row.addWidget(self._cmb_chibi_reader, 2)
        grid.addLayout(tts_dec_row, 3, 1)

        # 4行目: 推論デバイス (GPU/CPU)
        grid.addWidget(_field_label("推論デバイス (GPU):"), 4, 0)
        self._cmb_compute_dev = NoWheelComboBox()
        grid.addWidget(self._cmb_compute_dev, 4, 1)

        # 5行目: 話速 & 無音確定スライダー
        grid.addWidget(_field_label("話速 / 無音確定時間:"), 5, 0)
        tune_row = QHBoxLayout()
        tune_row.setSpacing(10)
        self._lbl_speed = QLabel("話速 1.00x")
        self._lbl_speed.setMinimumWidth(74)
        self._sld_speed = NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_speed.setRange(70, 150)
        self._sld_speed.setValue(100)
        self._lbl_silence = QLabel("無音確定 220ms")
        self._lbl_silence.setMinimumWidth(108)
        self._sld_silence = NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_silence.setRange(120, 800)
        self._sld_silence.setSingleStep(20)
        self._sld_silence.setValue(220)
        tune_row.addWidget(self._lbl_speed)
        tune_row.addWidget(self._sld_speed, 1)
        tune_row.addSpacing(8)
        tune_row.addWidget(self._lbl_silence)
        tune_row.addWidget(self._sld_silence, 1)
        grid.addLayout(tune_row, 5, 1)

        # 6行目: キャプション & 感情指示 (2列横並びで縦スペース節約)
        grid.addWidget(_field_label("声質 / 話し方指示:"), 6, 0)
        cap_row = QHBoxLayout()
        cap_row.setSpacing(8)
        self._edt_caption = QLineEdit()
        self._edt_caption.setPlaceholderText("カスタム声質キャプション（プリセット選択時）")
        self._edt_instructions = QLineEdit()
        self._edt_instructions.setPlaceholderText("話し方・感情指示（任意 例: 明るく楽しそうに）")
        cap_row.addWidget(self._edt_caption, 1)
        cap_row.addWidget(self._edt_instructions, 1)
        grid.addLayout(cap_row, 6, 1)

        grid.setColumnStretch(1, 1)
        return box

    def _build_test_and_log_card(self) -> QGroupBox:
        box = QGroupBox("テスト発話 & 動作ログ")
        lay = QVBoxLayout(box)
        lay.setSpacing(8)

        test_row = QHBoxLayout()
        test_row.setSpacing(8)
        self._edt_test = QLineEdit()
        self._edt_test.setText("こんにちは！マイクからリアルタイムで声が変わるテストです。")
        self._edt_test.setPlaceholderText("文章を入力して「テスト発話」を押すと仮想マイクとモニターへ出力します")
        self._btn_test_speak = QPushButton("🔊 テスト発話")
        self._btn_test_speak.setProperty("role", "accent")
        self._btn_test_speak.setMinimumHeight(34)
        test_row.addWidget(self._edt_test, 1)
        test_row.addWidget(self._btn_test_speak)
        lay.addLayout(test_row)

        self._txt_log = QPlainTextEdit()
        self._txt_log.setReadOnly(True)
        self._txt_log.setMinimumHeight(115)
        self._txt_log.setMaximumHeight(160)
        self._txt_log.setMaximumBlockCount(400)
        lay.addWidget(self._txt_log)

        return box

    # ──────────────────────────────────────────────────────────
    # シグナル接続
    # ──────────────────────────────────────────────────────────
    def _connect_signals(self) -> None:
        self._btn_download_rdd2.clicked.connect(self._on_download_rdd2_clicked)
        self._btn_refresh_dev.clicked.connect(self._on_rescan_devices_clicked)
        self._btn_install_vbcable.clicked.connect(self._on_install_vbcable_clicked)
        self._btn_auto_noise.clicked.connect(self._on_auto_noise_clicked)
        self._input_meter.threshold_changed.connect(self._on_threshold_db_changed)
        self._btn_add_voice.clicked.connect(self._on_add_voice_clicked)
        self._btn_open_voices.clicked.connect(self._on_open_voices_folder)
        self._btn_start.clicked.connect(self._on_start_clicked)
        self._btn_stop.clicked.connect(self._on_stop_clicked)
        self._btn_release.clicked.connect(self._on_release_clicked)
        self._btn_clear_q.clicked.connect(self._pipeline.player.clear_queue)
        self._btn_copy_live_text.clicked.connect(self._on_copy_live_text_clicked)
        self._btn_wav_save.toggled.connect(self._on_wav_save_toggled)
        self._btn_open_wav_dir.clicked.connect(self._on_open_wav_folder)
        self._btn_test_speak.clicked.connect(self._on_test_speak_clicked)

        self._cmb_preset.currentIndexChanged.connect(self._on_preset_changed)
        self._cmb_tts_model.currentIndexChanged.connect(self._on_engine_model_changed)
        self._cmb_asr_model.currentIndexChanged.connect(self._on_engine_model_changed)
        self._cmb_chibi_reader.currentIndexChanged.connect(self._on_settings_changed)
        self._cmb_decoder.currentIndexChanged.connect(self._on_settings_changed)
        self._cmb_compute_dev.currentIndexChanged.connect(self._on_settings_changed)
        self._cmb_input_mic.currentIndexChanged.connect(self._on_input_mic_changed)
        self._cmb_output_mic.currentIndexChanged.connect(self._on_settings_changed)
        self._cmb_monitor.currentIndexChanged.connect(self._on_monitor_device_changed)
        self._chk_monitor.toggled.connect(self._on_monitor_toggled)
        self._chk_echo.toggled.connect(self._on_echo_toggled)
        self._cmb_voice.currentIndexChanged.connect(self._on_voice_changed)
        self._edt_caption.textChanged.connect(self._on_settings_changed)
        self._edt_instructions.textChanged.connect(self._on_settings_changed)

        self._sld_out_gain.valueChanged.connect(self._on_gain_changed)
        self._sld_mon_gain.valueChanged.connect(self._on_monitor_gain_changed)
        self._sld_speed.valueChanged.connect(self._on_speed_changed)
        self._sld_silence.valueChanged.connect(self._on_silence_changed)

        self._pipeline.on_log = self._bridge.log_line.emit
        self._pipeline.on_status = self._bridge.status_text.emit
        self._pipeline.on_speech_active = self._bridge.speech_active.emit
        self._pipeline.on_asr_delta = self._bridge.asr_delta.emit
        self._pipeline.on_utterance_done = self._bridge.utterance_done.emit
        self._pipeline.on_input_level = self._bridge.input_level.emit
        self._vc_pipeline.on_input_level = self._bridge.input_level.emit
        self._pipeline.on_output_level = self._bridge.output_level.emit
        self._pipeline.on_error = self._bridge.error_msg.emit
        self._pipeline.on_gpu_state_changed = self._bridge.gpu_state_changed.emit
        self._pipeline.on_wav_saved = lambda p: self._bridge.wav_saved.emit(str(p))

        self._bridge.log_line.connect(self._append_log)
        self._bridge.status_text.connect(self._on_status_text)
        self._bridge.progress.connect(self._on_progress)
        self._bridge.speech_active.connect(self._on_speech_active)
        self._bridge.asr_delta.connect(self._on_asr_delta)
        self._bridge.utterance_done.connect(self._on_utterance_done)
        self._bridge.input_level.connect(
            lambda rms: self._input_meter.set_rms_level(
                rms, self._pipeline.segmenter.in_speech if self._pipeline.is_running else None
            )
        )
        self._bridge.output_level.connect(lambda v: self._bar_out_level.setValue(int(v * 100)))
        self._bridge.error_msg.connect(self._on_error_msg)
        self._bridge.download_finished.connect(self._on_download_finished)
        self._bridge.voice_created.connect(self._on_voice_created)
        self._bridge.pipeline_started.connect(self._on_pipeline_started)
        self._bridge.test_speak_done.connect(self._on_test_speak_done)
        self._bridge.gpu_state_changed.connect(self._on_gpu_state_changed)
        self._bridge.wav_saved.connect(self._on_wav_saved)
        self._bridge.noise_calib_done.connect(self._on_noise_calib_done)

    # ──────────────────────────────────────────────────────────
    # 初期化・復元
    # ──────────────────────────────────────────────────────────
    def _populate_initial_data(self) -> None:
        self._initializing = True
        try:
            self._refresh_devices(restore=True, reinit_portaudio=False)
            self._refresh_compute_devices(restore=True)

            self._select_combo_data(self._cmb_tts_model, self._config.get("models.tts_model", "irodori-tts-v5-pdd2"))
            self._select_combo_data(
                self._cmb_asr_model,
                self._config.get("models.asr_model", "haas-ja-v1.5"),
            )
            self._select_combo_data(self._cmb_chibi_reader, self._config.get("models.chibi_reader", "mecari"))
            self._select_combo_data(self._cmb_decoder, self._config.get("models.codec_decoder", "w384-48k"))
            self._sync_preset_combo_from_models()
            self._update_engine_ui_state()
            self._refresh_voices(restore=True)

            self._edt_caption.setText(str(self._config.get("tts.custom_caption", "明るく澄んだ声の若い女性")))
            self._edt_instructions.setText(str(self._config.get("tts.instructions", "")))

            gain = int(round(float(self._config.get("devices.output_gain", 1.0)) * 100))
            self._sld_out_gain.setValue(max(1, min(200, gain)))
            self._lbl_out_gain.setText(f"仮想 {self._sld_out_gain.value()}%")

            mon_gain = int(round(float(self._config.get("devices.monitor_gain", 1.0)) * 100))
            self._sld_mon_gain.setValue(max(1, min(200, mon_gain)))
            self._lbl_mon_gain.setText(f"モニター {self._sld_mon_gain.value()}%")

            speed = int(round(float(self._config.get("tts.speed", 1.0)) * 100))
            self._sld_speed.setValue(max(70, min(150, speed)))
            self._lbl_speed.setText(f"話速 {self._sld_speed.value() / 100:.2f}x")

            sil = int(self._config.get("vad.min_silence_ms", 220))
            self._sld_silence.setValue(max(120, min(800, sil)))
            self._lbl_silence.setText(f"無音確定 {self._sld_silence.value()}ms")

            th_db = float(self._config.get("vad.threshold_db", -38.0))
            self._input_meter.set_threshold_db(th_db, emit=False)

            mon_on = bool(self._config.get("devices.monitor_enabled", True))
            self._chk_monitor.setChecked(mon_on)
            self._apply_monitor_btn_style(mon_on)

            echo_on = bool(self._config.get("devices.echo_suppress", False))
            self._chk_echo.setChecked(echo_on)
            self._apply_echo_btn_style(echo_on)
        finally:
            self._initializing = False

        self._refresh_model_status()
        self._sync_pipeline_params()
        self._start_current_mic_preview()

        in_dev = self._dev_mgr.find_by_id(str(self._cmb_input_mic.currentData() or ""), is_input=True)
        mon_dev = self._dev_mgr.find_by_id(str(self._cmb_monitor.currentData() or ""), is_input=False)
        self._append_log(
            f"起動完了 — 入力: {in_dev.name if in_dev else '未選択'} / "
            f"モニター({'ON' if self._chk_monitor.isChecked() else 'OFF'}): {mon_dev.name if mon_dev else '未選択'}"
        )

    def _select_combo_data(self, combo: QComboBox, data_val: str) -> bool:
        for i in range(combo.count()):
            if combo.itemData(i) == data_val:
                combo.setCurrentIndex(i)
                return True
        return False

    def _refresh_compute_devices(self, restore: bool = False) -> None:
        cur_data = (
            self._config.get("models.tts_device", "")
            if restore
            else self._cmb_compute_dev.currentData()
        )
        self._cmb_compute_dev.blockSignals(True)
        self._cmb_compute_dev.clear()
        devs = self._model_mgr.list_compute_devices()
        for d in devs:
            self._cmb_compute_dev.addItem(d.label, d.id)
        if cur_data and self._select_combo_data(self._cmb_compute_dev, str(cur_data)):
            pass
        else:
            rec = self._model_mgr.get_recommended_gpu_device()
            self._select_combo_data(self._cmb_compute_dev, rec)
        self._cmb_compute_dev.blockSignals(False)

    def _on_rescan_devices_clicked(self) -> None:
        """USBヘッドセット等の抜き差しをOSから再検出する"""
        if self._pipeline.is_running:
            QMessageBox.information(
                self,
                "変換稼働中",
                "変換稼働中はオーディオストリームを使用中のため、一度「■ 変換停止」を押してから再スキャンしてください。",
            )
            return
        self._pipeline.stop_mic_preview()
        self._pipeline.player.stop()
        self._refresh_devices(restore=False, reinit_portaudio=True)
        self._start_current_mic_preview()
        self._save_all_config()
        in_dev = self._dev_mgr.find_by_id(str(self._cmb_input_mic.currentData() or ""), is_input=True)
        mon_dev = self._dev_mgr.find_by_id(str(self._cmb_monitor.currentData() or ""), is_input=False)
        self._append_log(
            f"🔄 デバイス再スキャン完了 — 入力: {in_dev.name if in_dev else 'なし'} / "
            f"モニター: {mon_dev.name if mon_dev else 'なし'}"
        )

    def _refresh_devices(self, restore: bool = False, reinit_portaudio: bool = False) -> None:
        self._dev_mgr.refresh(reinit_portaudio=reinit_portaudio)
        in_id = (
            self._config.get("devices.input_mic_id", DEFAULT_INPUT_ID)
            if restore
            else (self._cmb_input_mic.currentData() or DEFAULT_INPUT_ID)
        )
        out_id = (
            self._config.get("devices.output_mic_id", "")
            if restore
            else (self._cmb_output_mic.currentData() or "")
        )
        mon_id = (
            self._config.get("devices.monitor_speaker_id", DEFAULT_OUTPUT_ID)
            if restore
            else (self._cmb_monitor.currentData() or DEFAULT_OUTPUT_ID)
        )

        # 入力マイクコンボ: 先頭に「Windows既定のマイクに自動追従」＋ 実在するWASAPIマイクのみ
        self._cmb_input_mic.blockSignals(True)
        self._cmb_input_mic.clear()
        os_in = self._dev_mgr.get_os_default_input()
        os_in_label = (
            f"★ Windows既定のマイクに自動追従（現在: {os_in.name}）"
            if os_in
            else "★ Windows既定のマイクに自動追従"
        )
        self._cmb_input_mic.addItem(os_in_label, DEFAULT_INPUT_ID)
        for d in self._dev_mgr.get_input_devices():
            self._cmb_input_mic.addItem(d.display_name, d.device_id)

        if in_id == DEFAULT_INPUT_ID or not self._dev_mgr.find_by_id(str(in_id), is_input=True):
            self._select_combo_data(self._cmb_input_mic, DEFAULT_INPUT_ID)
        else:
            self._select_combo_data(self._cmb_input_mic, str(in_id))
        self._cmb_input_mic.blockSignals(False)

        # 出力マイク (仮想マイク) & モニター出力
        self._cmb_output_mic.blockSignals(True)
        self._cmb_output_mic.clear()
        self._cmb_monitor.blockSignals(True)
        self._cmb_monitor.clear()

        os_out = self._dev_mgr.get_os_default_output()
        os_out_label = (
            f"★ Windows既定の出力に自動追従（現在: {os_out.name}）"
            if os_out
            else "★ Windows既定の出力に自動追従"
        )
        self._cmb_monitor.addItem(os_out_label, DEFAULT_OUTPUT_ID)

        for d in self._dev_mgr.get_output_devices():
            self._cmb_output_mic.addItem(d.display_name, d.device_id)
            self._cmb_monitor.addItem(d.display_name, d.device_id)

        found_out = (
            self._dev_mgr.find_by_id(str(out_id), is_input=False)
            or self._dev_mgr.get_recommended_virtual_output()
        )
        if found_out:
            self._select_combo_data(self._cmb_output_mic, found_out.device_id)

        if mon_id == DEFAULT_OUTPUT_ID or not self._dev_mgr.find_by_id(str(mon_id), is_input=False):
            self._select_combo_data(self._cmb_monitor, DEFAULT_OUTPUT_ID)
        else:
            self._select_combo_data(self._cmb_monitor, str(mon_id))

        self._cmb_output_mic.blockSignals(False)
        self._cmb_monitor.blockSignals(False)
        has_virtual = any(
            self._dev_mgr._is_virtual_mic_output(d.name)
            for d in self._dev_mgr.get_output_devices()
        )
        self._btn_install_vbcable.setVisible(not has_virtual)
        self._sync_pipeline_params()

    def _on_install_vbcable_clicked(self) -> None:
        ans = QMessageBox.question(
            self,
            "仮想マイク (VB-CABLE) の導入案内",
            "Discord / VRChat 等にリアルタイム変換音声を入力するには、\n"
            "仮想オーディオデバイス（VB-CABLE 等）のインストールが必要です。\n\n"
            "※ 自分のヘッドホンでのテスト聴取や WAV 保存だけであれば不要です。\n"
            "※ インストール後は「🔄 デバイス再スキャン」を押すと自動検出されます。\n\n"
            "VB-CABLE 公式サイト (https://vb-audio.com/Cable/) をブラウザで開きますか？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            webbrowser.open("https://vb-audio.com/Cable/")

    def _current_chibi_reader(self) -> str:
        return str(self._cmb_chibi_reader.currentData() or "mecari")

    def _sync_preset_combo_from_models(self) -> None:
        tts_id = str(self._cmb_tts_model.currentData() or "")
        asr_id = str(self._cmb_asr_model.currentData() or "")
        matched = "custom"
        for p in ENGINE_PRESETS:
            if p["tts_model"] == tts_id and p["asr_model"] == asr_id:
                matched = p["id"]
                break
        self._cmb_preset.blockSignals(True)
        self._select_combo_data(self._cmb_preset, matched)
        self._cmb_preset.blockSignals(False)

    def _update_engine_ui_state(self) -> None:
        tts_id = str(self._cmb_tts_model.currentData() or "")
        asr_id = str(self._cmb_asr_model.currentData() or "")
        chibi_tts = is_chibi_model(tts_id)
        both_chibi = chibi_tts and is_chibi_model(asr_id)

        self._cmb_decoder.setVisible(not chibi_tts)
        self._cmb_chibi_reader.setVisible(chibi_tts)
        self._cmb_compute_dev.setEnabled(not both_chibi)
        self._edt_instructions.setEnabled(not chibi_tts)
        if chibi_tts:
            self._btn_add_voice.setText("+ chibi用TTS作成")
            self._btn_add_voice.setToolTip(
                "参照音声から chibi-tts 用カスタムボイス (.gguf) を学習作成、または既存 .gguf をインポートします"
            )
            self._edt_caption.setEnabled(False)
            self._edt_caption.setPlaceholderText("chibi-tts は超軽量CPUモードのため声質キャプション不要")
            self._edt_instructions.setPlaceholderText("chibi-tts は感情指示非対応（超軽量モード）")
        else:
            self._btn_add_voice.setText("+ 音声からTTS作成")
            self._btn_add_voice.setToolTip("参照音声 (WAV/MP3等) から Irodori-TTS ゼロショット声 (.voice.gguf) を即作成します")
            self._edt_caption.setPlaceholderText("カスタム声質キャプション（プリセット選択時）")
            self._edt_instructions.setPlaceholderText("話し方・感情指示（任意 例: 明るく楽しそうに）")
            self._update_caption_field_state()

    def _on_preset_changed(self, *_args) -> None:
        if self._initializing:
            return
        pid = str(self._cmb_preset.currentData() or "")
        for p in ENGINE_PRESETS:
            if p["id"] == pid:
                self._cmb_tts_model.blockSignals(True)
                self._cmb_asr_model.blockSignals(True)
                self._select_combo_data(self._cmb_tts_model, p["tts_model"])
                self._select_combo_data(self._cmb_asr_model, p["asr_model"])
                self._cmb_tts_model.blockSignals(False)
                self._cmb_asr_model.blockSignals(False)
                self._update_engine_ui_state()
                self._refresh_voices(restore=False)
                self._sync_pipeline_params()
                self._save_all_config()
                self._refresh_model_status()
                self._append_log(f"プリセット切替: {p['label']}")
                break

    def _on_engine_model_changed(self, *_args) -> None:
        if self._initializing:
            return
        self._sync_preset_combo_from_models()
        self._update_engine_ui_state()
        self._refresh_voices(restore=False)
        self._on_settings_changed()

    def _refresh_voices(self, restore: bool = False, select_id: Optional[str] = None) -> None:
        want_id = select_id or (
            self._config.get("tts.selected_voice", "")
            if restore
            else (self._cmb_voice.currentData() or "")
        )
        tts_id = str(self._cmb_tts_model.currentData() or "")
        if is_chibi_model(tts_id):
            self._all_voices = self._model_mgr.list_chibi_voices()
        else:
            custom_voices = self._model_mgr.list_custom_voices()
            caption_voices = [
                VoiceEntry(id=p["id"], name=p["name"], caption=p["caption"])
                for p in BUILTIN_CAPTION_VOICES
            ]
            self._all_voices = custom_voices + caption_voices

        self._cmb_voice.blockSignals(True)
        self._cmb_voice.clear()
        for v in self._all_voices:
            self._cmb_voice.addItem(v.name, v.id)
        if want_id and self._select_combo_data(self._cmb_voice, str(want_id)):
            pass
        elif self._cmb_voice.count() > 0:
            self._cmb_voice.setCurrentIndex(0)
        self._cmb_voice.blockSignals(False)
        if not is_chibi_model(tts_id):
            self._update_caption_field_state()
        self._sync_pipeline_params()

    def _refresh_model_status(self) -> None:
        tts_id = str(self._cmb_tts_model.currentData() or "irodori-tts-v5-pdd2")
        asr_id = str(self._cmb_asr_model.currentData() or "haas-ja-v1.5")
        reader = self._current_chibi_reader()

        use_speech = (not is_chibi_model(tts_id)) or (not is_chibi_model(asr_id))
        use_chibi = is_chibi_model(tts_id) or is_chibi_model(asr_id)

        missing: list[str] = []
        if use_speech:
            rt_ok = self._model_mgr.is_runtime_ready()
            fetched = self._model_mgr.get_fetched_models() if rt_ok else {}
            if not rt_ok:
                missing.append("speech.cpp")
            if not is_chibi_model(tts_id) and not fetched.get(tts_id, False):
                missing.append("RDD2")
            if not is_chibi_model(asr_id) and not fetched.get(asr_id, False):
                missing.append("ASR")
            if not fetched.get(VAD_MODEL_ID, False):
                missing.append("VAD")

        if use_chibi:
            need_mecari = is_chibi_model(tts_id) and (reader == "mecari")
            if not self._model_mgr.is_chibi_runtime_ready(require_mecari=need_mecari):
                missing.append("chibi-runtime" + ("+Mecari" if need_mecari else ""))
            if is_chibi_model(tts_id) and not self._model_mgr.is_chibi_model_fetched(tts_id, chibi_reader=reader):
                missing.append("chibi-tts" + ("+Mecari" if need_mecari else "+yomi"))
            if is_chibi_model(asr_id) and not self._model_mgr.is_chibi_model_fetched(asr_id):
                missing.append("chibi-asr")

        if not missing:
            label = "✓ 超軽量CPU準備OK" if (is_chibi_model(tts_id) and is_chibi_model(asr_id)) else "✓ モデル準備OK"
            self._lbl_model_status.setText(label)
            self._lbl_model_status.setProperty("role", "badge-ok")
        else:
            self._lbl_model_status.setText(f"未取得: {', '.join(missing)}")
            self._lbl_model_status.setProperty("role", "badge-warn")

        self._lbl_model_status.style().unpolish(self._lbl_model_status)
        self._lbl_model_status.style().polish(self._lbl_model_status)

    # ──────────────────────────────────────────────────────────
    # パラメータ同期
    # ──────────────────────────────────────────────────────────
    def _current_voice_entry(self) -> Optional[VoiceEntry]:
        vid = str(self._cmb_voice.currentData() or "")
        for v in self._all_voices:
            if v.id == vid:
                return v
        return None

    def _update_caption_field_state(self) -> None:
        v = self._current_voice_entry()
        is_custom = v is not None and v.id == "caption:custom"
        self._edt_caption.setEnabled(is_custom)

    def _sync_pipeline_params(self) -> None:
        v = self._current_voice_entry()
        vid = v.id if v else "caption:bright_female"
        if v and v.id == "caption:custom":
            caption = self._edt_caption.text().strip()
        elif v and not v.is_file_voice:
            caption = v.caption
        else:
            caption = ""

        self._pipeline.update_tts_params(
            voice_id=vid,
            voice_caption=caption,
            instructions=self._edt_instructions.text().strip(),
            codec_decoder=str(self._cmb_decoder.currentData() or "w384-48k"),
            speed=self._sld_speed.value() / 100.0,
            echo_suppress=self._chk_echo.isChecked(),
        )
        self._pipeline.update_vad_params(
            threshold_db=self._input_meter.threshold_db,
            min_silence_ms=self._sld_silence.value(),
        )

        out_dev = self._dev_mgr.find_by_id(str(self._cmb_output_mic.currentData() or ""), is_input=False)
        mon_dev = self._dev_mgr.find_by_id(str(self._cmb_monitor.currentData() or ""), is_input=False)
        out_gain_val = self._sld_out_gain.value() / 100.0
        mon_gain_val = self._sld_mon_gain.value() / 100.0
        self._pipeline.update_output_devices(
            output_device_index=out_dev.index if out_dev else None,
            monitor_device_index=mon_dev.index if mon_dev else None,
            monitor_enabled=self._chk_monitor.isChecked(),
            output_gain=out_gain_val,
            monitor_gain=mon_gain_val,
        )

    def _save_all_config(self) -> None:
        if self._initializing:
            return
        self._config.set("models.preset", self._cmb_preset.currentData(), autosave=False)
        self._config.set("models.tts_model", self._cmb_tts_model.currentData(), autosave=False)
        self._config.set("models.asr_model", self._cmb_asr_model.currentData(), autosave=False)
        self._config.set("models.chibi_reader", self._cmb_chibi_reader.currentData(), autosave=False)
        self._config.set("models.codec_decoder", self._cmb_decoder.currentData(), autosave=False)
        self._config.set("models.tts_device", self._cmb_compute_dev.currentData(), autosave=False)
        self._config.set("models.asr_device", self._cmb_compute_dev.currentData(), autosave=False)
        self._config.set("devices.input_mic_id", self._cmb_input_mic.currentData(), autosave=False)
        self._config.set("devices.output_mic_id", self._cmb_output_mic.currentData(), autosave=False)
        self._config.set("devices.monitor_speaker_id", self._cmb_monitor.currentData(), autosave=False)
        self._config.set("devices.monitor_enabled", self._chk_monitor.isChecked(), autosave=False)
        self._config.set("devices.echo_suppress", self._chk_echo.isChecked(), autosave=False)
        self._config.set("devices.output_gain", self._sld_out_gain.value() / 100.0, autosave=False)
        self._config.set("devices.monitor_gain", self._sld_mon_gain.value() / 100.0, autosave=False)
        self._config.set("tts.selected_voice", self._cmb_voice.currentData(), autosave=False)
        self._config.set("tts.custom_caption", self._edt_caption.text(), autosave=False)
        self._config.set("tts.instructions", self._edt_instructions.text(), autosave=False)
        self._config.set("tts.speed", self._sld_speed.value() / 100.0, autosave=False)
        self._config.set("vad.min_silence_ms", self._sld_silence.value(), autosave=False)
        self._config.set("vad.threshold_db", self._input_meter.threshold_db, autosave=False)
        self._config.save()

    def _apply_monitor_btn_style(self, checked: bool) -> None:
        if checked:
            self._chk_monitor.setText("🔊 モニター: ON")
            self._chk_monitor.setProperty("role", "primary")
        else:
            self._chk_monitor.setText("🔇 モニター: OFF")
            self._chk_monitor.setProperty("role", "")
        self._chk_monitor.style().unpolish(self._chk_monitor)
        self._chk_monitor.style().polish(self._chk_monitor)

    def _apply_echo_btn_style(self, checked: bool) -> None:
        if checked:
            self._chk_echo.setText("エコー防止: ON")
            self._chk_echo.setProperty("role", "accent")
        else:
            self._chk_echo.setText("エコー防止: OFF")
            self._chk_echo.setProperty("role", "")
        self._chk_echo.style().unpolish(self._chk_echo)
        self._chk_echo.style().polish(self._chk_echo)

    def _on_monitor_toggled(self, checked: bool) -> None:
        self._apply_monitor_btn_style(checked)
        if self._initializing:
            return
        self._on_settings_changed()

    def _on_echo_toggled(self, checked: bool) -> None:
        self._apply_echo_btn_style(checked)
        if self._initializing:
            return
        self._on_settings_changed()

    def _start_current_mic_preview(self) -> None:
        in_dev = self._dev_mgr.find_by_id(str(self._cmb_input_mic.currentData() or ""), is_input=True)
        if in_dev is not None:
            self._pipeline.start_mic_preview(in_dev.index)

    def _on_input_mic_changed(self, *_args) -> None:
        if self._initializing:
            return
        self._on_settings_changed()
        self._start_current_mic_preview()

    def _get_current_input_device_index(self) -> Optional[int]:
        in_dev = self._dev_mgr.find_by_id(str(self._cmb_input_mic.currentData() or ""), is_input=True)
        return in_dev.index if in_dev else None

    def _prepare_for_vc_start(self) -> None:
        """VCタブ開始前にASR/TTS側のGPUモデルとマイクプレビューを安全に解放"""
        self._sync_pipeline_params()
        if self._pipeline.is_running or self._pipeline.get_gpu_state() != "unloaded":
            self._pipeline.stop(keep_servers=False, keep_mic_preview=False)
            self._btn_start.setEnabled(True)
            self._btn_stop.setEnabled(False)
        else:
            self._pipeline.stop_mic_preview()

    def _on_vc_progress(self, msg: str, pct: int) -> None:
        if not msg and pct >= 100:
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setVisible(False)
            self._lbl_progress.setVisible(False)
            return
        self._on_progress(msg, pct)

    def _on_vc_state_changed(self) -> None:
        if not self._vc_pipeline.is_running:
            self._start_current_mic_preview()
        self._on_gpu_state_changed(self._pipeline.get_gpu_state())

    def _on_threshold_db_changed(self, db: float) -> None:
        if self._initializing:
            return
        self._pipeline.update_vad_params(threshold_db=db, min_silence_ms=self._sld_silence.value())
        self._vc_tab.sync_external_stream_params()
        self._config.set("vad.threshold_db", db)

    def _on_auto_noise_clicked(self) -> None:
        self._start_current_mic_preview()
        self._btn_auto_noise.setEnabled(False)
        self._btn_auto_noise.setText("測定中(1.5s)...")
        self._append_log("環境ノイズを測定中（1.5秒間黙ったままでお待ちください）...")

        def worker():
            rec_db = self._pipeline.measure_noise_floor_db(1.5)
            self._bridge.noise_calib_done.emit(rec_db)

        threading.Thread(target=worker, daemon=True).start()

    def _on_noise_calib_done(self, rec_db: float) -> None:
        self._btn_auto_noise.setEnabled(True)
        self._btn_auto_noise.setText("ノイズ自動調整")
        self._input_meter.set_threshold_db(rec_db, emit=True)
        self._append_log(f"✅ 有効入力ラインを {rec_db:.1f} dB に自動設定しました")

    def _on_settings_changed(self, *_args) -> None:
        if self._initializing:
            return
        self._sync_pipeline_params()
        self._save_all_config()
        if self._vc_pipeline.is_running or self._vc_pipeline.server.loaded_engine:
            self._vc_tab.on_external_release()
        self._refresh_model_status()

    def _on_monitor_device_changed(self, *_args) -> None:
        if self._initializing:
            return
        if not self._chk_monitor.isChecked():
            self._chk_monitor.setChecked(True)
        self._on_settings_changed()

    def _on_voice_changed(self, *_args) -> None:
        if self._initializing:
            return
        self._update_caption_field_state()
        self._sync_pipeline_params()
        self._save_all_config()
        if self._vc_pipeline.is_running or self._vc_pipeline.server.loaded_engine:
            self._vc_tab.on_external_release()

    def _on_gain_changed(self, val: int) -> None:
        self._lbl_out_gain.setText(f"仮想 {val}%")
        if self._initializing:
            return
        self._sync_pipeline_params()
        self._config.set("devices.output_gain", val / 100.0)

    def _on_monitor_gain_changed(self, val: int) -> None:
        self._lbl_mon_gain.setText(f"モニター {val}%")
        if self._initializing:
            return
        self._sync_pipeline_params()
        self._config.set("devices.monitor_gain", val / 100.0)

    def _on_speed_changed(self, val: int) -> None:
        self._lbl_speed.setText(f"話速 {val / 100:.2f}x")
        if self._initializing:
            return
        self._sync_pipeline_params()
        self._config.set("tts.speed", val / 100.0)

    def _on_silence_changed(self, val: int) -> None:
        self._lbl_silence.setText(f"無音確定 {val}ms")
        if self._initializing:
            return
        self._sync_pipeline_params()
        self._config.set("vad.min_silence_ms", val)

    # ──────────────────────────────────────────────────────────
    # アクション: RDD2ダウンロード（ある場合は再取得）
    # ──────────────────────────────────────────────────────────
    def _set_busy(self, busy: bool) -> None:
        self._busy_task = busy
        self._btn_download_rdd2.setEnabled(not busy and not self._pipeline.is_running)
        self._btn_add_voice.setEnabled(not busy and not self._pipeline.is_running)
        self._btn_start.setEnabled(not busy and not self._pipeline.is_running)
        self._btn_release.setEnabled(not busy and self._pipeline.get_gpu_state() != "unloaded")
        self._btn_test_speak.setEnabled(not busy)

    def _on_download_rdd2_clicked(self) -> None:
        if self._busy_task:
            return
        tts_id = str(self._cmb_tts_model.currentData() or "irodori-tts-v5-pdd2")
        asr_id = str(self._cmb_asr_model.currentData() or "haas-ja-v1.5")
        reader = self._current_chibi_reader()

        if is_chibi_model(tts_id):
            already = self._model_mgr.is_chibi_runtime_ready(
                require_mecari=(reader == "mecari")
            ) and self._model_mgr.is_chibi_model_fetched(tts_id, chibi_reader=reader)
        else:
            already = self._model_mgr.is_runtime_ready() and self._model_mgr.is_model_fetched(tts_id)

        force_redownload = False
        if already:
            ans = QMessageBox.question(
                self,
                "モデル再取得の確認",
                f"すでに {tts_id} がこのフォルダに存在します。\n"
                "削除して最新のモデルデータを再取得しますか？\n\n"
                "（「はい」＝再取得 / 「いいえ」＝選択中の未取得モデルのみ取得）",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                return
            force_redownload = ans == QMessageBox.StandardButton.Yes

        self._pipeline.release_models()

        self._set_busy(True)
        self._progress_bar.setVisible(True)
        self._lbl_progress.setVisible(True)
        self._progress_bar.setValue(0)
        self._append_log(
            f"モデル{'再取得' if force_redownload else 'ダウンロード'}開始: "
            f"TTS={tts_id}, ASR={asr_id}"
            + (f", Reader={reader}" if is_chibi_model(tts_id) else "")
        )

        def worker():
            try:
                self._model_mgr.ensure_all_required(
                    tts_model=tts_id,
                    asr_model=asr_id,
                    force_redownload=force_redownload,
                    chibi_reader=reader,
                    on_progress=self._bridge.progress.emit,
                )
                self._bridge.download_finished.emit(True, "すべてのモデル取得が完了しました！")
            except Exception as exc:
                self._bridge.download_finished.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_download_finished(self, ok: bool, msg: str) -> None:
        self._set_busy(False)
        self._progress_bar.setVisible(False)
        self._lbl_progress.setVisible(False)
        self._refresh_compute_devices(restore=False)
        self._refresh_model_status()
        if ok:
            self._append_log(f"✅ {msg}")
            self.statusBar().showMessage(msg, 5000)
        else:
            self._append_log(f"❌ ダウンロード失敗: {msg}")
            QMessageBox.critical(self, "ダウンロードエラー", msg)

    # ──────────────────────────────────────────────────────────
    # アクション: 既存音声ファイルから TTS ボイス作成
    # ──────────────────────────────────────────────────────────
    def _on_add_voice_clicked(self) -> None:
        if self._busy_task:
            return
        tts_id = str(self._cmb_tts_model.currentData() or "irodori-tts-v5-pdd2")

        if is_chibi_model(tts_id):
            self._on_add_chibi_voice_clicked()
            return

        files, _ = QFileDialog.getOpenFileNames(
            self,
            "TTSボイスの元になる音声ファイルを選択（1〜複数可 / WAV, MP3等）",
            str(get_app_base_dir().parent),
            "音声ファイル (*.wav *.mp3 *.flac *.m4a *.ogg);;すべてのファイル (*.*)",
        )
        if not files:
            return
        paths = [Path(f) for f in files]
        default_name = paths[0].stem
        voice_name, ok = QInputDialog.getText(
            self,
            "TTSボイス名の入力",
            "作成するTTSボイスの名前（英数字・日本語可）:",
            text=default_name,
        )
        if not ok or not voice_name.strip():
            return

        self._set_busy(True)
        self._progress_bar.setVisible(True)
        self._lbl_progress.setVisible(True)
        self._append_log(f"音声 {len(paths)} 件から TTS ボイス「{voice_name}」を作成中...")

        def worker():
            try:
                self._model_mgr.ensure_runtime(on_progress=self._bridge.progress.emit)
                if not self._model_mgr.is_model_fetched(tts_id):
                    self._model_mgr.pull_model(tts_id, on_progress=self._bridge.progress.emit)
                out_path = self._model_mgr.create_voice_from_audio(
                    audio_paths=paths,
                    voice_name=voice_name,
                    tts_model=tts_id,
                    on_progress=self._bridge.progress.emit,
                )
                stem = out_path.name[:-len(".voice.gguf")]
                self._bridge.voice_created.emit(True, f"voice:{stem}", f"ボイス「{stem}」を作成しました")
            except Exception as exc:
                self._bridge.voice_created.emit(False, "", str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_add_chibi_voice_clicked(self) -> None:
        """chibi-tts 用カスタムボイス (.gguf) の作成または既存 .gguf インポート"""
        modes = [
            "参照音声から chibi用TTS (.gguf) をフル学習・作成（推奨・数分〜）",
            "参照音声で試聴2文のみ生成（教師音声の品質確認 / 約30秒）",
            "作成済みの chibi用 .gguf ファイルをインポート",
        ]
        choice, ok = QInputDialog.getItem(
            self,
            "chibi-tts カスタムボイス作成",
            "chibi-tts は超軽量モデルのため、参照音声(10〜30秒)から専用 .gguf を学習生成します。\n方法を選択してください:",
            modes,
            0,
            False,
        )
        if not ok:
            return

        if choice == modes[2]:
            gguf_path_str, _ = QFileDialog.getOpenFileName(
                self,
                "インポートする chibi-tts .gguf ファイルを選択",
                str(get_app_base_dir()),
                "GGUFモデル (*.gguf);;すべてのファイル (*.*)",
            )
            if not gguf_path_str:
                return
            src = Path(gguf_path_str)
            dst_dir = get_chibi_voices_dir()
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / src.name
            if src.resolve() != dst.resolve():
                import shutil
                shutil.copy2(src, dst)
            self._refresh_voices(select_id=f"chibi_file:{dst.stem}")
            self._append_log(f"✅ chibi用ボイスをインポートしました: {dst}")
            return

        ref_str, _ = QFileDialog.getOpenFileName(
            self,
            "chibi用TTSの元になる参照音声 (10〜30秒推奨 / WAV, MP3等) を選択",
            str(get_app_base_dir().parent),
            "音声ファイル (*.wav *.mp3 *.flac *.m4a *.ogg);;すべてのファイル (*.*)",
        )
        if not ref_str:
            return
        ref_path = Path(ref_str)
        voice_name, ok = QInputDialog.getText(
            self,
            "chibi ボイス名（英数字推奨）",
            "作成する chibi ボイスの名前（英数字と _ - のみ、例: my_voice）:",
            text=ref_path.stem,
        )
        if not ok or not voice_name.strip():
            return

        preview_only = choice == modes[1]
        self._set_busy(True)
        self._progress_bar.setVisible(True)
        self._lbl_progress.setVisible(True)
        self._append_log(
            f"chibi-tts カスタムボイス作成開始: 「{voice_name}」"
            + (" (試聴2文のみ)" if preview_only else " (フル学習＋GGUF変換)")
        )

        def worker():
            try:
                out_path = self._chibi_trainer.build_chibi_voice(
                    audio_path=ref_path,
                    voice_name=voice_name,
                    quant="q4",
                    preview_only=preview_only,
                    on_progress=self._bridge.progress.emit,
                    on_log=self._bridge.log_line.emit,
                )
                if preview_only:
                    self._bridge.voice_created.emit(
                        True,
                        "",
                        f"試聴用リファレンス音声を生成しました: {out_path}",
                    )
                else:
                    self._bridge.voice_created.emit(
                        True,
                        f"chibi_file:{out_path.stem}",
                        f"chibi用TTSボイスを作成しました: {out_path}",
                    )
            except Exception as exc:
                self._bridge.voice_created.emit(False, "", str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_voice_created(self, ok: bool, voice_id: str, msg: str) -> None:
        self._set_busy(False)
        self._progress_bar.setVisible(False)
        self._lbl_progress.setVisible(False)
        if ok:
            self._pipeline.tts_server.stop()
            self._on_gpu_state_changed(self._pipeline.get_gpu_state())
            self._refresh_voices(select_id=voice_id)
            self._append_log(f"✅ {msg}")
            self.statusBar().showMessage(msg, 5000)
        else:
            self._append_log(f"❌ ボイス作成エラー: {msg}")
            QMessageBox.critical(self, "ボイス作成エラー", msg)

    def _on_open_voices_folder(self) -> None:
        vdir = get_voices_dir()
        vdir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            subprocess.Popen(["explorer", str(vdir)])

    # ──────────────────────────────────────────────────────────
    # アクション: リアルタイム変換 開始 / 停止 / モデル解放 / WAV保存 / テスト発話
    # ──────────────────────────────────────────────────────────
    def _on_start_clicked(self) -> None:
        if self._busy_task or self._pipeline.is_running:
            return

        in_dev = self._dev_mgr.find_by_id(str(self._cmb_input_mic.currentData() or ""), is_input=True)
        out_dev = self._dev_mgr.find_by_id(str(self._cmb_output_mic.currentData() or ""), is_input=False)
        if not in_dev:
            QMessageBox.warning(self, "デバイス未選択", "入力マイクを選択してください。")
            return
        if not out_dev:
            QMessageBox.warning(self, "デバイス未選択", "出力マイク（仮想マイク）を選択してください。")
            return

        self._sync_pipeline_params()
        self._save_all_config()
        if self._vc_pipeline.is_running or self._vc_pipeline.server.loaded_engine:
            self._vc_tab.on_external_release()

        tts_id = str(self._cmb_tts_model.currentData() or "irodori-tts-v5-pdd2")
        asr_id = str(self._cmb_asr_model.currentData() or "haas-ja-v1.5")
        reader = self._current_chibi_reader()
        dev_id = str(self._cmb_compute_dev.currentData() or "auto")
        sil_ms = self._sld_silence.value()
        vad_th_db = self._input_meter.threshold_db
        voices = [v for v in self._all_voices if v.is_file_voice]

        self._set_busy(True)
        self._progress_bar.setVisible(True)
        self._lbl_progress.setVisible(True)
        self._progress_bar.setRange(0, 0)
        load_target = "CPU (VRAM 0MB)" if (is_chibi_model(tts_id) and is_chibi_model(asr_id)) else "GPU"
        self._lbl_progress.setText(f"ASR ({asr_id}) / TTS ({tts_id}) を{load_target}へロード中...")

        def worker():
            try:
                self._model_mgr.ensure_all_required(
                    tts_model=tts_id,
                    asr_model=asr_id,
                    force_redownload=False,
                    chibi_reader=reader,
                    on_progress=self._bridge.progress.emit,
                )
                self._pipeline.start(
                    input_device_index=in_dev.index,
                    tts_model=tts_id,
                    asr_model=asr_id,
                    tts_device=dev_id,
                    asr_device=dev_id,
                    voices=voices,
                    vad_threshold_db=vad_th_db,
                    vad_min_silence_ms=sil_ms,
                    chibi_reader=reader,
                )
                self._bridge.pipeline_started.emit(True, "")
            except Exception as exc:
                self._bridge.pipeline_started.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_pipeline_started(self, ok: bool, err: str) -> None:
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setVisible(False)
        self._lbl_progress.setVisible(False)
        self._refresh_model_status()
        self._refresh_compute_devices(restore=False)
        self._busy_task = False

        if ok:
            self._btn_start.setEnabled(False)
            self._btn_stop.setEnabled(True)
            self._btn_release.setEnabled(True)
            self._btn_download_rdd2.setEnabled(False)
            self._btn_add_voice.setEnabled(False)
            self._btn_test_speak.setEnabled(True)
            self._lbl_vad_state.setText("🎤 待機中")
            self._lbl_vad_state.setProperty("role", "badge-ok")
            self._lbl_vad_state.style().unpolish(self._lbl_vad_state)
            self._lbl_vad_state.style().polish(self._lbl_vad_state)
            self._lbl_live_text.setText("🎤 変換稼働中 — マイクに向かって話してください")
        else:
            self._set_busy(False)
            self._append_log(f"❌ 起動エラー: {err}")
            QMessageBox.critical(self, "起動エラー", err)

    def _on_stop_clicked(self) -> None:
        self._pipeline.stop(keep_servers=True, keep_mic_preview=True)
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_download_rdd2.setEnabled(True)
        self._btn_add_voice.setEnabled(True)
        self._btn_release.setEnabled(self._pipeline.get_gpu_state() != "unloaded")
        self._lbl_vad_state.setText("一時停止中")
        self._lbl_vad_state.setProperty("role", "badge-idle")
        self._lbl_vad_state.style().unpolish(self._lbl_vad_state)
        self._lbl_vad_state.style().polish(self._lbl_vad_state)
        self._append_log("変換を停止しました（VRAMを空ける場合は右上の「🗑 モデル解放」を押してください）")

    def _on_release_clicked(self) -> None:
        if self._busy_task:
            return
        self._pipeline.release_models()
        self._vc_tab.on_external_release()
        self._start_current_mic_preview()
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_release.setEnabled(False)
        self._btn_download_rdd2.setEnabled(True)
        self._btn_add_voice.setEnabled(True)
        self._lbl_vad_state.setText("停止中")
        self._lbl_vad_state.setProperty("role", "badge-idle")
        self._lbl_vad_state.style().unpolish(self._lbl_vad_state)
        self._lbl_vad_state.style().polish(self._lbl_vad_state)
        self._append_log("🗑 ASR / TTS / VC モデルをすべて解放しました（GPU VRAM 解放完了）")

    def _on_wav_save_toggled(self, checked: bool) -> None:
        self._pipeline.set_wav_save_enabled(checked)
        if checked:
            self._btn_wav_save.setText(f"■ WAV保存中 ({self._saved_wav_count}件)")
            self._btn_wav_save.setProperty("role", "danger")
            self._append_log(f"● WAV保存を開始（保存先: {get_saved_wav_dir()}\\YYYYMMDD\\YYYYMMDD_hhmmss.wav）")
        else:
            self._btn_wav_save.setText(f"● WAV保存: OFF ({self._saved_wav_count}件)" if self._saved_wav_count else "● WAV保存: OFF")
            self._btn_wav_save.setProperty("role", "")
            self._append_log("■ WAV保存を停止しました")
        self._btn_wav_save.style().unpolish(self._btn_wav_save)
        self._btn_wav_save.style().polish(self._btn_wav_save)

    def _on_open_wav_folder(self) -> None:
        wdir = get_saved_wav_dir()
        wdir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            subprocess.Popen(["explorer", str(wdir)])

    def _on_gpu_state_changed(self, state: str) -> None:
        vc_eng = self._vc_pipeline.server.loaded_engine
        if vc_eng:
            if vc_eng == "beatrice_v2":
                self._lbl_gpu_state.setText("⚡ CPU (Beatrice v2): 稼働中")
            else:
                self._lbl_gpu_state.setText(f"🟢 VC ({vc_eng}): 常駐中")
            self._lbl_gpu_state.setProperty("role", "badge-ok")
        elif state == "cpu_chibi":
            self._lbl_gpu_state.setText("⚡ CPU (chibi): 稼働中 (VRAM 0MB)")
            self._lbl_gpu_state.setProperty("role", "badge-ok")
        elif state == "asr_and_tts":
            self._lbl_gpu_state.setText("🟢 GPU: ASR+TTS 常駐中")
            self._lbl_gpu_state.setProperty("role", "badge-ok")
        elif state == "tts_only":
            self._lbl_gpu_state.setText("🟡 GPU: TTS 待機中")
            self._lbl_gpu_state.setProperty("role", "badge-warn")
        elif state == "asr_only":
            self._lbl_gpu_state.setText("🟡 GPU: ASR 待機中")
            self._lbl_gpu_state.setProperty("role", "badge-warn")
        else:
            self._lbl_gpu_state.setText("⚪ GPU: 未ロード")
            self._lbl_gpu_state.setProperty("role", "badge-idle")
        self._lbl_gpu_state.style().unpolish(self._lbl_gpu_state)
        self._lbl_gpu_state.style().polish(self._lbl_gpu_state)
        self._btn_release.setEnabled(not self._busy_task and (state != "unloaded" or bool(vc_eng)))

    def _on_wav_saved(self, wav_path: str) -> None:
        self._saved_wav_count += 1
        if self._btn_wav_save.isChecked():
            self._btn_wav_save.setText(f"■ WAV保存中 ({self._saved_wav_count}件)")
        self._append_log(f"💾 WAV保存: {wav_path}")

    def _on_test_speak_clicked(self) -> None:
        if self._busy_task:
            return
        text = self._edt_test.text().strip()
        if not text:
            return
        self._sync_pipeline_params()
        tts_id = str(self._cmb_tts_model.currentData() or "irodori-tts-v5-pdd2")
        reader = self._current_chibi_reader()
        dev_id = str(self._cmb_compute_dev.currentData() or "auto")
        voices = [v for v in self._all_voices if v.is_file_voice]

        out_dev = self._dev_mgr.find_by_id(str(self._cmb_output_mic.currentData() or ""), is_input=False)
        mon_dev = self._dev_mgr.find_by_id(str(self._cmb_monitor.currentData() or ""), is_input=False)
        mon_info = mon_dev.name if (self._chk_monitor.isChecked() and mon_dev) else "OFF"

        self._btn_test_speak.setEnabled(False)
        self._append_log(
            f"🔊 テスト発話: 「{text}」 → 仮想マイク: {out_dev.name if out_dev else 'なし'} / モニター: {mon_info}"
        )

        def worker():
            try:
                if is_chibi_model(tts_id):
                    self._model_mgr.ensure_chibi_runtime(
                        include_mecari=(reader == "mecari"),
                        on_progress=self._bridge.progress.emit,
                    )
                    for k in self._model_mgr._required_chibi_keys_for_model(tts_id, chibi_reader=reader):
                        self._model_mgr.download_chibi_file(k, on_progress=self._bridge.progress.emit)
                else:
                    self._model_mgr.ensure_runtime(on_progress=self._bridge.progress.emit)
                    if not self._model_mgr.is_model_fetched(tts_id):
                        self._model_mgr.pull_model(tts_id, on_progress=self._bridge.progress.emit)
                res = self._pipeline.speak_text_once(
                    text, tts_id, dev_id, voices, chibi_reader=reader
                )
                self._bridge.test_speak_done.emit(
                    True,
                    f"テスト発話完了: TTS {res.tts_ms:.0f}ms / 音声 {res.audio_duration_s:.2f}s ({res.rtfx:.1f}x)",
                )
            except Exception as exc:
                self._bridge.test_speak_done.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_test_speak_done(self, ok: bool, msg: str) -> None:
        self._btn_test_speak.setEnabled(True)
        self._btn_release.setEnabled(self._pipeline.get_gpu_state() != "unloaded")
        self._progress_bar.setVisible(False)
        self._lbl_progress.setVisible(False)
        if ok:
            self._append_log(f"✅ {msg}")
        else:
            self._append_log(f"❌ テスト発話エラー: {msg}")
            QMessageBox.warning(self, "テスト発話エラー", msg)

    # ──────────────────────────────────────────────────────────
    # 状態更新スロット
    # ──────────────────────────────────────────────────────────
    def _on_progress(self, text: str, pct: int) -> None:
        self._progress_bar.setVisible(True)
        self._lbl_progress.setVisible(True)
        self._lbl_progress.setText(text)
        if pct < 0:
            self._progress_bar.setRange(0, 0)
        else:
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(pct)

    def _on_status_text(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def _on_speech_active(self, active: bool) -> None:
        if not self._pipeline.is_running:
            return
        if active:
            self._lbl_vad_state.setText("🔴 発話検知中")
            self._lbl_vad_state.setProperty("role", "badge-ok")
        else:
            self._lbl_vad_state.setText("🎤 待機中")
            self._lbl_vad_state.setProperty("role", "badge-idle")
        self._lbl_vad_state.style().unpolish(self._lbl_vad_state)
        self._lbl_vad_state.style().polish(self._lbl_vad_state)

    def _on_copy_live_text_clicked(self) -> None:
        text = self._last_recognized_text.strip()
        if not text:
            raw = self._lbl_live_text.text().strip()
            if raw.startswith("🗣 "):
                text = raw[2:].strip()
        if not text:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self._btn_copy_live_text.setText("✓ コピー済")
        QTimer.singleShot(1200, lambda: self._btn_copy_live_text.setText("📋 コピー"))

    def _on_asr_delta(self, text: str) -> None:
        self._lbl_live_text.setText(text)

    def _on_utterance_done(self, text: str, asr_ms: float, tts_ms: float, dur_s: float) -> None:
        total_ms = asr_ms + tts_ms
        rtfx = dur_s / (tts_ms / 1000.0) if tts_ms > 0 else 0.0
        self._last_recognized_text = text
        self._lbl_live_text.setText(f"🗣 {text}")
        asr_str = f"{asr_ms:.0f} ms" if asr_ms > 0.5 else "手動"
        self._lbl_asr_ms.setText(f"ASR: {asr_str}")
        self._lbl_tts_ms.setText(f"TTS: {tts_ms:.0f} ms")
        self._lbl_total_ms.setText(f"合計: {total_ms:.0f} ms")
        self._lbl_rtfx.setText(f"音声 {dur_s:.2f}s ({rtfx:.1f}x)")
        self._append_log(
            f"🗣 「{text}」 [ASR {asr_str} + TTS {tts_ms:.0f}ms = {total_ms:.0f}ms / 音声 {dur_s:.2f}s]"
        )

    def _on_error_msg(self, msg: str) -> None:
        self._append_log(f"⚠️ {msg}")
        self.statusBar().showMessage(msg, 5000)

    def _append_log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self._txt_log.appendPlainText(line)
        try:
            with open(self._log_file_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self._save_all_config()
        self._vc_pipeline.release_models()
        self._pipeline.shutdown()
        super().closeEvent(event)
