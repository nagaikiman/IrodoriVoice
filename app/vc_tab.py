"""リアルタイム VC タブUI (Beatrice v2 VST3 直接ホスト・Python不要・CPU超軽量)"""
from __future__ import annotations

import threading
import webbrowser
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QObject, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.config import ConfigManager
from app.constants import get_app_base_dir
from app.vc_constants import (
    BEATRICE_OFFICIAL_URL,
    resolve_beatrice_vst3_path,
)
from app.vc_pipeline import RealtimeVCPipeline, VCModelManager


class _NoWheelCombo(QComboBox):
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


class _NoWheelSlider(QSlider):
    def __init__(self, orientation: Qt.Orientation, parent: Optional[QWidget] = None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def wheelEvent(self, event) -> None:
        event.ignore()


def _flabel(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("role", "field-label")
    return lbl


class _VCBridge(QObject):
    started = Signal(bool, str)
    test_done = Signal(bool, str)
    infer_done = Signal(float, int)
    log_line = Signal(str)
    error_msg = Signal(str)


class RealtimeVCTab(QWidget):
    """タブ2: リアルタイム VC (Beatrice v2 直接ホスト — CPU超軽量 / VRAM 0MB / Python不要)"""

    def __init__(
        self,
        config: ConfigManager,
        vc_pipeline: RealtimeVCPipeline,
        get_input_device_index: Callable[[], Optional[int]],
        get_threshold_db: Callable[[], float],
        get_echo_suppress: Callable[[], bool],
        before_start_callback: Callable[[], None],
        on_log: Callable[[str], None],
        on_progress: Callable[[str, int], None],
        on_state_changed: Callable[[], None],
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._config = config
        self._vc = vc_pipeline
        self._vc_mgr = VCModelManager()
        self._get_in_idx = get_input_device_index
        self._get_th_db = get_threshold_db
        self._get_echo = get_echo_suppress
        self._before_start = before_start_callback
        self._on_log = on_log
        self._on_progress = on_progress
        self._on_state_changed = on_state_changed

        self._initializing = True
        self._busy = False
        self._bridge = _VCBridge()

        self._build_ui()
        self._connect_signals()
        self._populate()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        # 1. VC ライブ制御カード
        ctrl_box = QGroupBox("リアルタイム VC ライブ制御（Beatrice v2 — CPU超軽量 / VRAM 0MB）")
        ctrl_lay = QVBoxLayout(ctrl_box)
        ctrl_lay.setSpacing(8)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._btn_start = QPushButton("▶ VC リアルタイム変換 開始")
        self._btn_start.setProperty("role", "primary")
        self._btn_start.setMinimumHeight(40)

        self._btn_stop = QPushButton("■ 停止")
        self._btn_stop.setProperty("role", "danger")
        self._btn_stop.setMinimumHeight(40)
        self._btn_stop.setEnabled(False)

        self._btn_test_wav = QPushButton("🔊 WAVファイル変換テスト")
        self._btn_test_wav.setProperty("role", "accent")
        self._btn_test_wav.setMinimumHeight(40)
        self._btn_test_wav.setToolTip("既存のWAVファイルを Beatrice v2 で変換・再生・保存して音質と速度を確認します")

        btn_row.addWidget(self._btn_start, 3)
        btn_row.addWidget(self._btn_stop, 1)
        btn_row.addWidget(self._btn_test_wav, 2)
        ctrl_lay.addLayout(btn_row)

        met_row = QHBoxLayout()
        met_row.setSpacing(8)
        self._lbl_vc_state = QLabel("停止中")
        self._lbl_vc_state.setProperty("role", "badge-idle")
        self._lbl_infer_ms = QLabel("推論: --- ms")
        self._lbl_infer_ms.setProperty("role", "metric")
        self._lbl_chunk_info = QLabel("チャンク: 160 ms")
        self._lbl_chunk_info.setProperty("role", "metric")
        self._lbl_engine_dev = QLabel("デバイス: 未ロード")
        self._lbl_engine_dev.setProperty("role", "metric")
        met_row.addWidget(self._lbl_vc_state)
        met_row.addWidget(self._lbl_infer_ms, 1)
        met_row.addWidget(self._lbl_chunk_info, 1)
        met_row.addWidget(self._lbl_engine_dev, 2)
        ctrl_lay.addLayout(met_row)
        root.addWidget(ctrl_box)

        # 2. Beatrice v2 プラグイン & モデル設定カード
        eng_box = QGroupBox("Beatrice v2 プラグイン & 話者モデル設定（自動検出・設定記憶）")
        eng_lay = QVBoxLayout(eng_box)
        eng_lay.setSpacing(8)

        desc = QLabel(
            "Beatrice v2 VST3 と同梱モデル (.toml) を voices フォルダから自動検出し、選択内容を記憶します。"
            "Python / CUDA 不要・CPU のみ (VRAM 0MB) で超低遅延動作します。"
        )
        desc.setProperty("role", "muted")
        desc.setWordWrap(True)
        eng_lay.addWidget(desc)

        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(8)

        # 0行目: .vst3 プラグイン
        g.addWidget(_flabel("Beatrice (.vst3):"), 0, 0)
        self._cmb_beatrice_vst = _NoWheelCombo()
        g.addWidget(self._cmb_beatrice_vst, 0, 1)
        self._btn_browse_vst = QPushButton("参照...")
        self._btn_browse_vst.setMinimumHeight(32)
        g.addWidget(self._btn_browse_vst, 0, 2)
        self._btn_rescan_models = QPushButton("🔄 再スキャン")
        self._btn_rescan_models.setMinimumHeight(32)
        g.addWidget(self._btn_rescan_models, 0, 3)

        # 1行目: モデル .toml
        g.addWidget(_flabel("モデル (.toml):"), 1, 0)
        self._cmb_beatrice_toml = _NoWheelCombo()
        g.addWidget(self._cmb_beatrice_toml, 1, 1)
        self._btn_browse_toml = QPushButton("参照...")
        self._btn_browse_toml.setMinimumHeight(32)
        g.addWidget(self._btn_browse_toml, 1, 2)
        self._btn_open_beatrice = QPushButton("🌐 公式DL")
        self._btn_open_beatrice.setMinimumHeight(32)
        self._btn_open_beatrice.setToolTip(f"Beatrice v2 公式サイト ({BEATRICE_OFFICIAL_URL}) を開きます")
        g.addWidget(self._btn_open_beatrice, 1, 3)

        # 2行目: 話者選択
        g.addWidget(_flabel("話者 (Voice):"), 2, 0)
        self._cmb_voice = _NoWheelCombo()
        g.addWidget(self._cmb_voice, 2, 1, 1, 3)

        g.setColumnStretch(1, 1)
        eng_lay.addLayout(g)
        root.addWidget(eng_box)

        # 3. リアルタイム音質・遅延調整カード
        tune_box = QGroupBox("声質・ピッチ & リアルタイム低遅延パラメータ")
        tg = QGridLayout(tune_box)
        tg.setHorizontalSpacing(10)
        tg.setVerticalSpacing(8)

        tg.addWidget(_flabel("ピッチ (半音):"), 0, 0)
        self._sld_pitch = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_pitch.setRange(-12, 12)
        self._sld_pitch.setValue(0)
        self._lbl_pitch = QLabel("0 半音")
        self._lbl_pitch.setMinimumWidth(68)
        tg.addWidget(self._sld_pitch, 0, 1)
        tg.addWidget(self._lbl_pitch, 0, 2)

        tg.addWidget(_flabel("フォルマント:"), 0, 3)
        self._sld_b_formant = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_b_formant.setRange(-20, 20)  # -2.0 ~ +2.0 st
        self._sld_b_formant.setValue(0)
        self._lbl_b_formant = QLabel("+0.0 st")
        self._lbl_b_formant.setMinimumWidth(62)
        tg.addWidget(self._sld_b_formant, 0, 4)
        tg.addWidget(self._lbl_b_formant, 0, 5)

        tg.addWidget(_flabel("チャンク長:"), 1, 0)
        self._sld_chunk = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_chunk.setRange(80, 400)
        self._sld_chunk.setSingleStep(20)
        self._sld_chunk.setValue(160)
        self._lbl_chunk = QLabel("160 ms")
        self._lbl_chunk.setMinimumWidth(68)
        tg.addWidget(self._sld_chunk, 1, 1)
        tg.addWidget(self._lbl_chunk, 1, 2)

        tg.setColumnStretch(1, 1)
        tg.setColumnStretch(4, 1)
        root.addWidget(tune_box)
        root.addStretch(1)

    def _connect_signals(self) -> None:
        self._btn_start.clicked.connect(self._on_start_clicked)
        self._btn_stop.clicked.connect(self._on_stop_clicked)
        self._btn_test_wav.clicked.connect(self._on_test_wav_clicked)
        self._btn_rescan_models.clicked.connect(self._rescan_all)
        self._btn_browse_vst.clicked.connect(self._on_browse_vst)
        self._btn_browse_toml.clicked.connect(self._on_browse_toml)
        self._btn_open_beatrice.clicked.connect(lambda: webbrowser.open(BEATRICE_OFFICIAL_URL))

        self._cmb_beatrice_vst.currentIndexChanged.connect(self._on_vst_changed)
        self._cmb_beatrice_toml.currentIndexChanged.connect(self._on_toml_changed)
        self._cmb_voice.currentIndexChanged.connect(self._on_param_changed)
        self._sld_pitch.valueChanged.connect(self._on_param_changed)
        self._sld_b_formant.valueChanged.connect(self._on_param_changed)
        self._sld_chunk.valueChanged.connect(self._on_param_changed)

        self._bridge.started.connect(self._on_started_ui)
        self._bridge.test_done.connect(self._on_test_done_ui)
        self._bridge.infer_done.connect(self._on_infer_done_ui)
        self._bridge.log_line.connect(self._on_log)
        self._bridge.error_msg.connect(self._on_runtime_error)

        self._vc.on_log = self._bridge.log_line.emit
        self._vc.on_infer_done = self._bridge.infer_done.emit
        self._vc.on_error = self._bridge.error_msg.emit

    def _populate(self) -> None:
        self._initializing = True
        try:
            self._sld_pitch.setValue(int(self._config.get("vc.pitch_shift", 0)))
            self._sld_b_formant.setValue(int(round(float(self._config.get("vc.beatrice_formant", 0.0)) * 10)))
            self._sld_chunk.setValue(int(self._config.get("vc.chunk_ms", 160)))
            self._rescan_all()
            self._update_labels()
            self._sync_stream_params()
        finally:
            self._initializing = False

    def _format_path_label(self, p: Path) -> str:
        base = get_app_base_dir()
        try:
            rel = p.resolve().relative_to(base.resolve())
            return f"{p.name} ({rel.parent})"
        except Exception:
            return f"{p.name} ({p.parent})"

    def _rescan_all(self) -> None:
        # 1. Beatrice v2 VST3（保存済みパスが実在すれば自動検出に無くても必ず保持）
        saved_vst = str(self._cmb_beatrice_vst.currentData() or self._config.get("vc.beatrice_vst3_path", "")).strip()
        resolved_saved_vst = resolve_beatrice_vst3_path(Path(saved_vst)) if saved_vst else None

        vsts = self._vc_mgr.list_beatrice_vst3()
        seen_v: set[str] = {str(v.resolve()).lower() for v in vsts}
        if resolved_saved_vst is not None and str(resolved_saved_vst.resolve()).lower() not in seen_v:
            vsts.insert(0, resolved_saved_vst)

        self._cmb_beatrice_vst.blockSignals(True)
        self._cmb_beatrice_vst.clear()
        for v in vsts:
            self._cmb_beatrice_vst.addItem(self._format_path_label(v), str(v))
        if self._cmb_beatrice_vst.count() == 0:
            self._cmb_beatrice_vst.addItem("(Beatrice v2 .vst3 未検出 — 公式DL後に voices へ配置または「参照...」)", "")
        else:
            target = str(resolved_saved_vst) if resolved_saved_vst else ""
            pos = self._cmb_beatrice_vst.findData(target) if target else -1
            self._cmb_beatrice_vst.setCurrentIndex(pos if pos >= 0 else 0)
        self._cmb_beatrice_vst.blockSignals(False)

        # 2. Beatrice v2 モデル .toml
        self._refresh_toml_list()

        if not self._initializing:
            self._save_vc_config()

    def _refresh_toml_list(self) -> None:
        cur_vst_str = str(self._cmb_beatrice_vst.currentData() or "").strip()
        cur_vst = Path(cur_vst_str) if cur_vst_str and Path(cur_vst_str).exists() else None

        saved_toml = str(
            self._cmb_beatrice_toml.currentData() or self._config.get("vc.beatrice_model_toml_path", "")
        ).strip()
        saved_toml_p = Path(saved_toml) if saved_toml and Path(saved_toml).is_file() else None

        tomls = self._vc_mgr.list_beatrice_models(cur_vst)
        seen_t: set[str] = {str(t.resolve()).lower() for t in tomls}
        if saved_toml_p is not None and str(saved_toml_p.resolve()).lower() not in seen_t:
            tomls.insert(0, saved_toml_p)

        self._cmb_beatrice_toml.blockSignals(True)
        self._cmb_beatrice_toml.clear()
        for t in tomls:
            self._cmb_beatrice_toml.addItem(self._format_path_label(t), str(t))
        if self._cmb_beatrice_toml.count() == 0:
            self._cmb_beatrice_toml.addItem("(モデル .toml 未検出 — 同梱モデルフォルダを配置または「参照...」)", "")
        else:
            target = str(saved_toml_p) if saved_toml_p else ""
            pos = self._cmb_beatrice_toml.findData(target) if target else -1
            self._cmb_beatrice_toml.setCurrentIndex(pos if pos >= 0 else 0)
        self._cmb_beatrice_toml.blockSignals(False)

        self._refresh_voice_list()

    def _refresh_voice_list(self) -> None:
        toml_str = str(self._cmb_beatrice_toml.currentData() or "").strip()
        toml_p = Path(toml_str) if toml_str and Path(toml_str).is_file() else None
        want_spk = self._cmb_voice.currentData()
        if want_spk is None:
            want_spk = int(self._config.get("vc.beatrice_speaker_id", 0))

        voices = self._vc_mgr.list_beatrice_voices(toml_p)
        if not voices:
            voices = [(i, f"Voice {i}") for i in range(16)]

        self._cmb_voice.blockSignals(True)
        self._cmb_voice.clear()
        for vid, vname in voices:
            self._cmb_voice.addItem(f"ID {vid}: {vname}", vid)
        pos = self._cmb_voice.findData(int(want_spk))
        self._cmb_voice.setCurrentIndex(pos if pos >= 0 else 0)
        self._cmb_voice.blockSignals(False)

    def _on_vst_changed(self, *_args) -> None:
        self._refresh_toml_list()
        if not self._initializing:
            self._save_vc_config()

    def _on_toml_changed(self, *_args) -> None:
        self._refresh_voice_list()
        if not self._initializing:
            self._save_vc_config()

    def _update_labels(self) -> None:
        self._lbl_pitch.setText(f"{self._sld_pitch.value():+d} 半音" if self._sld_pitch.value() != 0 else "0 半音")
        self._lbl_b_formant.setText(f"{self._sld_b_formant.value() / 10:+.1f} st")
        self._lbl_chunk.setText(f"{self._sld_chunk.value()} ms")
        self._lbl_chunk_info.setText(f"チャンク: {self._sld_chunk.value()} ms")

    def _sync_stream_params(self) -> None:
        self._vc.update_stream_params(
            threshold_db=self._get_th_db(),
            chunk_ms=self._sld_chunk.value(),
            echo_suppress=self._get_echo(),
        )

    def sync_external_stream_params(self) -> None:
        """メインウィンドウ側の有効入力ライン・エコー防止変更を同期"""
        self._sync_stream_params()

    def _build_load_cfg(self) -> dict:
        spk = self._cmb_voice.currentData()
        return {
            "engine": "beatrice_v2",
            "vst3_path": str(self._cmb_beatrice_vst.currentData() or ""),
            "model_toml_path": str(self._cmb_beatrice_toml.currentData() or ""),
            "speaker_id": int(spk) if spk is not None else 0,
            "pitch_shift": self._sld_pitch.value(),
            "formant_shift": self._sld_b_formant.value() / 10.0,
        }

    def _save_vc_config(self) -> None:
        if self._initializing:
            return
        spk = self._cmb_voice.currentData()
        self._config.set("vc.engine", "beatrice_v2", autosave=False)
        self._config.set("vc.beatrice_vst3_path", self._cmb_beatrice_vst.currentData() or "", autosave=False)
        self._config.set("vc.beatrice_model_toml_path", self._cmb_beatrice_toml.currentData() or "", autosave=False)
        self._config.set("vc.beatrice_speaker_id", int(spk) if spk is not None else 0, autosave=False)
        self._config.set("vc.beatrice_formant", self._sld_b_formant.value() / 10.0, autosave=False)
        self._config.set("vc.pitch_shift", self._sld_pitch.value(), autosave=False)
        self._config.set("vc.chunk_ms", self._sld_chunk.value(), autosave=False)
        self._config.save()

    def _on_param_changed(self, *_args) -> None:
        self._update_labels()
        if self._initializing:
            return
        self._sync_stream_params()
        self._save_vc_config()
        if self._vc.is_running:
            self._vc.server.update_params(self._build_load_cfg())

    def _on_browse_vst(self) -> None:
        start_dir = str(get_app_base_dir() / "voices")
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Beatrice v2 VST3 (.vst3) を選択", start_dir, "VST3 プラグイン (*.vst3)"
        )
        if not path_str:
            return
        resolved = resolve_beatrice_vst3_path(Path(path_str))
        if resolved is None:
            QMessageBox.warning(self, "VST3 選択エラー", "有効な .vst3 ファイルが見つかりませんでした。")
            return
        pos = self._cmb_beatrice_vst.findData(str(resolved))
        if pos < 0:
            self._cmb_beatrice_vst.insertItem(0, self._format_path_label(resolved), str(resolved))
            pos = 0
        self._cmb_beatrice_vst.setCurrentIndex(pos)
        self._save_vc_config()

    def _on_browse_toml(self) -> None:
        start_dir = str(get_app_base_dir() / "voices")
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Beatrice v2 モデル (.toml) を選択", start_dir, "Beatrice モデル (*.toml)"
        )
        if not path_str:
            return
        p = Path(path_str)
        pos = self._cmb_beatrice_toml.findData(str(p))
        if pos < 0:
            self._cmb_beatrice_toml.insertItem(0, self._format_path_label(p), str(p))
            pos = 0
        self._cmb_beatrice_toml.setCurrentIndex(pos)
        self._save_vc_config()

    def _validate_before_run(self, cfg: dict) -> Optional[str]:
        if not cfg.get("vst3_path"):
            return (
                "Beatrice v2 の .vst3 プラグインが選択されていません。\n"
                "公式サイトからダウンロードして voices フォルダへ配置するか「参照...」で選択してください。"
            )
        if not cfg.get("model_toml_path"):
            return (
                "Beatrice v2 のモデルファイル (.toml) が選択されていません。\n"
                "同梱のモデルフォルダ（例: beatrice_paraphernalia_jvs/*.toml）を配置または「参照...」で選択してください。"
            )
        return None

    def _on_start_clicked(self) -> None:
        if self._busy or self._vc.is_running:
            return
        in_idx = self._get_in_idx()
        if in_idx is None:
            QMessageBox.warning(self, "マイク未選択", "上部の「入力マイク」を選択してください。")
            return
        cfg = self._build_load_cfg()
        err = self._validate_before_run(cfg)
        if err:
            QMessageBox.warning(self, "モデル未設定", err)
            return

        self._save_vc_config()
        self._sync_stream_params()
        self._before_start()

        self._busy = True
        self._btn_start.setEnabled(False)
        self._btn_test_wav.setEnabled(False)
        self._lbl_vc_state.setText("起動中...")
        self._lbl_vc_state.setProperty("role", "badge-warn")
        self._lbl_vc_state.style().unpolish(self._lbl_vc_state)
        self._lbl_vc_state.style().polish(self._lbl_vc_state)

        def worker():
            try:
                info = self._vc.start(in_idx, cfg)
                self._bridge.started.emit(True, f"{info.get('model')} / {info.get('device')}")
            except Exception as exc:
                self._bridge.started.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_started_ui(self, ok: bool, detail: str) -> None:
        self._busy = False
        if ok:
            self._btn_start.setEnabled(False)
            self._btn_stop.setEnabled(True)
            self._btn_test_wav.setEnabled(False)
            self._lbl_vc_state.setText("● VC稼働中")
            self._lbl_vc_state.setProperty("role", "badge-live")
            self._lbl_engine_dev.setText(f"デバイス: {self._vc.server.loaded_device}")
            self._on_log(f"✅ リアルタイム VC 開始 ({detail})")
        else:
            self._btn_start.setEnabled(True)
            self._btn_stop.setEnabled(False)
            self._btn_test_wav.setEnabled(True)
            self._lbl_vc_state.setText("停止中")
            self._lbl_vc_state.setProperty("role", "badge-idle")
            self._on_log(f"❌ VC 開始エラー: {detail}")
            QMessageBox.critical(self, "VC 起動エラー", detail)
        self._lbl_vc_state.style().unpolish(self._lbl_vc_state)
        self._lbl_vc_state.style().polish(self._lbl_vc_state)
        self._on_state_changed()

    def _on_stop_clicked(self) -> None:
        self._vc.stop(unload=False)
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_test_wav.setEnabled(True)
        self._lbl_vc_state.setText("停止中")
        self._lbl_vc_state.setProperty("role", "badge-idle")
        self._lbl_vc_state.style().unpolish(self._lbl_vc_state)
        self._lbl_vc_state.style().polish(self._lbl_vc_state)
        self._on_log("■ リアルタイム VC を停止しました")
        self._on_state_changed()

    def on_external_release(self) -> None:
        """メインウィンドウの「モデル解放」やタブ1開始時に安全停止"""
        self._vc.release_models()
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_test_wav.setEnabled(True)
        self._lbl_vc_state.setText("停止中")
        self._lbl_vc_state.setProperty("role", "badge-idle")
        self._lbl_vc_state.style().unpolish(self._lbl_vc_state)
        self._lbl_vc_state.style().polish(self._lbl_vc_state)
        self._lbl_engine_dev.setText("デバイス: 未ロード")
        self._lbl_infer_ms.setText("推論: --- ms")

    def _on_test_wav_clicked(self) -> None:
        if self._busy or self._vc.is_running:
            return
        cfg = self._build_load_cfg()
        err = self._validate_before_run(cfg)
        if err:
            QMessageBox.warning(self, "モデル未設定", err)
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self, "変換テストする WAV ファイルを選択", str(get_app_base_dir()), "WAV 音声 (*.wav)"
        )
        if not path_str:
            return
        self._save_vc_config()
        self._before_start()
        self._busy = True
        self._btn_start.setEnabled(False)
        self._btn_test_wav.setEnabled(False)
        self._on_log(f"🔊 WAV 変換テスト開始 (Beatrice v2): {Path(path_str).name}")

        def worker():
            try:
                out_p, ms, dur = self._vc.test_convert_wav(Path(path_str), cfg)
                self._bridge.test_done.emit(
                    True, f"変換完了: {ms:.0f} ms (音声 {dur:.2f}s) → {out_p}"
                )
            except Exception as exc:
                self._bridge.test_done.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_test_done_ui(self, ok: bool, msg: str) -> None:
        self._busy = False
        self._btn_start.setEnabled(True)
        self._btn_test_wav.setEnabled(True)
        self._lbl_engine_dev.setText(f"デバイス: {self._vc.server.loaded_device or '未ロード'}")
        if ok:
            self._on_log(f"✅ {msg}")
        else:
            self._on_log(f"❌ WAV 変換テスト失敗: {msg}")
            QMessageBox.critical(self, "WAV 変換テストエラー", msg)
        self._on_state_changed()

    def _on_infer_done_ui(self, infer_ms: float, chunk_ms: int) -> None:
        self._lbl_infer_ms.setText(f"推論: {infer_ms:.0f} ms")
        self._lbl_chunk_info.setText(f"チャンク: {chunk_ms} ms")

    def _on_runtime_error(self, msg: str) -> None:
        self._on_log(f"⚠️ {msg}")
