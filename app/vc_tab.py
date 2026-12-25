"""リアルタイム VC / RVC タブUI (RVC v2 / Seed-VC / Beatrice v2 切替・調整パネル)"""
from __future__ import annotations

import threading
import webbrowser
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QObject, Signal
from PySide6.QtWidgets import (
    QCheckBox,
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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.config import ConfigManager
from app.constants import get_app_base_dir
from app.vc_constants import (
    BEATRICE_OFFICIAL_URL,
    RVC_F0_METHODS,
    VC_ENGINES,
)
from app.vc_pipeline import RVCModelEntry, RealtimeVCPipeline, VCModelManager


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
    setup_done = Signal(bool, str)
    infer_done = Signal(float, int)
    log_line = Signal(str)
    error_msg = Signal(str)
    progress = Signal(str, int)


class RealtimeVCTab(QWidget):
    """タブ2: リアルタイム VC / RVC (1. RVC v2 / 3. Seed-VC / 4. Beatrice v2 切替)"""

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

        self._rvc_entries: list[RVCModelEntry] = []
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
        ctrl_box = QGroupBox("リアルタイム VC / RVC ライブ制御")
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
        self._btn_test_wav.setToolTip("既存のWAVファイルを現在のVCエンジンで変換・再生・保存して品質と速度を比較します")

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
        self._lbl_chunk_info = QLabel("チャンク: 320 ms")
        self._lbl_chunk_info.setProperty("role", "metric")
        self._lbl_engine_dev = QLabel("デバイス: 未ロード")
        self._lbl_engine_dev.setProperty("role", "metric")
        met_row.addWidget(self._lbl_vc_state)
        met_row.addWidget(self._lbl_infer_ms, 1)
        met_row.addWidget(self._lbl_chunk_info, 1)
        met_row.addWidget(self._lbl_engine_dev, 2)
        ctrl_lay.addLayout(met_row)
        root.addWidget(ctrl_box)

        # 2. エンジン選択 & エンジン別設定カード
        eng_box = QGroupBox("VC エンジン選択 & モデル設定（1. RVC v2 / 3. Seed-VC / 4. Beatrice v2）")
        eng_lay = QVBoxLayout(eng_box)
        eng_lay.setSpacing(8)

        top_grid = QGridLayout()
        top_grid.setHorizontalSpacing(10)
        top_grid.setVerticalSpacing(6)
        top_grid.addWidget(_flabel("VC エンジン:"), 0, 0)
        self._cmb_engine = _NoWheelCombo()
        for e in VC_ENGINES:
            self._cmb_engine.addItem(e["label"], e["id"])
        top_grid.addWidget(self._cmb_engine, 0, 1)
        self._btn_rescan_models = QPushButton("🔄 モデル再読込")
        self._btn_rescan_models.setMinimumHeight(32)
        top_grid.addWidget(self._btn_rescan_models, 0, 2)
        top_grid.setColumnStretch(1, 1)
        eng_lay.addLayout(top_grid)

        self._lbl_engine_desc = QLabel("")
        self._lbl_engine_desc.setProperty("role", "muted")
        self._lbl_engine_desc.setWordWrap(True)
        eng_lay.addWidget(self._lbl_engine_desc)

        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_rvc_page())       # index 0
        self._stack.addWidget(self._build_seed_vc_page())   # index 1
        self._stack.addWidget(self._build_beatrice_page())  # index 2
        eng_lay.addWidget(self._stack)
        root.addWidget(eng_box)

        # 3. 共通 リアルタイム音質・遅延調整カード
        tune_box = QGroupBox("共通 ピッチ & リアルタイム低遅延パラメータ")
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

        tg.addWidget(_flabel("チャンク長:"), 0, 3)
        self._sld_chunk = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_chunk.setRange(120, 800)
        self._sld_chunk.setSingleStep(20)
        self._sld_chunk.setValue(320)
        self._lbl_chunk = QLabel("320 ms")
        self._lbl_chunk.setMinimumWidth(62)
        tg.addWidget(self._sld_chunk, 0, 4)
        tg.addWidget(self._lbl_chunk, 0, 5)

        tg.addWidget(_flabel("コンテキスト余剰:"), 1, 0)
        self._sld_extra = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_extra.setRange(0, 1000)
        self._sld_extra.setSingleStep(50)
        self._sld_extra.setValue(400)
        self._lbl_extra = QLabel("400 ms")
        self._lbl_extra.setMinimumWidth(68)
        tg.addWidget(self._sld_extra, 1, 1)
        tg.addWidget(self._lbl_extra, 1, 2)

        tg.addWidget(_flabel("クロスフェード:"), 1, 3)
        self._sld_xfade = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_xfade.setRange(10, 120)
        self._sld_xfade.setSingleStep(5)
        self._sld_xfade.setValue(40)
        self._lbl_xfade = QLabel("40 ms")
        self._lbl_xfade.setMinimumWidth(62)
        tg.addWidget(self._sld_xfade, 1, 4)
        tg.addWidget(self._lbl_xfade, 1, 5)

        tg.setColumnStretch(1, 1)
        tg.setColumnStretch(4, 1)
        root.addWidget(tune_box)
        root.addStretch(1)

    def _build_rvc_page(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 4, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(8)

        g.addWidget(_flabel("RVC モデル (.pth):"), 0, 0)
        self._cmb_rvc_model = _NoWheelCombo()
        g.addWidget(self._cmb_rvc_model, 0, 1)
        self._btn_browse_rvc = QPushButton("参照...")
        self._btn_browse_rvc.setMinimumHeight(32)
        g.addWidget(self._btn_browse_rvc, 0, 2)
        self._btn_setup_rvc = QPushButton("⬇ RVC環境導入")
        self._btn_setup_rvc.setProperty("role", "accent")
        self._btn_setup_rvc.setMinimumHeight(32)
        self._btn_setup_rvc.setToolTip("現在のPython環境（無ければtools/vc/.venv）へPyTorchとrvc-pythonを自動導入します")
        g.addWidget(self._btn_setup_rvc, 0, 3)

        g.addWidget(_flabel("F0 ピッチ抽出器:"), 1, 0)
        self._cmb_f0 = _NoWheelCombo()
        for fid, flbl in RVC_F0_METHODS:
            self._cmb_f0.addItem(flbl, fid)
        g.addWidget(self._cmb_f0, 1, 1, 1, 3)

        g.addWidget(_flabel("Index率 / Protect:"), 2, 0)
        row = QHBoxLayout()
        row.setSpacing(8)
        self._lbl_idx_rate = QLabel("Index 0.50")
        self._lbl_idx_rate.setMinimumWidth(72)
        self._sld_idx_rate = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_idx_rate.setRange(0, 100)
        self._sld_idx_rate.setValue(50)
        self._lbl_protect = QLabel("Protect 0.33")
        self._lbl_protect.setMinimumWidth(82)
        self._sld_protect = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_protect.setRange(0, 50)
        self._sld_protect.setValue(33)
        row.addWidget(self._lbl_idx_rate)
        row.addWidget(self._sld_idx_rate, 1)
        row.addWidget(self._lbl_protect)
        row.addWidget(self._sld_protect, 1)
        g.addLayout(row, 2, 1, 1, 3)

        g.setColumnStretch(1, 1)
        return w

    def _build_seed_vc_page(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 4, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(8)

        g.addWidget(_flabel("参照音声 (WAV):"), 0, 0)
        self._cmb_seed_ref = _NoWheelCombo()
        g.addWidget(self._cmb_seed_ref, 0, 1)
        self._btn_browse_seed_ref = QPushButton("参照...")
        self._btn_browse_seed_ref.setMinimumHeight(32)
        g.addWidget(self._btn_browse_seed_ref, 0, 2)
        self._btn_setup_seed = QPushButton("⬇ Seed-VCセットアップ")
        self._btn_setup_seed.setProperty("role", "accent")
        self._btn_setup_seed.setMinimumHeight(32)
        g.addWidget(self._btn_setup_seed, 0, 3)

        g.addWidget(_flabel("Steps / CFG率:"), 1, 0)
        row = QHBoxLayout()
        row.setSpacing(8)
        self._lbl_seed_steps = QLabel("Steps 10")
        self._lbl_seed_steps.setMinimumWidth(64)
        self._sld_seed_steps = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_seed_steps.setRange(4, 25)
        self._sld_seed_steps.setValue(10)
        self._lbl_seed_cfg = QLabel("CFG 0.70")
        self._lbl_seed_cfg.setMinimumWidth(66)
        self._sld_seed_cfg = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_seed_cfg.setRange(0, 100)
        self._sld_seed_cfg.setValue(70)
        self._chk_seed_auto_f0 = QCheckBox("自動F0調整")
        self._chk_seed_auto_f0.setChecked(True)
        row.addWidget(self._lbl_seed_steps)
        row.addWidget(self._sld_seed_steps, 1)
        row.addWidget(self._lbl_seed_cfg)
        row.addWidget(self._sld_seed_cfg, 1)
        row.addWidget(self._chk_seed_auto_f0)
        g.addLayout(row, 1, 1, 1, 3)

        g.setColumnStretch(1, 1)
        return w

    def _build_beatrice_page(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 4, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(8)

        g.addWidget(_flabel("Beatrice v2 (.vst3):"), 0, 0)
        self._cmb_beatrice_vst = _NoWheelCombo()
        g.addWidget(self._cmb_beatrice_vst, 0, 1)
        self._btn_browse_vst = QPushButton("参照...")
        self._btn_browse_vst.setMinimumHeight(32)
        g.addWidget(self._btn_browse_vst, 0, 2)
        self._btn_open_beatrice = QPushButton("🌐 公式DL")
        self._btn_open_beatrice.setProperty("role", "accent")
        self._btn_open_beatrice.setMinimumHeight(32)
        self._btn_open_beatrice.setToolTip("Beatrice v2 公式サイト (https://prj-beatrice.com/) を開きます")
        g.addWidget(self._btn_open_beatrice, 0, 3)

        g.addWidget(_flabel("話者ID / フォルマント:"), 1, 0)
        row = QHBoxLayout()
        row.setSpacing(8)
        self._lbl_b_spk = QLabel("話者 0")
        self._lbl_b_spk.setMinimumWidth(54)
        self._sld_b_spk = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_b_spk.setRange(0, 32)
        self._sld_b_spk.setValue(0)
        self._lbl_b_formant = QLabel("フォルマント 0.0")
        self._lbl_b_formant.setMinimumWidth(104)
        self._sld_b_formant = _NoWheelSlider(Qt.Orientation.Horizontal)
        self._sld_b_formant.setRange(-40, 40)
        self._sld_b_formant.setValue(0)
        self._btn_setup_pedalboard = QPushButton("⬇ ホスト導入")
        self._btn_setup_pedalboard.setMinimumHeight(28)
        self._btn_setup_pedalboard.setToolTip("VST3ホスト用ライブラリ (pedalboard) を導入します")
        row.addWidget(self._lbl_b_spk)
        row.addWidget(self._sld_b_spk, 1)
        row.addWidget(self._lbl_b_formant)
        row.addWidget(self._sld_b_formant, 1)
        row.addWidget(self._btn_setup_pedalboard)
        g.addLayout(row, 1, 1, 1, 3)

        g.setColumnStretch(1, 1)
        return w

    def _connect_signals(self) -> None:
        self._cmb_engine.currentIndexChanged.connect(self._on_engine_changed)
        self._btn_rescan_models.clicked.connect(self._refresh_models)
        self._btn_browse_rvc.clicked.connect(self._on_browse_rvc)
        self._btn_setup_rvc.clicked.connect(self._on_setup_rvc)
        self._btn_browse_seed_ref.clicked.connect(self._on_browse_seed_ref)
        self._btn_setup_seed.clicked.connect(self._on_setup_seed_vc)
        self._btn_browse_vst.clicked.connect(self._on_browse_vst)
        self._btn_open_beatrice.clicked.connect(lambda: webbrowser.open(BEATRICE_OFFICIAL_URL))
        self._btn_setup_pedalboard.clicked.connect(self._on_setup_pedalboard)

        self._btn_start.clicked.connect(self._on_start_clicked)
        self._btn_stop.clicked.connect(self._on_stop_clicked)
        self._btn_test_wav.clicked.connect(self._on_test_wav_clicked)

        for sld in (
            self._sld_pitch, self._sld_chunk, self._sld_extra, self._sld_xfade,
            self._sld_idx_rate, self._sld_protect, self._sld_seed_steps,
            self._sld_seed_cfg, self._sld_b_spk, self._sld_b_formant,
        ):
            sld.valueChanged.connect(self._on_param_changed)
        self._cmb_f0.currentIndexChanged.connect(self._on_param_changed)
        self._cmb_rvc_model.currentIndexChanged.connect(self._on_param_changed)
        self._cmb_seed_ref.currentIndexChanged.connect(self._on_param_changed)
        self._cmb_beatrice_vst.currentIndexChanged.connect(self._on_param_changed)
        self._chk_seed_auto_f0.toggled.connect(self._on_param_changed)

        self._vc.on_log = self._bridge.log_line.emit
        self._vc.on_error = self._bridge.error_msg.emit
        self._vc.on_infer_done = self._bridge.infer_done.emit

        self._bridge.log_line.connect(self._on_log)
        self._bridge.error_msg.connect(lambda m: self._on_log(f"⚠️ [VC] {m}"))
        self._bridge.progress.connect(self._on_progress)
        self._bridge.started.connect(self._on_started)
        self._bridge.test_done.connect(self._on_test_done)
        self._bridge.setup_done.connect(self._on_setup_done)
        self._bridge.infer_done.connect(self._on_infer_done)

    def _populate(self) -> None:
        self._initializing = True
        try:
            self._refresh_models()
            eng = str(self._config.get("vc.engine", "rvc_v2"))
            idx = self._cmb_engine.findData(eng)
            if idx >= 0:
                self._cmb_engine.setCurrentIndex(idx)
            self._apply_engine_page()

            f0 = str(self._config.get("vc.rvc_f0_method", "rmvpe"))
            fidx = self._cmb_f0.findData(f0)
            if fidx >= 0:
                self._cmb_f0.setCurrentIndex(fidx)

            self._sld_pitch.setValue(int(self._config.get("vc.pitch_shift", 0)))
            self._sld_chunk.setValue(int(self._config.get("vc.chunk_ms", 320)))
            self._sld_extra.setValue(int(self._config.get("vc.extra_ms", 400)))
            self._sld_xfade.setValue(int(self._config.get("vc.crossfade_ms", 40)))
            self._sld_idx_rate.setValue(int(round(float(self._config.get("vc.rvc_index_rate", 0.5)) * 100)))
            self._sld_protect.setValue(int(round(float(self._config.get("vc.rvc_protect", 0.33)) * 100)))
            self._sld_seed_steps.setValue(int(self._config.get("vc.seed_vc_steps", 10)))
            self._sld_seed_cfg.setValue(int(round(float(self._config.get("vc.seed_vc_cfg_rate", 0.7)) * 100)))
            self._chk_seed_auto_f0.setChecked(bool(self._config.get("vc.seed_vc_auto_f0", True)))
            self._sld_b_spk.setValue(int(self._config.get("vc.beatrice_speaker_id", 0)))
            self._sld_b_formant.setValue(int(round(float(self._config.get("vc.beatrice_formant", 0.0)) * 10)))
            self._update_labels()
        finally:
            self._initializing = False
        self._sync_stream_params()

    def _refresh_models(self) -> None:
        # 1. RVC v2
        want_rvc = self._cmb_rvc_model.currentData() or self._config.get("vc.rvc_model_path", "")
        self._rvc_entries = self._vc_mgr.list_rvc_models()
        self._cmb_rvc_model.blockSignals(True)
        self._cmb_rvc_model.clear()
        for e in self._rvc_entries:
            idx_tag = " [+index]" if e.index_path else ""
            self._cmb_rvc_model.addItem(f"{e.name}{idx_tag}", str(e.pth_path))
        if self._cmb_rvc_model.count() == 0:
            self._cmb_rvc_model.addItem("(RVC .pth が見つかりません — 右の「参照...」で選択)", "")
        else:
            pos = self._cmb_rvc_model.findData(str(want_rvc))
            self._cmb_rvc_model.setCurrentIndex(pos if pos >= 0 else 0)
        self._cmb_rvc_model.blockSignals(False)
        rvc_ok = self._vc_mgr.is_rvc_ready()
        self._btn_setup_rvc.setText("✓ RVC環境導入済" if rvc_ok else "⬇ VC環境を自動構築")
        self._btn_setup_rvc.setEnabled(not rvc_ok)

        # 2. Seed-VC 参照WAV
        want_ref = self._cmb_seed_ref.currentData() or self._config.get("vc.seed_vc_ref_path", "")
        refs = self._vc_mgr.list_seed_vc_refs()
        self._cmb_seed_ref.blockSignals(True)
        self._cmb_seed_ref.clear()
        for r in refs:
            self._cmb_seed_ref.addItem(f"{r.name} ({r.parent.name})", str(r))
        if self._cmb_seed_ref.count() == 0:
            self._cmb_seed_ref.addItem("(参照WAVを選択してください — 右の「参照...」)", "")
        else:
            pos = self._cmb_seed_ref.findData(str(want_ref))
            self._cmb_seed_ref.setCurrentIndex(pos if pos >= 0 else 0)
        self._cmb_seed_ref.blockSignals(False)
        seed_ok = self._vc_mgr.is_seed_vc_ready()
        self._btn_setup_seed.setText("✓ Seed-VC導入済" if seed_ok else "⬇ Seed-VCセットアップ")
        self._btn_setup_seed.setEnabled(not seed_ok)

        # 3. Beatrice v2 VST3
        want_vst = self._cmb_beatrice_vst.currentData() or self._config.get("vc.beatrice_vst3_path", "")
        vsts = self._vc_mgr.list_beatrice_vst3()
        self._cmb_beatrice_vst.blockSignals(True)
        self._cmb_beatrice_vst.clear()
        for v in vsts:
            self._cmb_beatrice_vst.addItem(f"{v.name} ({v.parent})", str(v))
        if self._cmb_beatrice_vst.count() == 0:
            self._cmb_beatrice_vst.addItem("(Beatrice v2 .vst3 未検出 — 公式DL後に「参照...」)", "")
        else:
            pos = self._cmb_beatrice_vst.findData(str(want_vst))
            self._cmb_beatrice_vst.setCurrentIndex(pos if pos >= 0 else 0)
        self._cmb_beatrice_vst.blockSignals(False)
        pb_ok = self._vc_mgr.is_pedalboard_ready()
        self._btn_setup_pedalboard.setText("✓ ホスト導入済" if pb_ok else "⬇ ホスト導入")
        self._btn_setup_pedalboard.setEnabled(not pb_ok)

    def _apply_engine_page(self) -> None:
        eng = str(self._cmb_engine.currentData() or "rvc_v2")
        page_map = {"rvc_v2": 0, "seed_vc": 1, "beatrice_v2": 2}
        self._stack.setCurrentIndex(page_map.get(eng, 0))
        for e in VC_ENGINES:
            if e["id"] == eng:
                self._lbl_engine_desc.setText(e["description"])
                break

    def _on_engine_changed(self, *_args) -> None:
        self._apply_engine_page()
        if not self._initializing:
            self._save_vc_config()

    def _update_labels(self) -> None:
        self._lbl_pitch.setText(f"{self._sld_pitch.value():+d} 半音" if self._sld_pitch.value() != 0 else "0 半音")
        self._lbl_chunk.setText(f"{self._sld_chunk.value()} ms")
        self._lbl_chunk_info.setText(f"チャンク: {self._sld_chunk.value()} ms")
        self._lbl_extra.setText(f"{self._sld_extra.value()} ms")
        self._lbl_xfade.setText(f"{self._sld_xfade.value()} ms")
        self._lbl_idx_rate.setText(f"Index {self._sld_idx_rate.value() / 100:.2f}")
        self._lbl_protect.setText(f"Protect {self._sld_protect.value() / 100:.2f}")
        self._lbl_seed_steps.setText(f"Steps {self._sld_seed_steps.value()}")
        self._lbl_seed_cfg.setText(f"CFG {self._sld_seed_cfg.value() / 100:.2f}")
        self._lbl_b_spk.setText(f"話者 {self._sld_b_spk.value()}")
        self._lbl_b_formant.setText(f"フォルマント {self._sld_b_formant.value() / 10:+.1f}")

    def _sync_stream_params(self) -> None:
        self._vc.update_stream_params(
            threshold_db=self._get_th_db(),
            chunk_ms=self._sld_chunk.value(),
            extra_ms=self._sld_extra.value(),
            crossfade_ms=self._sld_xfade.value(),
            echo_suppress=self._get_echo(),
        )

    def _build_load_cfg(self) -> dict:
        eng = str(self._cmb_engine.currentData() or "rvc_v2")
        cfg: dict = {
            "engine": eng,
            "device": "cuda:0",
            "pitch_shift": self._sld_pitch.value(),
        }
        if eng == "rvc_v2":
            pth = str(self._cmb_rvc_model.currentData() or "")
            idx_path = ""
            for e in self._rvc_entries:
                if str(e.pth_path) == pth and e.index_path:
                    idx_path = str(e.index_path)
                    break
            cfg.update({
                "model_path": pth,
                "index_path": idx_path,
                "f0_method": str(self._cmb_f0.currentData() or "rmvpe"),
                "index_rate": self._sld_idx_rate.value() / 100.0,
                "protect": self._sld_protect.value() / 100.0,
                "rms_mix_rate": 0.25,
                "filter_radius": 3,
            })
        elif eng == "seed_vc":
            cfg.update({
                "seed_vc_repo": str(self._vc_mgr.get_seed_vc_repo_dir()),
                "reference_path": str(self._cmb_seed_ref.currentData() or ""),
                "diffusion_steps": self._sld_seed_steps.value(),
                "cfg_rate": self._sld_seed_cfg.value() / 100.0,
                "auto_f0_adjust": self._chk_seed_auto_f0.isChecked(),
            })
        elif eng == "beatrice_v2":
            cfg.update({
                "vst3_path": str(self._cmb_beatrice_vst.currentData() or ""),
                "speaker_id": self._sld_b_spk.value(),
                "formant_shift": self._sld_b_formant.value() / 10.0,
            })
        return cfg

    def _save_vc_config(self) -> None:
        if self._initializing:
            return
        self._config.set("vc.engine", self._cmb_engine.currentData(), autosave=False)
        self._config.set("vc.rvc_model_path", self._cmb_rvc_model.currentData() or "", autosave=False)
        self._config.set("vc.rvc_f0_method", self._cmb_f0.currentData(), autosave=False)
        self._config.set("vc.rvc_index_rate", self._sld_idx_rate.value() / 100.0, autosave=False)
        self._config.set("vc.rvc_protect", self._sld_protect.value() / 100.0, autosave=False)
        self._config.set("vc.seed_vc_ref_path", self._cmb_seed_ref.currentData() or "", autosave=False)
        self._config.set("vc.seed_vc_steps", self._sld_seed_steps.value(), autosave=False)
        self._config.set("vc.seed_vc_cfg_rate", self._sld_seed_cfg.value() / 100.0, autosave=False)
        self._config.set("vc.seed_vc_auto_f0", self._chk_seed_auto_f0.isChecked(), autosave=False)
        self._config.set("vc.beatrice_vst3_path", self._cmb_beatrice_vst.currentData() or "", autosave=False)
        self._config.set("vc.beatrice_speaker_id", self._sld_b_spk.value(), autosave=False)
        self._config.set("vc.beatrice_formant", self._sld_b_formant.value() / 10.0, autosave=False)
        self._config.set("vc.pitch_shift", self._sld_pitch.value(), autosave=False)
        self._config.set("vc.chunk_ms", self._sld_chunk.value(), autosave=False)
        self._config.set("vc.extra_ms", self._sld_extra.value(), autosave=False)
        self._config.set("vc.crossfade_ms", self._sld_xfade.value(), autosave=False)
        self._config.save()

    def _on_param_changed(self, *_args) -> None:
        self._update_labels()
        if self._initializing:
            return
        self._sync_stream_params()
        self._save_vc_config()
        if self._vc.is_running:
            self._vc.server.update_params(self._build_load_cfg())

    def _on_browse_rvc(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "RVC v2 モデル (.pth) を選択", str(get_app_base_dir().parent), "RVC モデル (*.pth)"
        )
        if not path_str:
            return
        p = Path(path_str)
        idx_cands = list(p.parent.glob("*.index"))
        entry = RVCModelEntry(name=f"{p.parent.name}/{p.stem}", pth_path=p, index_path=idx_cands[0] if idx_cands else None)
        self._rvc_entries.insert(0, entry)
        self._cmb_rvc_model.insertItem(0, f"{entry.name}{' [+index]' if entry.index_path else ''}", str(p))
        self._cmb_rvc_model.setCurrentIndex(0)

    def _on_browse_seed_ref(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Seed-VC 参照音声 (.wav) を選択", str(get_app_base_dir().parent), "WAV 音声 (*.wav)"
        )
        if not path_str:
            return
        p = Path(path_str)
        self._cmb_seed_ref.insertItem(0, f"{p.name} ({p.parent.name})", str(p))
        self._cmb_seed_ref.setCurrentIndex(0)

    def _on_browse_vst(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Beatrice v2 VST3 (.vst3) を選択", r"C:\Program Files\Common Files\VST3", "VST3 プラグイン (*.vst3)"
        )
        if not path_str:
            return
        p = Path(path_str)
        self._cmb_beatrice_vst.insertItem(0, f"{p.name} ({p.parent})", str(p))
        self._cmb_beatrice_vst.setCurrentIndex(0)

    def _on_setup_rvc(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._btn_setup_rvc.setEnabled(False)
        self._on_log("RVC v2 環境 (PyTorch + rvc-python) の自動セットアップを開始します...")

        def worker():
            try:
                self._vc_mgr.setup_rvc_v2(on_progress=self._bridge.progress.emit, on_log=self._bridge.log_line.emit)
                self._bridge.setup_done.emit(True, "RVC v2 環境のセットアップが完了しました！")
            except Exception as exc:
                self._bridge.setup_done.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_setup_seed_vc(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._btn_setup_seed.setEnabled(False)
        self._on_log("Seed-VC (Plachtaa/seed-vc) のセットアップを開始します...")

        def worker():
            try:
                self._vc_mgr.setup_seed_vc(on_progress=self._bridge.progress.emit, on_log=self._bridge.log_line.emit)
                self._bridge.setup_done.emit(True, "Seed-VC のセットアップが完了しました！")
            except Exception as exc:
                self._bridge.setup_done.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_setup_pedalboard(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._btn_setup_pedalboard.setEnabled(False)
        self._on_log("Beatrice v2 VST3 ホスト (pedalboard) を導入中...")

        def worker():
            try:
                self._vc_mgr.ensure_pedalboard(on_progress=self._bridge.progress.emit)
                self._bridge.setup_done.emit(True, "pedalboard の導入が完了しました！")
            except Exception as exc:
                self._bridge.setup_done.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_setup_done(self, ok: bool, msg: str) -> None:
        self._busy = False
        self._btn_setup_rvc.setEnabled(True)
        self._btn_setup_seed.setEnabled(True)
        self._btn_setup_pedalboard.setEnabled(True)
        self._refresh_models()
        if ok:
            self._on_log(f"✅ {msg}")
        else:
            self._on_log(f"❌ セットアップエラー: {msg}")
            QMessageBox.critical(self, "セットアップエラー", msg)

    def _validate_before_vc_run(self, cfg: dict) -> bool:
        """開始前にモデルファイル/VST3指定漏れを分かりやすく案内する"""
        eng = cfg.get("engine")
        if eng == "rvc_v2" and not cfg.get("model_path"):
            QMessageBox.information(
                self,
                "RVC モデル未選択",
                "RVC v2 で変換するには学習済みモデル (.pth) が必要です。\n"
                "「参照...」ボタンから .pth ファイルを選択するか、voices\\rvc\\ フォルダへ配置して「🔄 モデル再読込」を押してください。",
            )
            return False
        if eng == "seed_vc" and not cfg.get("reference_path"):
            QMessageBox.information(
                self,
                "参照音声 (WAV) 未選択",
                "Seed-VC（ゼロショット）には目標の声の参照 WAV が1本必要です。\n"
                "「参照...」ボタンから WAV ファイルを選択してください。",
            )
            return False
        if eng == "beatrice_v2" and not cfg.get("vst3_path"):
            ans = QMessageBox.question(
                self,
                "Beatrice v2 VST3 未導入",
                "Beatrice v2 を使うには、公式サイトから VST3 プラグイン (.vst3) を入手してインストールする必要があります。\n\n"
                "公式サイト (https://prj-beatrice.com/) をブラウザで開きますか？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans == QMessageBox.StandardButton.Yes:
                webbrowser.open(BEATRICE_OFFICIAL_URL)
            return False
        return True

    def _ensure_engine_env(self, eng: str) -> None:
        """未導入のときだけ自動で必要パッケージを導入（導入済みなら何もしない）"""
        installed = False
        if eng == "rvc_v2" and not self._vc_mgr.is_rvc_ready():
            self._bridge.log_line.emit("RVC v2 環境が未導入のため、不足分を自動セットアップします...")
            self._vc_mgr.setup_rvc_v2(
                on_progress=self._bridge.progress.emit,
                on_log=self._bridge.log_line.emit,
            )
            installed = True
        elif eng == "seed_vc" and not self._vc_mgr.is_seed_vc_ready():
            self._bridge.log_line.emit("Seed-VC 環境が未導入のため、不足分を自動セットアップします...")
            self._vc_mgr.setup_seed_vc(
                on_progress=self._bridge.progress.emit,
                on_log=self._bridge.log_line.emit,
            )
            installed = True
        elif eng == "beatrice_v2" and not self._vc_mgr.is_pedalboard_ready():
            self._bridge.log_line.emit("Beatrice v2 ホスト (pedalboard) が未導入のため自動導入します...")
            self._vc_mgr.ensure_pedalboard(on_progress=self._bridge.progress.emit)
            installed = True
        if installed:
            # 新規導入パッケージを確実に読み込むため旧VCサーバープロセスがあれば再起動させる
            self._vc.server.stop()

    def _on_start_clicked(self) -> None:
        if self._busy or self._vc.is_running:
            return
        in_idx = self._get_in_idx()
        if in_idx is None:
            QMessageBox.warning(self, "マイク未選択", "上部の「入力マイク」を選択してください。")
            return

        cfg = self._build_load_cfg()
        if not self._validate_before_vc_run(cfg):
            return

        # 排他制御: ASR→TTS側が動いていたら停止＆GPU解放
        self._before_start()
        self._sync_stream_params()
        self._save_vc_config()

        self._busy = True
        self._btn_start.setEnabled(False)
        self._btn_test_wav.setEnabled(False)
        self._on_progress(f"VCエンジン ({cfg['engine']}) を準備・ロード中...", -1)

        def worker():
            try:
                self._ensure_engine_env(cfg["engine"])
                info = self._vc.start(in_idx, cfg)
                self._bridge.started.emit(True, str(info.get("device", "")))
            except Exception as exc:
                self._bridge.started.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_started(self, ok: bool, info_or_err: str) -> None:
        self._busy = False
        self._on_progress("", 100)
        if ok:
            self._btn_start.setEnabled(False)
            self._btn_stop.setEnabled(True)
            self._btn_test_wav.setEnabled(False)
            self._lbl_vc_state.setText("🟢 VC 稼働中")
            self._lbl_vc_state.setProperty("role", "badge-ok")
            self._lbl_engine_dev.setText(f"デバイス: {info_or_err}")
            self._on_log(f"✅ リアルタイム VC 開始 ({self._vc.server.loaded_engine} / {info_or_err})")
        else:
            self._btn_start.setEnabled(True)
            self._btn_test_wav.setEnabled(True)
            self._on_log(f"❌ VC 起動エラー: {info_or_err}")
            QMessageBox.critical(self, "VC 起動エラー", info_or_err)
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
        """ヘッダーの「モデル解放」から呼ばれたときのUI同期"""
        self._vc.release_models()
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_test_wav.setEnabled(True)
        self._lbl_vc_state.setText("停止中")
        self._lbl_vc_state.setProperty("role", "badge-idle")
        self._lbl_vc_state.style().unpolish(self._lbl_vc_state)
        self._lbl_vc_state.style().polish(self._lbl_vc_state)
        self._lbl_engine_dev.setText("デバイス: 未ロード")

    def _on_test_wav_clicked(self) -> None:
        if self._busy or self._vc.is_running:
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "変換テストする入力WAVファイルを選択（最大10秒）",
            str(get_app_base_dir().parent),
            "WAV 音声 (*.wav)",
        )
        if not path_str:
            return
        self._before_start()
        self._save_vc_config()
        cfg = self._build_load_cfg()
        if not self._validate_before_vc_run(cfg):
            return

        self._busy = True
        self._btn_test_wav.setEnabled(False)
        self._btn_start.setEnabled(False)
        self._on_progress(f"WAV変換テスト準備・実行中 ({cfg['engine']})...", -1)
        self._on_log(f"🔊 WAV変換テスト: {path_str} → engine={cfg['engine']}")

        def worker():
            try:
                self._ensure_engine_env(cfg["engine"])
                out_path, infer_ms, dur_s = self._vc.test_convert_wav(Path(path_str), cfg)
                self._bridge.test_done.emit(
                    True,
                    f"WAV変換完了: 推論 {infer_ms:.0f}ms / 音声 {dur_s:.2f}s → {out_path}",
                )
            except Exception as exc:
                self._bridge.test_done.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_test_done(self, ok: bool, msg: str) -> None:
        self._busy = False
        self._btn_test_wav.setEnabled(True)
        self._btn_start.setEnabled(True)
        self._on_progress("", 100)
        if ok:
            self._on_log(f"✅ {msg}")
        else:
            self._on_log(f"❌ WAV変換テストエラー: {msg}")
            QMessageBox.warning(self, "WAV変換テストエラー", msg)
        self._on_state_changed()

    def _on_infer_done(self, ms: float, chunk_ms: int) -> None:
        self._lbl_infer_ms.setText(f"推論: {ms:.0f} ms")
        self._lbl_chunk_info.setText(f"チャンク: {chunk_ms} ms")
