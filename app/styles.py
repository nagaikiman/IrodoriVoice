"""製品レベル・軽量スタジオダーク QSS スタイルシート（CPU/GPU描画負荷ゼロ）"""

COLORS = {
    "bg_app": "#0a0e17",
    "bg_header": "#101726",
    "bg_card": "#131b2b",
    "bg_card_inner": "#0d1320",
    "bg_input": "#090d16",
    "bg_hover": "#1d2940",
    "border": "#24324a",
    "border_subtle": "#1b2638",
    "border_focus": "#3b82f6",
    "text_primary": "#f1f5f9",
    "text_secondary": "#94a3b8",
    "text_muted": "#64748b",
    "accent_cyan": "#22d3ee",
    "accent_blue": "#3b82f6",
    "accent_green": "#10b981",
    "accent_amber": "#f59e0b",
    "accent_red": "#ef4444",
    "btn_green": "#059669",
    "btn_green_hover": "#10b981",
    "btn_blue": "#2563eb",
    "btn_blue_hover": "#3b82f6",
    "btn_red": "#dc2626",
    "btn_red_hover": "#ef4444",
}

STYLESHEET = f"""
QMainWindow {{
    background-color: {COLORS["bg_app"]};
    color: {COLORS["text_primary"]};
}}

QWidget {{
    background-color: transparent;
    color: {COLORS["text_primary"]};
    font-family: "Segoe UI", "Yu Gothic UI", "Meiryo", sans-serif;
    font-size: 13px;
}}

/* ヘッダーバー */
QFrame#HeaderBar {{
    background-color: {COLORS["bg_header"]};
    border-bottom: 1px solid {COLORS["border"]};
}}

QLabel#AppTitle {{
    font-size: 16px;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: 0.5px;
}}

QLabel#AppSubTitle {{
    font-size: 11px;
    color: {COLORS["accent_cyan"]};
    font-weight: 600;
}}

/* スクロールエリア */
QScrollArea {{
    border: none;
    background-color: {COLORS["bg_app"]};
}}

QScrollBar:vertical {{
    background: {COLORS["bg_app"]};
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {COLORS["border"]};
    border-radius: 4px;
    min-height: 32px;
}}
QScrollBar::handle:vertical:hover {{
    background: {COLORS["text_muted"]};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

/* カード型グループボックス */
QGroupBox {{
    background-color: {COLORS["bg_card"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 10px;
    margin-top: 10px;
    padding: 18px 14px 12px 14px;
    font-size: 13px;
    font-weight: 700;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 1px 8px;
    background-color: {COLORS["bg_card"]};
    color: {COLORS["accent_cyan"]};
    border-radius: 4px;
}}

/* ライブ字幕パネル */
QLabel#LiveTranscript {{
    background-color: {COLORS["bg_input"]};
    border: 1px solid {COLORS["border"]};
    border-left: 3px solid {COLORS["accent_cyan"]};
    border-radius: 7px;
    padding: 10px 12px;
    font-size: 14px;
    font-weight: 600;
    color: #e2e8f0;
}}

/* バッジ・ピル */
QLabel[role="muted"] {{
    color: {COLORS["text_secondary"]};
    font-size: 12px;
}}

QLabel[role="field-label"] {{
    color: #cbd5e1;
    font-size: 12px;
    font-weight: 600;
}}

QLabel[role="badge-ok"] {{
    color: #34d399;
    background-color: #062c22;
    border: 1px solid #059669;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 700;
}}

QLabel[role="badge-warn"] {{
    color: #fbbf24;
    background-color: #291d09;
    border: 1px solid #b45309;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 700;
}}

QLabel[role="badge-idle"] {{
    color: {COLORS["text_secondary"]};
    background-color: {COLORS["bg_card_inner"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}}

QLabel[role="metric"] {{
    color: #93c5fd;
    background-color: {COLORS["bg_card_inner"]};
    border: 1px solid {COLORS["border_subtle"]};
    border-radius: 7px;
    padding: 6px 10px;
    font-weight: 700;
    font-size: 12px;
}}

/* ボタン */
QPushButton {{
    background-color: {COLORS["bg_hover"]};
    color: {COLORS["text_primary"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: #273754;
    border-color: #3b5278;
}}

QPushButton:pressed {{
    background-color: {COLORS["bg_input"]};
}}

QPushButton:disabled {{
    color: {COLORS["text_muted"]};
    background-color: {COLORS["bg_card_inner"]};
    border-color: {COLORS["border_subtle"]};
}}

QPushButton[role="primary"] {{
    background-color: {COLORS["btn_green"]};
    border-color: #10b981;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
}}
QPushButton[role="primary"]:hover {{
    background-color: {COLORS["btn_green_hover"]};
}}

QPushButton[role="accent"] {{
    background-color: {COLORS["btn_blue"]};
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 700;
}}
QPushButton[role="accent"]:hover {{
    background-color: {COLORS["btn_blue_hover"]};
}}

QPushButton[role="danger"] {{
    background-color: {COLORS["btn_red"]};
    border-color: #ef4444;
    color: #ffffff;
    font-weight: 700;
}}
QPushButton[role="danger"]:hover {{
    background-color: {COLORS["btn_red_hover"]};
}}

/* 入力系コントロール */
QComboBox, QLineEdit, QPlainTextEdit {{
    background-color: {COLORS["bg_input"]};
    color: {COLORS["text_primary"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
}}

QComboBox:hover, QLineEdit:hover {{
    border-color: #384e73;
}}

QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {{
    border-color: {COLORS["border_focus"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {COLORS["bg_header"]};
    color: {COLORS["text_primary"]};
    selection-background-color: {COLORS["btn_blue"]};
    selection-color: #ffffff;
    border: 1px solid {COLORS["border_focus"]};
    padding: 4px;
}}

/* プログレスバー */
QProgressBar {{
    background-color: {COLORS["bg_input"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 5px;
    height: 12px;
    text-align: center;
    color: {COLORS["text_primary"]};
    font-size: 11px;
}}

QProgressBar::chunk {{
    background-color: {COLORS["accent_cyan"]};
    border-radius: 4px;
}}

/* スライダー */
QSlider::groove:horizontal {{
    height: 6px;
    background: {COLORS["bg_input"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background: {COLORS["accent_blue"]};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: #f8fafc;
    border: 2px solid {COLORS["accent_blue"]};
}}

QSlider::handle:horizontal:hover {{
    background: {COLORS["accent_cyan"]};
}}

QStatusBar {{
    background-color: {COLORS["bg_header"]};
    color: {COLORS["text_secondary"]};
    border-top: 1px solid {COLORS["border"]};
    font-size: 12px;
}}

/* タブバー */
QTabWidget::pane {{
    border: 1px solid {COLORS["border"]};
    border-radius: 10px;
    background-color: {COLORS["bg_app"]};
    top: -1px;
    padding: 4px;
}}

QTabBar::tab {{
    background-color: {COLORS["bg_card_inner"]};
    color: {COLORS["text_secondary"]};
    border: 1px solid {COLORS["border"]};
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 18px;
    margin-right: 4px;
    font-size: 13px;
    font-weight: 700;
}}

QTabBar::tab:selected {{
    background-color: {COLORS["bg_card"]};
    color: {COLORS["accent_cyan"]};
    border-color: {COLORS["accent_blue"]};
}}

QTabBar::tab:hover:!selected {{
    background-color: {COLORS["bg_hover"]};
    color: {COLORS["text_primary"]};
}}

QCheckBox {{
    color: {COLORS["text_primary"]};
    spacing: 6px;
    font-size: 12px;
    font-weight: 600;
}}
"""
