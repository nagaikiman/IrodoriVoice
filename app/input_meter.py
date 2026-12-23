"""Discord / スタジオミキサー式の入力レベルメーター一体型・有効しきい値ドラッグバー"""
from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


def rms_to_db(rms: float, min_db: float = -60.0) -> float:
    if rms <= 1e-6:
        return min_db
    db = 20.0 * math.log10(rms)
    return max(min_db, min(0.0, db))


def db_to_rms(db: float) -> float:
    return float(10.0 ** (db / 20.0))


class InputThresholdMeter(QWidget):
    """
    リアルタイム入力音量(dB)を表示しつつ、同じバー上をクリック/ドラッグして
    有効な入力レベル(発話検出しきい値 dB)を直接指定できるカスタムウィジェット。
    マウスホイールイベントは無視するため画面スクロール時に誤変更されない。
    """

    threshold_changed = Signal(float)  # threshold_db (-58.0 .. -6.0)

    MIN_DB = -60.0
    MAX_DB = 0.0
    MIN_TH_DB = -58.0
    MAX_TH_DB = -6.0

    def __init__(self, initial_threshold_db: float = -38.0, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(180, 38)
        self.setMaximumHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(
            "バー上をクリック／ドラッグして有効な入力レベル（黄色い縦ライン）を直接指定できます。\n"
            "縦ラインより右（エメラルド色）を超えた声だけが音声認識へ送られます。"
        )

        self._level_db: float = self.MIN_DB
        self._peak_db: float = self.MIN_DB
        self._threshold_db: float = max(self.MIN_TH_DB, min(self.MAX_TH_DB, float(initial_threshold_db)))
        self._speech_active: bool = False
        self._dragging: bool = False

    @property
    def threshold_db(self) -> float:
        return self._threshold_db

    @property
    def current_db(self) -> float:
        return self._level_db

    def set_threshold_db(self, db: float, emit: bool = False) -> None:
        clamped = max(self.MIN_TH_DB, min(self.MAX_TH_DB, round(float(db), 1)))
        if abs(clamped - self._threshold_db) > 1e-4:
            self._threshold_db = clamped
            self.update()
            if emit:
                self.threshold_changed.emit(self._threshold_db)

    def set_rms_level(self, rms: float, speech_active: Optional[bool] = None) -> None:
        db = rms_to_db(rms, self.MIN_DB)
        if db >= self._level_db:
            self._level_db = db
        else:
            self._level_db = max(db, self._level_db - 2.2)

        if db >= self._peak_db:
            self._peak_db = db
        else:
            self._peak_db = max(self._level_db, self._peak_db - 0.5)

        if speech_active is not None:
            self._speech_active = speech_active
        else:
            self._speech_active = self._level_db >= self._threshold_db
        self.update()

    def _db_to_x(self, db: float, rect: QRectF) -> float:
        ratio = (db - self.MIN_DB) / (self.MAX_DB - self.MIN_DB)
        ratio = max(0.0, min(1.0, ratio))
        return rect.left() + ratio * rect.width()

    def _x_to_db(self, x: float) -> float:
        pad = 6.0
        w = max(1.0, float(self.width()) - pad * 2.0)
        ratio = (x - pad) / w
        ratio = max(0.0, min(1.0, ratio))
        return self.MIN_DB + ratio * (self.MAX_DB - self.MIN_DB)

    def wheelEvent(self, event) -> None:
        event.ignore()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.set_threshold_db(self._x_to_db(event.position().x()), emit=True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self.set_threshold_db(self._x_to_db(event.position().x()), emit=True)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.set_threshold_db(self._x_to_db(event.position().x()), emit=True)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        pad = 6.0
        bar = QRectF(pad, 5.0, max(10.0, self.width() - pad * 2.0), self.height() - 10.0)
        th_x = self._db_to_x(self._threshold_db, bar)
        lvl_x = self._db_to_x(self._level_db, bar)
        peak_x = self._db_to_x(self._peak_db, bar)

        # ベース背景
        p.setPen(QPen(QColor("#24324a"), 1.2))
        p.setBrush(QColor("#090d16"))
        p.drawRoundedRect(bar, 6.0, 6.0)

        # 有効ゾーンの淡いティント
        valid_rect = QRectF(th_x, bar.top() + 1.0, max(0.0, bar.right() - th_x - 1.0), bar.height() - 2.0)
        if valid_rect.width() > 1.0:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(16, 185, 129, 32))
            p.drawRoundedRect(valid_rect, 4.0, 4.0)

        # メーターバー塗りつぶし
        fill_w = max(0.0, lvl_x - bar.left() - 1.0)
        if fill_w > 0.5:
            fill_rect = QRectF(bar.left() + 1.0, bar.top() + 2.0, fill_w, bar.height() - 4.0)
            if self._speech_active or self._level_db >= self._threshold_db:
                grad = QLinearGradient(bar.left(), 0, bar.right(), 0)
                grad.setColorAt(0.0, QColor("#059669"))
                grad.setColorAt(0.72, QColor("#10b981"))
                grad.setColorAt(0.92, QColor("#f59e0b"))
                grad.setColorAt(1.0, QColor("#ef4444"))
                p.setBrush(grad)
            else:
                p.setBrush(QColor("#475569"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(fill_rect, 4.0, 4.0)

        # ピークホールド線
        if self._peak_db > self.MIN_DB + 1.0:
            p.setPen(QPen(QColor("#22d3ee"), 1.6))
            p.drawLine(int(peak_x), int(bar.top() + 2), int(peak_x), int(bar.bottom() - 2))

        # dB目盛り線 (下部に小さくスッキリ配置)
        p.setFont(QFont("Segoe UI", 7))
        for tick_db in (-50, -40, -30, -20, -10):
            tx = self._db_to_x(float(tick_db), bar)
            p.setPen(QPen(QColor(255, 255, 255, 35), 1.0))
            p.drawLine(int(tx), int(bar.bottom() - 8), int(tx), int(bar.bottom() - 1))
            p.setPen(QColor(148, 163, 184, 150))
            p.drawText(int(tx) + 2, int(bar.bottom() - 2), f"{tick_db}")

        # 有効しきい値ハンドル
        handle_color = QColor("#fbbf24") if not self._dragging else QColor("#ffffff")
        p.setPen(QPen(handle_color, 2.8))
        p.drawLine(int(th_x), int(bar.top() - 2), int(th_x), int(bar.bottom() + 2))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(handle_color)
        p.drawRoundedRect(QRectF(th_x - 5.0, bar.top() - 3.0, 10.0, 5.0), 2.0, 2.0)
        p.drawRoundedRect(QRectF(th_x - 5.0, bar.bottom() - 2.0, 10.0, 5.0), 2.0, 2.0)

        # 上段テキスト (目盛りと重ならないよう上寄せ配置)
        tag = " ●検知中" if self._speech_active else ""
        status_text = f"有効ライン {self._threshold_db:.0f} dB  /  入力 {self._level_db:.0f} dB{tag}"
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.setPen(QColor("#f8fafc"))
        p.drawText(
            bar.adjusted(8, 2, -8, 0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
            status_text,
        )
        p.end()
