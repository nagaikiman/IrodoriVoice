"""IrodoriVoice アプリケーション エントリーポイント"""
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from app.styles import STYLESHEET
from app.main_window import MainWindow


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("IrodoriVoice")
    app.setStyleSheet(STYLESHEET)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
