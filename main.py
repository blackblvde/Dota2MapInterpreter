"""Dota Map Interpreter overlay with deferred OCR and editable hotkeys."""

import ctypes
from ctypes import wintypes
from difflib import SequenceMatcher
import sys
import threading
import time
import unicodedata
from pathlib import Path

import cv2
import mss
import numpy as np
from PySide6.QtCore import QPoint, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal, QObject
from PySide6.QtGui import QAction, QFont, QIcon, QPainter, QPen
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QComboBox,
    QPushButton,
    QStackedWidget,
    QSystemTrayIcon,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QUrl

from vision import MarkCandidate, MarkDetector, PingDetector, classify_map_location, color_name


COLOR_NAMES = ("красный", "оранжевый", "жёлтый", "зелёный", "голубой", "синий", "фиолетовый", "розовый")
IDLE_SECONDS = 8.0
TEXT_DISPLAY_MS = 12_000
PING_DETECTION_ENABLED = "--drawing-only" not in sys.argv
_OCR_ENGINE = None
_OCR_EN_ENGINE = None
_OCR_LOCK = threading.Lock()


def asset_path(relative: str) -> str:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base / relative)


def get_ocr_engine(language: str):
    global _OCR_ENGINE, _OCR_EN_ENGINE
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

    with _OCR_LOCK:
        if language == "ru" and _OCR_ENGINE is None:
            _OCR_ENGINE = RapidOCR(params={
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": "en",
                "Det.model_type": ModelType.SMALL,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": "cyrillic",
                "Rec.model_type": ModelType.MOBILE,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_path": asset_path("models/cyrillic_PP-OCRv6_medium_rec.onnx"),
                "Rec.rec_img_shape": [3, 48, 640],
            })
            text_rec = _OCR_ENGINE._load_rec_model()
            original_resize = text_rec.resize_norm_img
            text_rec.rec_image_shape = [3, 48, 48]
            text_rec.resize_norm_img = lambda img, ratio: original_resize(
                img, max(640 / 48, 1.5 * ratio)
            )
        elif language == "en" and _OCR_EN_ENGINE is None:
            _OCR_EN_ENGINE = RapidOCR(params={
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": "en",
                "Det.model_type": ModelType.SMALL,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": "en",
                "Rec.model_type": ModelType.SMALL,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_path": asset_path("models/PP-OCRv6_rec_small.onnx"),
            })
    return _OCR_ENGINE if language == "ru" else _OCR_EN_ENGINE


def foreground_process_name() -> str:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if pid.value == kernel32.GetCurrentProcessId():
        return "__self__"
    handle = kernel32.OpenProcess(0x1000, False, pid.value)
    if not handle:
        return ""
    try:
        path = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(path))
        if not kernel32.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)):
            return ""
        return Path(path.value).name.lower()
    finally:
        kernel32.CloseHandle(handle)


def vk_name(vk: int) -> str:
    if 0x70 <= vk <= 0x87:
        return f"F{vk - 0x6F}"
    if 0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A:
        return chr(vk)
    return {0x20: "Space", 0x25: "←", 0x26: "↑", 0x27: "→", 0x28: "↓"}.get(vk, f"VK {vk:02X}")


def qt_key_to_vk(key: int) -> int | None:
    key = int(key)
    f1 = int(Qt.Key.Key_F1)
    if f1 <= key <= int(Qt.Key.Key_F24):
        return 0x70 + key - f1
    if 0x30 <= key <= 0x39 or 0x41 <= key <= 0x5A:
        return key
    if key == int(Qt.Key.Key_Space):
        return 0x20
    return None


class KeyCaptureButton(QPushButton):
    def __init__(self, vk: int, parent=None) -> None:
        super().__init__(vk_name(vk), parent)
        self.vk = vk
        self.capturing = False
        self.clicked.connect(self.begin_capture)

    def begin_capture(self) -> None:
        self.capturing = True
        self.setText("\u041d\u0430\u0436\u043c\u0438\u0442\u0435 \u043d\u043e\u0432\u0443\u044e \u043a\u043b\u0430\u0432\u0438\u0448\u0443\u2026")
        self.setFocus()
        self.grabKeyboard()

    def keyPressEvent(self, event) -> None:
        if not self.capturing:
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key.Key_Escape:
            self.releaseKeyboard()
            self.capturing = False
            self.setText(vk_name(self.vk))
            return
        vk = qt_key_to_vk(event.key())
        if vk is None:
            self.setText("F1\u2013F24, A\u2013Z, 0\u20139 \u0438\u043b\u0438 Space")
            return
        self.vk = vk
        self.setText(vk_name(vk))
        self.releaseKeyboard()
        self.capturing = False


class HotkeyDialog(QDialog):
    def __init__(self, region_vk: int, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Горячие клавиши")
        self.region_key = KeyCaptureButton(region_vk)
        form = QFormLayout(self)
        form.addRow("Область / старт", self.region_key)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)


class AppMenuDialog(QDialog):
    def __init__(self, language: str, region_vk: int, idle_seconds: int, display_seconds: int, settings: QSettings, is_running: bool, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("twitch/blacksblade")
        self.setMinimumSize(900, 620)
        self.resize(1040, 700)
        self.setStyleSheet(
            "QDialog { background: #0b0b0b; color: #f3f3f3; }"
            "QLabel { color: #ededed; }"
            "QComboBox, QSpinBox, QLineEdit { background: #1b1b1b; color: #f5f5f5; border: 1px solid #3b3b3b; "
            "border-radius: 12px; padding: 9px 11px; min-height: 22px; }"
            "QPushButton { background: #202020; color: #f5f5f5; border: 1px solid #414141; "
            "border-radius: 13px; padding: 10px 15px; }"
            "QPushButton:hover { background: #f1f1f1; color: #111111; border-color: #f1f1f1; }"
            "QListWidget { background: #121212; color: #c9c9c9; border: 0; padding: 8px; }"
            "QListWidget::item { padding: 13px 11px; border-radius: 11px; }"
            "QListWidget::item:selected { color: #101010; background: #f0f0f0; }"
            "QListWidget::item:focus { border: none; outline: 0; }"
            "QGroupBox { color: #d8d8d8; font-weight: 700; border: 1px solid #383838; border-radius: 14px; margin-top: 8px; padding: 12px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 14)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_block = QVBoxLayout()
        title = QLabel("twitch/blacksblade")
        title.setStyleSheet("font-size: 20px; font-weight: 700; color: #ffffff;")
        subtitle = QLabel("Dota Map Interpreter")
        subtitle.setStyleSheet("font-size: 11px; color: #a0a0a0;")
        title_block.addWidget(title)
        title_block.addWidget(subtitle)
        header.addLayout(title_block)
        header.addStretch(1)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)
        self.navigation = QListWidget()
        self.navigation.setFixedWidth(190)
        self.navigation.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.navigation.addItems([
            "\u0413\u043b\u0430\u0432\u043d\u0430\u044f",
            "\u041d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0438",
            "\u0418\u0433\u0440\u043e\u043a\u0438 \u0438 \u0433\u0435\u0440\u043e\u0438",
            "\u041f\u043e\u0434\u0434\u0435\u0440\u0436\u043a\u0430",
        ])
        body.addWidget(self.navigation)
        self.pages = QStackedWidget()
        body.addWidget(self.pages, 1)
        root.addLayout(body, 1)
        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.setCurrentRow(0)

        self.region_requested = False
        self._build_home_page(is_running)
        self._build_settings_page(language, region_vk, idle_seconds, display_seconds)
        self._build_players_page(settings)
        self._build_support_page()

        footer = QHBoxLayout()
        footer.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("\u0421\u043e\u0445\u0440\u0430\u043d\u0438\u0442\u044c")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("\u0417\u0430\u043a\u0440\u044b\u0442\u044c")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        root.addLayout(footer)

    def _build_home_page(self, is_running: bool) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(16)
        heading = QLabel("\u041f\u0430\u043d\u0435\u043b\u044c \u0443\u043f\u0440\u0430\u0432\u043b\u0435\u043d\u0438\u044f")
        heading.setStyleSheet("font-size: 23px; font-weight: 700; color: #ffffff;")
        intro = QLabel("\u041d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0438 \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u044f \u0438 \u0438\u0433\u0440\u043e\u043a\u043e\u0432 \u0434\u043b\u044f \u043e\u0432\u0435\u0440\u043b\u0435\u044f Dota 2.")
        intro.setStyleSheet("color: #aaaaaa; font-size: 13px;")
        state = QLabel("\u0420\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u0435 \u0432\u043a\u043b\u044e\u0447\u0435\u043d\u043e" if is_running else "\u0420\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u0435 \u043e\u0441\u0442\u0430\u043d\u043e\u0432\u043b\u0435\u043d\u043e")
        state.setStyleSheet("background: #1d1d1d; color: #f0f0f0; border: 1px solid #3a3a3a; border-radius: 14px; padding: 16px; font-size: 14px; font-weight: 600;")
        explain = QLabel("\u041f\u0440\u0438 \u0437\u0430\u043f\u0443\u0441\u043a\u0435 Dota 2 \u043e\u043a\u043d\u043e \u043d\u0430\u0441\u0442\u0440\u043e\u0435\u043a \u0441\u043a\u0440\u044b\u0432\u0430\u0435\u0442\u0441\u044f \u0432 \u0442\u0440\u0435\u0439. \u0412 \u0438\u0433\u0440\u0435 \u043e\u0442\u043e\u0431\u0440\u0430\u0436\u0430\u044e\u0442\u0441\u044f \u0442\u043e\u043b\u044c\u043a\u043e \u0440\u0435\u0437\u0443\u043b\u044c\u0442\u0430\u0442\u044b.")
        explain.setWordWrap(True)
        explain.setStyleSheet("color: #929292;")
        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addSpacing(10)
        layout.addWidget(state)
        layout.addWidget(explain)
        layout.addStretch(1)
        self.pages.addWidget(page)

    def _build_settings_page(self, language: str, region_vk: int, idle_seconds: int, display_seconds: int) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 22, 24, 20)
        heading = QLabel("\u041d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0438 \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u044f")
        heading.setStyleSheet("font-size: 22px; font-weight: 700; color: #ffffff;")
        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(14)
        self.language = QComboBox()
        for code, label in (("auto", "\u0410\u0432\u0442\u043e \u2014 \u0440\u0443\u0441\u0441\u043a\u0438\u0439 \u0438 English"), ("ru", "\u0420\u0443\u0441\u0441\u043a\u0438\u0439"), ("en", "English")):
            self.language.addItem(label, code)
        self.language.setCurrentIndex(max(0, self.language.findData(language)))
        form.addRow("\u042f\u0437\u044b\u043a \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u044f", self.language)
        self.idle = QSpinBox()
        self.idle.setRange(2, 15)
        self.idle.setSuffix(" \u0441\u0435\u043a")
        self.idle.setValue(idle_seconds)
        form.addRow("\u041f\u0430\u0443\u0437\u0430 \u043f\u043e\u0441\u043b\u0435 \u0440\u0438\u0441\u0443\u043d\u043a\u0430", self.idle)
        self.display = QSpinBox()
        self.display.setRange(3, 30)
        self.display.setSuffix(" \u0441\u0435\u043a")
        self.display.setValue(display_seconds)
        form.addRow("\u0412\u0440\u0435\u043c\u044f \u043f\u043e\u043a\u0430\u0437\u0430 \u0440\u0435\u0437\u0443\u043b\u044c\u0442\u0430\u0442\u0430", self.display)
        self.region_key = KeyCaptureButton(region_vk)
        form.addRow("\u0413\u043e\u0440\u044f\u0447\u0430\u044f \u043a\u043b\u0430\u0432\u0438\u0448\u0430", self.region_key)
        self.region_button = QPushButton("\u041e\u0442\u043a\u0440\u044b\u0442\u044c \u0432\u044b\u0431\u043e\u0440 \u043e\u0431\u043b\u0430\u0441\u0442\u0438")
        self.region_button.clicked.connect(self._request_region_action)
        group = QGroupBox("\u041e\u0431\u043b\u0430\u0441\u0442\u044c \u043c\u0438\u043d\u0438\u043a\u0430\u0440\u0442\u044b")
        group_layout = QVBoxLayout(group)
        region_hint = QLabel("\u041d\u0430\u0436\u043c\u0438 \u043a\u043d\u043e\u043f\u043a\u0443 \u043d\u0438\u0436\u0435, \u043f\u0435\u0440\u0435\u0442\u0430\u0449\u0438 \u0440\u0430\u043c\u043a\u0443 \u043d\u0430 \u043c\u0438\u043d\u0438\u043a\u0430\u0440\u0442\u0443 \u0438 \u043d\u0430\u0436\u043c\u0438 \u0433\u043e\u0440\u044f\u0447\u0443\u044e \u043a\u043b\u0430\u0432\u0438\u0448\u0443.")
        region_hint.setWordWrap(True)
        group_layout.addWidget(region_hint)
        group_layout.addWidget(self.region_button)
        layout.addWidget(heading)
        layout.addLayout(form)
        layout.addWidget(group)
        layout.addStretch(1)
        self.pages.addWidget(page)

    def _build_players_page(self, settings: QSettings) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 22, 24, 20)
        heading = QLabel("\u0418\u0433\u0440\u043e\u043a\u0438 \u0438 \u0433\u0435\u0440\u043e\u0438")
        heading.setStyleSheet("font-size: 22px; font-weight: 700; color: #ffffff;")
        description = QLabel("\u0412\u043f\u0438\u0448\u0438 \u043d\u0438\u043a\u0438 \u0441\u043e\u044e\u0437\u043d\u0438\u043a\u043e\u0432 \u0434\u043b\u044f \u043a\u0430\u0436\u0434\u043e\u0433\u043e \u0446\u0432\u0435\u0442\u0430 \u043c\u0435\u0442\u043e\u043a. \u041f\u0443\u0441\u0442\u044b\u0435 \u043f\u043e\u043b\u044f \u043e\u0441\u0442\u0430\u0432\u044f\u0442 \u043e\u0431\u043e\u0437\u043d\u0430\u0447\u0435\u043d\u0438\u0435 \u043f\u043e \u0446\u0432\u0435\u0442\u0443.")
        description.setWordWrap(True)
        self.player_fields: dict[str, QLineEdit] = {}
        group = QGroupBox("\u0418\u043c\u0435\u043d\u0430 \u043f\u043e \u0446\u0432\u0435\u0442\u0443 \u043c\u0435\u0442\u043e\u043a")
        form = QFormLayout(group)
        for color in COLOR_NAMES:
            field = QLineEdit(str(settings.value(f"players/{color}", "")))
            field.setPlaceholderText("\u041d\u0438\u043a \u0438\u0433\u0440\u043e\u043a\u0430")
            form.addRow(color.capitalize(), field)
            self.player_fields[color] = field
        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addWidget(group)
        layout.addStretch(1)
        self.pages.addWidget(page)

    def _build_support_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(16)
        heading = QLabel("\u041f\u043e\u0434\u0434\u0435\u0440\u0436\u043a\u0430")
        heading.setStyleSheet("font-size: 22px; font-weight: 700; color: #ffffff;")
        text = QLabel("\u0415\u0441\u043b\u0438 \u0435\u0441\u0442\u044c \u0432\u043e\u043f\u0440\u043e\u0441 \u0438\u043b\u0438 \u0431\u0430\u0433, \u0432\u044b\u0431\u0435\u0440\u0438 \u0443\u0434\u043e\u0431\u043d\u044b\u0439 \u043a\u0430\u043d\u0430\u043b \u0441\u0432\u044f\u0437\u0438.")
        text.setWordWrap(True)
        contacts = QHBoxLayout()
        contacts.setSpacing(10)
        self.twitch_button = QPushButton("Twitch\nBlacksblade")
        self.twitch_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://www.twitch.tv/blacksblade")))
        self.telegram_button = QPushButton("Telegram\n@FenynD")
        self.telegram_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://t.me/FenynD")))
        self.discord_button = QPushButton("Discord\nblackblvde")
        self.discord_button.setToolTip("\u041d\u0430\u0436\u043c\u0438, \u0447\u0442\u043e\u0431\u044b \u0441\u043a\u043e\u043f\u0438\u0440\u043e\u0432\u0430\u0442\u044c \u043d\u0438\u043a \u0432 Discord")
        self.discord_button.clicked.connect(self._copy_discord_contact)
        self.github_button = QPushButton("GitHub\nblackblvde")
        self.github_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://github.com/blackblvde")))
        for button in (self.twitch_button, self.telegram_button, self.discord_button, self.github_button):
            button.setMinimumWidth(130)
            button.setMinimumHeight(64)
            contacts.addWidget(button)
        contacts.addStretch(1)
        note = QLabel("Discord handle is copied to the clipboard; a direct profile link requires a numeric Discord ID.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #969696;")
        layout.addWidget(heading)
        layout.addWidget(text)
        layout.addLayout(contacts)
        layout.addWidget(note)
        layout.addStretch(1)
        self.pages.addWidget(page)

    def _copy_discord_contact(self) -> None:
        QApplication.clipboard().setText("blackblvde")
        self.discord_button.setText("Discord\nCopied")

    def _request_region_action(self) -> None:
        self.region_requested = True
        self.accept()


class RegionFrame(QWidget):
    """Interactive transparent frame for selecting the minimap area."""

    MIN_SIZE = 120
    HANDLE = 24

    def __init__(self, geometry: tuple[int, int, int, int], on_change) -> None:
        super().__init__()
        self.on_change = on_change
        self.drag_kind: str | None = None
        self.press_global = QPoint()
        self.press_geometry = self.geometry()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setGeometry(*geometry)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(Qt.GlobalColor.white, 3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.rect().adjusted(2, 2, -2, -2))
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.setBrush(Qt.GlobalColor.white)
        painter.drawRect(self.width() - self.HANDLE, self.height() - self.HANDLE, self.HANDLE - 3, self.HANDLE - 3)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.press_global = event.globalPosition().toPoint()
        self.press_geometry = self.geometry()
        corner = self.rect().bottomRight() - event.position().toPoint()
        self.drag_kind = "resize" if corner.x() < self.HANDLE and corner.y() < self.HANDLE else "move"
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self.drag_kind:
            return
        delta = event.globalPosition().toPoint() - self.press_global
        screen = QApplication.primaryScreen().availableGeometry()
        if self.drag_kind == "move":
            x = min(max(screen.left(), self.press_geometry.x() + delta.x()), screen.right() - self.width() + 1)
            y = min(max(screen.top(), self.press_geometry.y() + delta.y()), screen.bottom() - self.height() + 1)
            self.move(x, y)
        else:
            dx, dy = delta.x(), delta.y()
            size_delta = dx if abs(dx) >= abs(dy) else dy
            size = max(self.MIN_SIZE, self.press_geometry.width() + size_delta)
            size = min(size, screen.right() - self.press_geometry.x() + 1, screen.bottom() - self.press_geometry.y() + 1)
            self.resize(size, size)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self.drag_kind:
            self.drag_kind = None
            self.on_change()
        event.accept()


class OcrSignals(QObject):
    finished = Signal(int, str, float, str)


class OcrTask(QRunnable):
    def __init__(self, event_id: int, image: np.ndarray, language: str = "auto") -> None:
        super().__init__()
        self.event_id = event_id
        self.images = image if isinstance(image, (list, tuple)) else [image]
        self.language = language if language in ("ru", "en") else "auto"
        self.signals = OcrSignals()

    @staticmethod
    def _combine_result(result) -> tuple[str, float]:
        texts = list(result.txts or ())
        scores = list(result.scores or ())
        entries = [(str(value).strip(), float(score)) for value, score in zip(texts, scores) if value and str(value).strip()]
        if not entries:
            return "", 0.0

        boxes = getattr(result, "boxes", None)
        box_array = np.asarray(boxes) if boxes is not None else np.empty((0,))
        if len(entries) > 1 and len(box_array) == len(entries):
            positioned = []
            for (text, score), box in zip(entries, box_array):
                points = np.asarray(box).reshape(-1, 2)
                x0, y0 = np.min(points, axis=0)
                x1, y1 = np.max(points, axis=0)
                positioned.append((float(x0), float(y0), float(x1), float(y1), text, score))
            median_height = float(np.median([max(1.0, item[3] - item[1]) for item in positioned]))
            row_tolerance = max(5.0, median_height * 0.65)
            rows: list[list[tuple[float, float, float, float, str, float]]] = []
            for item in sorted(positioned, key=lambda value: ((value[1] + value[3]) / 2, value[0])):
                cy = (item[1] + item[3]) / 2
                row = min(
                    rows,
                    key=lambda current: abs(cy - np.mean([(part[1] + part[3]) / 2 for part in current])),
                    default=None,
                )
                if row is None or abs(cy - np.mean([(part[1] + part[3]) / 2 for part in row])) > row_tolerance:
                    rows.append([item])
                else:
                    row.append(item)

            lines = []
            for row in sorted(rows, key=lambda current: np.mean([(part[1] + part[3]) / 2 for part in current])):
                row.sort(key=lambda value: value[0])
                heights = [max(1.0, item[3] - item[1]) for item in row]
                char_gap = float(np.median(heights)) * 0.9
                word_gap = float(np.median(heights)) * 0.4
                line = row[0][4]
                previous_right = row[0][2]
                previous_text = row[0][4]
                for item in row[1:]:
                    gap_threshold = char_gap if len(previous_text) == 1 and len(item[4]) == 1 else word_gap
                    line += (" " if item[0] - previous_right > gap_threshold else "") + item[4]
                    previous_right = item[2]
                    previous_text = item[4]
                lines.append(line)
            text = " ".join(lines)
        else:
            text = " ".join(item[0] for item in entries)
        confidence = sum(item[1] * max(1, len(item[0])) for item in entries) / sum(max(1, len(item[0])) for item in entries)
        return text, confidence

    @staticmethod
    def _choose_prediction(predictions: list[tuple[str, float]]) -> tuple[str, float]:
        """Prefer a plausible reading that is repeated across image variants."""
        if not predictions:
            return "", 0.0

        normalized = [
            "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())
            for text, _score in predictions
        ]
        weights = [max(0.05, min(1.0, score)) for _text, score in predictions]
        total_weight = sum(weights)
        ranked: list[tuple[float, float, int]] = []
        for index, (_text, confidence) in enumerate(predictions):
            reference = normalized[index]
            agreement = 0.0
            for other_index, other in enumerate(normalized):
                if not reference or not other:
                    continue
                similarity = SequenceMatcher(None, reference, other, autojunk=False).ratio()
                # Partial line detections still support the same phrase, but
                # unrelated one-off guesses should contribute almost nothing.
                agreement += weights[other_index] * max(0.0, (similarity - 0.35) / 0.65)
            agreement /= total_weight
            effective_confidence = 0.55 * confidence + 0.45 * agreement
            ranked.append((effective_confidence, confidence, index))

        effective_confidence, _raw_confidence, best_index = max(ranked)
        return predictions[best_index][0], effective_confidence

    def run(self) -> None:
        try:
            normalize = lambda value: "".join(
                char for char in unicodedata.normalize("NFKC", value).casefold() if char.isalnum()
            )

            def recognize(engine) -> tuple[str, float]:
                direct_predictions: list[tuple[str, float]] = []
                single_line = self.images[0].shape[1] / max(1, self.images[0].shape[0]) >= 1.8
                for image in self.images:
                    # The image is already cropped to the handwritten message.
                    # Direct line recognition is much faster than running the
                    # text detector on every morphology variant.
                    result = engine(image, use_det=False, use_cls=False)
                    prediction = self._combine_result(result)
                    if prediction[0]:
                        direct_predictions.append(prediction)
                    if single_line and len(direct_predictions) >= 2:
                        first, second = direct_predictions[-2:]
                        similarity = SequenceMatcher(
                            None, normalize(first[0]), normalize(second[0]), autojunk=False
                        ).ratio()
                        if min(first[1], second[1]) >= 0.88 and similarity >= 0.95:
                            return self._choose_prediction([first, second])

                # Run line detection once as a fallback for multi-line or
                # uncertain handwriting, rather than once for every variant.
                detected = self._combine_result(engine(self.images[0], use_det=True, use_cls=False))
                if detected[0]:
                    direct_predictions.append(detected)
                return self._choose_prediction(direct_predictions)

            if self.language == "ru":
                best = recognize(get_ocr_engine("ru"))
            elif self.language == "en":
                best = recognize(get_ocr_engine("en"))
            else:
                best = recognize(get_ocr_engine("ru"))
                normalized = normalize(best[0])
                cyrillic_count = sum("\u0400" <= char <= "\u04ff" for char in normalized)
                script_ratio = cyrillic_count / max(1, len(normalized))
                if script_ratio < 0.30 or best[1] < 0.50:
                    best = recognize(get_ocr_engine("en"))
            self.signals.finished.emit(self.event_id, best[0], best[1], "")
        except Exception as exc:
            self.signals.finished.emit(self.event_id, "", 0.0, str(exc))


class InterpreterOverlay(QWidget):
    VK_F8 = 0x77

    def __init__(self, app: QApplication) -> None:
        super().__init__()
        self.app = app
        self.settings = QSettings("DotaMapInterpreter", "DotaMapInterpreter")
        screen = app.primaryScreen().availableGeometry()
        size = min(360, screen.width(), screen.height())
        geometry = (
            int(self.settings.value("region/left", screen.left())),
            int(self.settings.value("region/top", screen.bottom() - size + 1)),
            int(self.settings.value("region/width", size)),
            int(self.settings.value("region/height", size)),
        )
        self.region = {"left": geometry[0], "top": geometry[1], "width": geometry[2], "height": geometry[3]}
        self.selector = RegionFrame(geometry, self._save_region)
        self.selector.hide()
        self.editing_region = True
        self.region_selection_active = False
        self.running = False
        self.capture_error_active = False
        self.key_states: dict[int, bool] = {}
        self.region_vk = int(self.settings.value("hotkeys/region", self.VK_F8))
        self.ocr_language = str(self.settings.value("ocr/language", "auto"))
        self.idle_seconds = int(self.settings.value("recognition/idle_seconds", IDLE_SECONDS))
        self.display_seconds = int(self.settings.value("recognition/display_seconds", TEXT_DISPLAY_MS // 1000))
        if self.ocr_language not in ("ru", "en", "auto"):
            self.ocr_language = "auto"
        self.detector = MarkDetector()
        self.ping_detector = PingDetector() if PING_DETECTION_ENABLED else None
        self.pending_candidate: MarkCandidate | None = None
        self.pending_frame: np.ndarray | None = None
        self.pending_since = 0.0
        self.mark_latched = False
        self.pending_context: dict[int, tuple[MarkCandidate, str, str]] = {}
        self.last_recognized_message = ""
        self.event_id = 0
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)

        self.setWindowTitle("twitch/blacksblade")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet(
            "QWidget#panel { background: rgba(17, 17, 17, 228); "
            "border: 1px solid rgba(220, 220, 220, 120); border-radius: 16px; }"
            "QLabel { color: #f1f5fb; }"
        )
        panel = QWidget(self)
        panel.setObjectName("panel")
        title = QLabel("twitch/blacksblade")
        title.setStyleSheet("color: #d0d0d0; font-size: 10px; font-weight: 700;")
        self.message = QLabel("Перетащите рамку на миникарту, измените размер за угол. F8 — начать.")
        self.message.setFont(QFont("Segoe UI", 12))
        self.message.setWordWrap(True)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 13, 16, 15)
        layout.setSpacing(8)
        self.ping_message = QLabel("\u041f\u0438\u043d\u0433\u0438: \u043e\u0436\u0438\u0434\u0430\u044e ")
        self.ping_message.setStyleSheet("color: #cecece; font-size: 11px;")
        self.ping_message.setWordWrap(True)
        if not PING_DETECTION_ENABLED:
            self.ping_message.hide()
        layout.addWidget(title)
        layout.addWidget(self.message)
        layout.addWidget(self.ping_message)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(panel)
        self.setMinimumWidth(260)
        self.setMaximumWidth(440)
        self._fit_overlay()

        self.capture_timer = QTimer(self)
        self.capture_timer.setInterval(100)
        self.capture_timer.timeout.connect(self.capture_frame)
        self.hotkey_timer = QTimer(self)
        self.hotkey_timer.setInterval(50)
        self.hotkey_timer.timeout.connect(self.poll_hotkeys)
        self.hotkey_timer.start()
        self.focus_timer = QTimer(self)
        self.focus_timer.setInterval(400)
        self.focus_timer.timeout.connect(self._sync_game_visibility)
        self.focus_timer.start()
        self.text_display_timer = QTimer(self)
        self.text_display_timer.setSingleShot(True)
        self.text_display_timer.setInterval(self.display_seconds * 1000)
        self.text_display_timer.timeout.connect(self._expire_recognized_message)
        self.menu_dialog = None
        self.menu_hidden_for_game = False
        self._create_tray()
        QTimer.singleShot(0, self._show_startup_menu)
        QTimer.singleShot(0, self._sync_game_visibility)

    def _reset_ping_detector(self) -> None:
        if self.ping_detector is not None:
            self.ping_detector.reset()

    def _position_top_right(self) -> None:
        area = self.app.primaryScreen().availableGeometry()
        self.move(area.right() - self.width() - 24, area.top() + 24)

    def _expire_recognized_message(self) -> None:
        if self.message.text() == self.last_recognized_message:
            self.message.clear()
            self._fit_overlay()
        self.last_recognized_message = ""

    def _show_startup_menu(self) -> None:
        if foreground_process_name() != "dota2.exe":
            self.open_app_menu()

    def set_overlay_message(self, text: str) -> None:
        self.message.setText(text)
        self._fit_overlay()

    def _fit_overlay(self) -> None:
        widths = []
        message_metrics = self.message.fontMetrics()
        for line in self.message.text().splitlines() or [""]:
            widths.append(message_metrics.horizontalAdvance(line))
        if self.ping_message.isVisible():
            ping_metrics = self.ping_message.fontMetrics()
            for line in self.ping_message.text().splitlines() or [""]:
                widths.append(ping_metrics.horizontalAdvance(line))
        title_label = self.findChild(QLabel)
        if title_label is not None:
            widths.append(title_label.fontMetrics().horizontalAdvance(title_label.text()))
        target_width = max(260, min(440, max(widths, default=0) + 42))
        self.setFixedWidth(target_width)
        self.adjustSize()
        self._position_top_right()

    def _sync_game_visibility(self) -> None:
        in_dota = foreground_process_name() == "dota2.exe"
        if in_dota:
            if self.menu_dialog is not None and self.menu_dialog.isVisible():
                self.menu_dialog.hide()
                self.menu_hidden_for_game = True
            if self.running:
                self.show()
            else:
                self.hide()
            if self.editing_region and self.region_selection_active:
                self.selector.show()
                self.selector.raise_()
            else:
                self.selector.hide()
        else:
            self.hide()
            if self.menu_hidden_for_game and self.menu_dialog is not None:
                self.menu_dialog.show()
                self.menu_dialog.raise_()
                self.menu_hidden_for_game = False
            if self.editing_region and self.region_selection_active:
                self.selector.show()
                self.selector.raise_()
            else:
                self.selector.hide()

        if self.running and not in_dota and self.capture_timer.isActive():
            self.capture_timer.stop()
            self.detector.reset()
            self._reset_ping_detector()
            self.pending_candidate = None
            self.pending_frame = None
            self.mark_latched = False
        elif self.running and in_dota and not self.capture_timer.isActive():
            self.detector.reset()
            self._reset_ping_detector()
            self.capture_timer.start(100)
            self.set_overlay_message("\u0414\u043e\u0442\u0430 \u0430\u043a\u0442\u0438\u0432\u043d\u0430; \u043e\u0442\u0441\u043b\u0435\u0436\u0438\u0432\u0430\u043d\u0438\u0435 \u0432\u043e\u0437\u043e\u0431\u043d\u043e\u0432\u043b\u0435\u043d\u043e.")

    def _create_tray(self) -> None:
        self.tray = QSystemTrayIcon(self)
        self.tray.setIcon(QIcon(asset_path("assets/app_icon.ico")))
        self.tray.activated.connect(self._tray_activated)
        menu = QMenu()
        open_menu = QAction("\u041e\u0442\u043a\u0440\u044b\u0442\u044c \u043c\u0435\u043d\u044e", self)
        open_menu.triggered.connect(self.open_app_menu)
        quit_action = QAction("\u0412\u044b\u0445\u043e\u0434", self)
        quit_action.triggered.connect(self.app.quit)
        menu.addAction(open_menu)
        menu.addSeparator()
        menu.addAction(quit_action)
        self.tray.setContextMenu(menu)
        self.tray.setToolTip("twitch/blacksblade")
        self.tray.show()
        self.app.aboutToQuit.connect(self.selector.close)

    def _tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.open_app_menu()

    def open_app_menu(self) -> None:
        if self.menu_dialog is None:
            dialog = AppMenuDialog(
                self.ocr_language,
                self.region_vk,
                self.idle_seconds,
                self.display_seconds,
                self.settings,
                self.running,
            )
            dialog.setModal(False)
            dialog.finished.connect(lambda result, menu=dialog: self._app_menu_finished(menu, result))
            self.menu_dialog = dialog
        self.menu_dialog.show()
        self.menu_dialog.raise_()
        self.menu_dialog.activateWindow()

    def _app_menu_finished(self, dialog: AppMenuDialog, result: int) -> None:
        if dialog is not self.menu_dialog:
            return
        if result == QDialog.DialogCode.Accepted:
            self.ocr_language = str(dialog.language.currentData())
            self.region_vk = dialog.region_key.vk
            self.idle_seconds = dialog.idle.value()
            self.display_seconds = dialog.display.value()
            self.settings.setValue("ocr/language", self.ocr_language)
            self.settings.setValue("hotkeys/region", self.region_vk)
            self.settings.setValue("recognition/idle_seconds", self.idle_seconds)
            self.settings.setValue("recognition/display_seconds", self.display_seconds)
            for color, field in dialog.player_fields.items():
                self.settings.setValue(f"players/{color}", field.text().strip())
            self.text_display_timer.setInterval(self.display_seconds * 1000)
            self.set_overlay_message("\u041d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0438 \u0441\u043e\u0445\u0440\u0430\u043d\u0435\u043d\u044b.")
            if dialog.region_requested:
                if self.running:
                    self.toggle_region_mode()
                else:
                    self.region_selection_active = True
                    self.selector.setGeometry(
                        self.region["left"], self.region["top"], self.region["width"], self.region["height"]
                    )
                    self.selector.show()
                    self.selector.raise_()
        self.menu_dialog = None
        dialog.deleteLater()

    def poll_hotkeys(self) -> None:
        if QApplication.activeModalWidget() is not None:
            return
        key = self.region_vk
        down = bool(ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000)
        if down and not self.key_states.get(key, False):
            self.toggle_region_mode()
        self.key_states[key] = down

    def _save_region(self) -> None:
        rect = self.selector.geometry()
        self.region = {"left": rect.x(), "top": rect.y(), "width": rect.width(), "height": rect.height()}
        for key, value in self.region.items():
            self.settings.setValue(f"region/{key}", value)

    def toggle_region_mode(self) -> None:
        if self.editing_region:
            self._save_region()
            self.selector.hide()
            self.region_selection_active = False
            self.editing_region = False
            self.running = True
            self.capture_error_active = False
            self.capture_timer.setInterval(100)
            self.detector.reset()
            self._reset_ping_detector()
            self.pending_candidate = None
            self.pending_frame = None
            self.mark_latched = False
            self.capture_timer.start(100)
            self.set_overlay_message("Наблюдение включено. Клавиша области снова откроет рамку.")
        else:
            self.capture_timer.stop()
            self.running = False
            self.detector.reset()
            self._reset_ping_detector()
            self.pending_candidate = None
            self.pending_frame = None
            self.mark_latched = False
            self.selector.setGeometry(
                self.region["left"], self.region["top"], self.region["width"], self.region["height"]
            )
            self.region_selection_active = True
            self.selector.show()
            self.selector.raise_()
            self.editing_region = True
            self.set_overlay_message("Перетащите рамку или измените её размер. Нажмите горячую клавишу области для фиксации.")

    def _new_stroke_pixels(
        self,
        candidate: MarkCandidate,
        previous: MarkCandidate | None,
        frame: np.ndarray,
        previous_frame: np.ndarray | None,
    ) -> int:
        if previous is None:
            return candidate.pixels
        height, width = self.region["height"], self.region["width"]
        current = np.zeros((height, width), dtype=np.uint8)
        prior = np.zeros((height, width), dtype=np.uint8)
        current[candidate.y:candidate.y + candidate.height, candidate.x:candidate.x + candidate.width] = candidate.mask
        prior[previous.y:previous.y + previous.height, previous.x:previous.x + previous.width] = previous.mask
        added = cv2.countNonZero(cv2.bitwise_and(current, cv2.bitwise_not(prior)))
        if previous_frame is None or previous_frame.shape != frame.shape or self.detector.background is None:
            return added
        baseline = self.detector.background
        previous_strength = np.max(np.abs(previous_frame.astype(np.float32) - baseline), axis=2)
        current_strength = np.max(np.abs(frame.astype(np.float32) - baseline), axis=2)
        frame_change = np.max(np.abs(frame.astype(np.int16) - previous_frame.astype(np.int16)), axis=2)
        overlap = (current > 0) & (prior > 0)
        stronger = overlap & ((current_strength - previous_strength) > 18)
        recolored = overlap & (frame_change > 24) & (current_strength >= previous_strength * 0.82)
        return added + int(np.count_nonzero(stronger | recolored))

    def _merge_candidates(self, first: MarkCandidate, second: MarkCandidate) -> MarkCandidate:
        x0, y0 = min(first.x, second.x), min(first.y, second.y)
        x1 = max(first.x + first.width, second.x + second.width)
        y1 = max(first.y + first.height, second.y + second.height)
        merged = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for item in (first, second):
            x, y = item.x - x0, item.y - y0
            target = merged[y:y + item.height, x:x + item.width]
            cv2.bitwise_or(target, item.mask, dst=target)
        return MarkCandidate(x0, y0, x1 - x0, y1 - y0, cv2.countNonZero(merged), merged, first.color_bgr)

    def _player_label(self, bgr: tuple[int, int, int]) -> str:
        color = color_name(bgr)
        custom = str(self.settings.value(f"players/{color}", "")).strip()
        return f"{custom} ({color})" if custom else f"Игрок ({color})"

    def _ocr_images(self, candidate: MarkCandidate) -> list[np.ndarray]:
        source = candidate.mask
        ys, xs = np.where(source > 0)
        if len(xs):
            source = source[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        scale = max(3, min(7, 480 // max(1, source.shape[0])))
        variants = [
            source,
            cv2.dilate(source, np.ones((2, 2), np.uint8), iterations=1),
            cv2.morphologyEx(source, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8)),
            cv2.morphologyEx(source, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8)),
            cv2.morphologyEx(source, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8)),
        ]
        images = []
        for variant in variants:
            enlarged = cv2.resize(variant, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            image = cv2.copyMakeBorder(255 - enlarged, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
            images.append(image)
        return images

    def _finalize_mark(self, candidate: MarkCandidate) -> None:
        self.event_id += 1
        event_id = self.event_id
        zone = classify_map_location(
            candidate.x + candidate.width / 2,
            candidate.y + candidate.height / 2,
            self.region["width"],
            self.region["height"],
        )
        player = self._player_label(candidate.color_bgr)
        self.pending_context[event_id] = (candidate, player, zone)
        task = OcrTask(event_id, self._ocr_images(candidate), self.ocr_language)
        task.signals.finished.connect(self.ocr_finished)
        self.pool.start(task)

    def ocr_finished(self, event_id: int, text: str, confidence: float, error: str) -> None:
        context = self.pending_context.pop(event_id, None)
        if not context:
            return
        _candidate, player, zone = context
        if not text or confidence < 0.50:
            return
        prefix = "\u0412\u043e\u0437\u043c\u043e\u0436\u043d\u044b\u0439 \u0442\u0435\u043a\u0441\u0442" if confidence < 0.76 else "\u0422\u0435\u043a\u0441\u0442"
        self.last_recognized_message = f"{player} \u00b7 {zone}\n{prefix}: \u00ab{text}\u00bb ({confidence:.0%})"
        self.set_overlay_message(self.last_recognized_message)
        self.text_display_timer.start()

    def _format_ping(self, ping) -> str:
        zone = classify_map_location(ping.x, ping.y, self.region["width"], self.region["height"])
        return f"{self._player_label(ping.color_bgr)} \u00b7 {zone} \u00b7 {ping.kind}"

    def capture_frame(self) -> None:
        stage = "screen capture"
        try:
            with mss.mss() as sct:
                shot = np.asarray(sct.grab(self.region))
            frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
            if self.capture_error_active:
                self.capture_error_active = False
                self.capture_timer.setInterval(100)
                self.capture_timer.start(100)
                self.set_overlay_message("\u0417\u0430\u0445\u0432\u0430\u0442 \u044d\u043a\u0440\u0430\u043d\u0430 \u0432\u043e\u0441\u0441\u0442\u0430\u043d\u043e\u0432\u043b\u0435\u043d.")
            now = time.monotonic()
            stage = "ping detection"
            if self.ping_detector is None:
                ping_events = []
                ignored_ping_mask = None
            else:
                ping_events = self.ping_detector.update(frame, now)
                ignored_ping_mask = self.ping_detector.active_mask
            stage = "drawing detection"
            candidate = self.detector.update(frame, ignored_ping_mask)
            if candidate is not None and not self.mark_latched:
                if self.pending_candidate is None:
                    self.pending_candidate = candidate
                    self.pending_since = now
                else:
                    new_pixels = self._new_stroke_pixels(
                        candidate, self.pending_candidate, frame, self.pending_frame
                    )
                    if new_pixels >= 3:
                        self.pending_since = now
                    self.pending_candidate = self._merge_candidates(self.pending_candidate, candidate)
                self.pending_frame = frame.copy()
                if now - self.pending_since >= self.idle_seconds:
                    completed = self.pending_candidate
                    self.pending_candidate = None
                    self.pending_frame = None
                    self.mark_latched = True
                    if completed is not None:
                        self.detector.commit(frame)
                        self._finalize_mark(completed)
            elif candidate is None and self.pending_candidate is not None:
                self.pending_frame = frame.copy()
                if now - self.pending_since >= self.idle_seconds:
                    completed = self.pending_candidate
                    self.pending_candidate = None
                    self.pending_frame = None
                    self.mark_latched = True
                    self.detector.commit(frame)
                    self._finalize_mark(completed)
            elif candidate is None and self.pending_candidate is None:
                self.mark_latched = False

            for ping in ping_events:
                self.ping_message.setText(self._format_ping(ping))
                self._fit_overlay()
        except Exception as exc:
            first_error = not self.capture_error_active
            self.capture_error_active = True
            self.capture_timer.setInterval(1000)
            self.capture_timer.start(1000)
            self.detector.reset()
            self._reset_ping_detector()
            self.pending_candidate = None
            self.pending_frame = None
            self.mark_latched = False
            if first_error:
                self.set_overlay_message(f"\u041e\u0448\u0438\u0431\u043a\u0430 \u0432 \u044d\u0442\u0430\u043f\u0435 {stage}; \u043f\u043e\u0432\u0442\u043e\u0440 \u0447\u0435\u0440\u0435\u0437 1 \u0441\u0435\u043a. {exc}")


def main() -> int:
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(asset_path("assets/app_icon.ico")))
    app.setQuitOnLastWindowClosed(False)
    overlay = InterpreterOverlay(app)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
