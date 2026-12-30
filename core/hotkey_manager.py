"""Windows global emergency kill-switch hotkey via Win32 RegisterHotKey."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Signal

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_MODIFIER_MAP: dict[str, int] = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "alt": MOD_ALT,
    "win": MOD_WIN,
    "super": MOD_WIN,
}

_SPECIAL_VK_MAP: dict[str, int] = {
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pause": 0x13,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}


def parse_hotkey(hotkey_label: str) -> tuple[int, int]:
    """Parse a human-readable hotkey like 'Ctrl+Shift+X' into (modifiers, vk_code)."""
    parts = [p.strip().lower() for p in hotkey_label.split("+") if p.strip()]
    if not parts:
        raise ValueError("Hotkey string cannot be empty.")

    modifiers = MOD_NOREPEAT
    vk_code: int | None = None

    for part in parts:
        if part in _MODIFIER_MAP:
            modifiers |= _MODIFIER_MAP[part]
        elif part in _SPECIAL_VK_MAP:
            vk_code = _SPECIAL_VK_MAP[part]
        elif len(part) == 1 and part.isalnum():
            vk_code = ord(part.upper())
        else:
            raise ValueError(f"Unsupported hotkey token: {part!r}")

    if vk_code is None:
        raise ValueError(f"No primary key found in hotkey: {hotkey_label!r}")

    return modifiers, vk_code


class _WinHotkeyEventFilter(QAbstractNativeEventFilter):
    """Intercepts Windows WM_HOTKEY messages on the Qt GUI thread."""

    def __init__(self, hotkey_id: int, callback) -> None:
        super().__init__()
        self._hotkey_id = hotkey_id
        self._callback = callback

    def nativeEventFilter(self, eventType, message):
        if eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and msg.wParam == self._hotkey_id:
                    self._callback()
                    return True, 0
            except Exception:
                pass
        return False, 0


class GlobalHotkeyManager(QObject):
    """Registers a system-wide Windows hotkey (default: Ctrl+Shift+X) as a kill switch."""

    triggered = Signal()

    def __init__(
        self,
        hotkey_label: str = "Ctrl+Shift+X",
        hotkey_id: int = 0x5653,  # 'VS'
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.hotkey_label = hotkey_label
        self.hotkey_id = hotkey_id
        self._registered = False
        self._event_filter: _WinHotkeyEventFilter | None = None

    def register(self, app) -> bool:
        """Register the global hotkey and attach the native event filter to QApplication."""
        if sys.platform != "win32":
            return False
        if self._registered:
            return True

        modifiers, vk_code = parse_hotkey(self.hotkey_label)
        user32 = ctypes.windll.user32
        ok = bool(user32.RegisterHotKey(None, self.hotkey_id, modifiers, vk_code))
        if not ok:
            return False

        self._event_filter = _WinHotkeyEventFilter(
            hotkey_id=self.hotkey_id,
            callback=self.triggered.emit,
        )
        app.installNativeEventFilter(self._event_filter)
        self._registered = True
        return True

    def unregister(self, app=None) -> None:
        """Unregister the global hotkey and remove the native event filter."""
        if not self._registered:
            return
        if sys.platform == "win32":
            ctypes.windll.user32.UnregisterHotKey(None, self.hotkey_id)
        if app is not None and self._event_filter is not None:
            app.removeNativeEventFilter(self._event_filter)
        self._event_filter = None
        self._registered = False
