"""Check which window is in the foreground (Windows only)."""

from __future__ import annotations

import sys


def title_matches(foreground_title: str, expected_substring: str) -> bool:
    """Case-insensitive substring match used by the foreground gate."""
    expected = (expected_substring or "").strip().casefold()
    if not expected:
        return False
    return expected in (foreground_title or "").casefold()


def get_foreground_window_title() -> str:
    """Return the active window title, or "" when unavailable/non-Windows."""
    if sys.platform != "win32":
        return ""

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int

    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    length = user32.GetWindowTextLengthW(hwnd)
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value


def is_game_foreground(expected_substring: str) -> bool:
    return title_matches(get_foreground_window_title(), expected_substring)
