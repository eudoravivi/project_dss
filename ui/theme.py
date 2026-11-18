from __future__ import annotations

from typing import Dict, Tuple

DARK_PALETTE: Dict[str, str] = {
    "app_bg": "#16171d",
    "sidebar_bg": "#1e1f26",
    "card_bg": "#252630",
    "input_bg": "#2e303d",
    "fig_bg": "#1e1e24",
    "ax_bg": "#25262e",
    "fg": "#e6e8ef",
    "muted": "#9aa0b2",
    "grid": "#363846",
    "border": "#3c3f50",
    "primary": "#38bdf8",
    "primary_hover": "#0ea5e9",
    "secondary": "#f59e0b",
    "accent": "#34d399",
    "danger": "#f87171",
    "danger_hover": "#ef4444",
    "ideal": "#a78bfa",
}

LIGHT_PALETTE: Dict[str, str] = {
    "app_bg": "#f1f5f9",
    "sidebar_bg": "#ffffff",
    "card_bg": "#ffffff",
    "input_bg": "#f8fafc",
    "fig_bg": "#f8fafc",
    "ax_bg": "#ffffff",
    "fg": "#0f172a",
    "muted": "#475569",
    "grid": "#e2e8f0",
    "border": "#cbd5e1",
    "primary": "#0284c7",
    "primary_hover": "#0369a1",
    "secondary": "#d97706",
    "accent": "#059669",
    "danger": "#dc2626",
    "danger_hover": "#b91c1c",
    "ideal": "#7c3aed",
}


def get_palette(dark_mode: bool = True) -> Dict[str, str]:
    """Zwraca słownik kolorów dla aktywnego motywu."""
    return DARK_PALETTE if dark_mode else LIGHT_PALETTE


def font_title() -> Tuple[str, int, str]:
    return ("Segoe UI", 16, "bold")


def font_section() -> Tuple[str, int, str]:
    return ("Segoe UI", 12, "bold")


def font_body() -> Tuple[str, int]:
    return ("Segoe UI", 11)


def font_small() -> Tuple[str, int]:
    return ("Segoe UI", 10)


def font_kpi_value() -> Tuple[str, int, str]:
    return ("Segoe UI", 20, "bold")