"""Formatting helpers (Indian comma grouping) shared across backend narratives."""

from __future__ import annotations


def format_indian_int(value: int | float, signed: bool = False) -> str:
    """Format an integer with Indian digit grouping (e.g., 19765206 -> '1,97,65,206')."""
    n = int(round(value))
    sign = ""
    if n < 0:
        sign = "-"
        n = -n
    elif signed and n > 0:
        sign = "+"
    s = str(n)
    if len(s) <= 3:
        return sign + s
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    parts.reverse()
    return sign + ",".join(parts) + "," + last3


def format_inr(value: int | float, signed: bool = False) -> str:
    """Format ₹ amount with Indian grouping (e.g., 600000 -> '₹6,00,000')."""
    n = int(round(value))
    if n < 0:
        return "-₹" + format_indian_int(-n)
    if signed and n > 0:
        return "+₹" + format_indian_int(n)
    return "₹" + format_indian_int(n)
