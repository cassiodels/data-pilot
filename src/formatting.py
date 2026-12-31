"""Funções utilitárias de formatação no padrão brasileiro (pt-BR)."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal


def format_brl(value: Decimal | float | int) -> str:
    """Formata um valor numérico como moeda brasileira (ex.: R$ 1.234.567,89)."""
    amount = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    sign = "-" if amount < 0 else ""
    formatted = f"{abs(amount):,.2f}"
    # Converte separadores US (1,234.56) -> BR (1.234,56)
    formatted_br = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{sign}R$ {formatted_br}"


def format_int(value: int) -> str:
    """Formata um inteiro com separador de milhar brasileiro (ex.: 1.482)."""
    return f"{int(value):,}".replace(",", ".")


def format_pct(value: float, decimals: int = 1) -> str:
    """Formata um percentual com vírgula decimal (ex.: 18,4%)."""
    return f"{value:.{decimals}f}%".replace(".", ",")


def format_delta_pct(value: float | None) -> str | None:
    """Formata uma variação percentual mês a mês para cards de KPI."""
    if value is None:
        return None
    sign = "+" if value > 0 else ""
    number = f"{sign}{value:.1f}%".replace(".", ",")
    return f"{number} vs mês ant."
