"""Camada pura de métricas de negócio — fonte única de verdade para Painel e Chat."""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import pandas as pd

TWO_PLACES = Decimal("0.01")


def _to_money(value: Decimal | float | int) -> Decimal:
    return Decimal(str(value)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def _parse_iso_date(value: str, label: str) -> date:
    try:
        return date.fromisoformat(value.strip())
    except (AttributeError, ValueError) as exc:
        raise ValueError(
            f"Data inválida para '{label}': '{value}'. Use o formato AAAA-MM-DD."
        ) from exc


def filter_by_category(
    df: pd.DataFrame,
    categories: list[str] | str | None = None,
) -> pd.DataFrame:
    """Filtra o DataFrame por uma ou mais categorias (case-insensitive)."""
    if not categories:
        return df.copy()

    if isinstance(categories, str):
        selected = [categories.strip().lower()]
    else:
        selected = [cat.strip().lower() for cat in categories if str(cat).strip()]

    if not selected:
        return df.copy()

    normalized_col = df["categoria"].astype(str).str.strip().str.lower()
    return df[normalized_col.isin(selected)].copy()


def filter_by_period(
    df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Filtra o DataFrame inclusivamente por período (formato AAAA-MM-DD)."""
    if not start_date and not end_date:
        return df.copy()

    parsed_start = _parse_iso_date(start_date, "start_date") if start_date else None
    parsed_end = _parse_iso_date(end_date, "end_date") if end_date else None

    if parsed_start and parsed_end and parsed_start > parsed_end:
        raise ValueError(
            f"A data inicial ({parsed_start.isoformat()}) não pode ser maior que a "
            f"data final ({parsed_end.isoformat()})."
        )

    dates = pd.to_datetime(df["data"], errors="coerce")
    mask = dates.notna()
    if parsed_start:
        mask &= dates.dt.date >= parsed_start
    if parsed_end:
        mask &= dates.dt.date <= parsed_end

    return df[mask].copy()


def completed_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna apenas os pedidos com status concluído."""
    return df[df["status"] == "concluido"].copy()


def total_revenue(df: pd.DataFrame) -> Decimal:
    """Soma a receita dos pedidos concluídos."""
    valid = completed_orders(df)
    if valid.empty:
        return Decimal("0.00")
    return _to_money(valid["receita"].sum())


def total_orders(df: pd.DataFrame) -> int:
    """Conta pedidos únicos concluídos."""
    return int(completed_orders(df)["pedido_id"].nunique())


def products_sold(df: pd.DataFrame) -> int:
    """Soma a quantidade de itens vendidos em pedidos concluídos."""
    valid = completed_orders(df)
    if valid.empty:
        return 0
    return int(valid["quantidade"].sum())


def unique_clients(df: pd.DataFrame) -> int:
    """Conta clientes únicos que tiveram pedidos concluídos."""
    return int(completed_orders(df)["cliente_id"].nunique())


def average_ticket_value(df: pd.DataFrame) -> Decimal:
    """Calcula o ticket médio (receita total / pedidos concluídos)."""
    orders = total_orders(df)
    if orders == 0:
        return Decimal("0.00")
    return _to_money(total_revenue(df) / orders)


def average_revenue_per_client(df: pd.DataFrame) -> Decimal:
    """Calcula a receita média por cliente único (pedidos concluídos)."""
    clients = unique_clients(df)
    if clients == 0:
        return Decimal("0.00")
    return _to_money(total_revenue(df) / clients)


def cancellation_rate(df: pd.DataFrame) -> float:
    """Calcula a taxa de cancelamento (%) considerando todos os pedidos únicos."""
    total = int(df["pedido_id"].nunique())
    if total == 0:
        return 0.0
    cancelled = int(df.loc[df["status"] == "cancelado", "pedido_id"].nunique())
    return round((cancelled / total) * 100, 2)


def monthly_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa receita e quantidade de pedidos concluídos por mês (YYYY-MM)."""
    valid = completed_orders(df)
    valid = valid[valid["mes"].notna()].copy()
    if valid.empty:
        return pd.DataFrame(columns=["mes", "receita", "pedidos"])

    grouped = (
        valid.groupby("mes", as_index=False)
        .agg(
            receita=("receita", "sum"),
            pedidos=("pedido_id", "nunique"),
        )
        .sort_values(by="mes")
        .reset_index(drop=True)
    )
    grouped["receita"] = grouped["receita"].round(2)
    grouped["pedidos"] = grouped["pedidos"].astype(int)
    return grouped


def monthly_revenue_mom_delta(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula a variação percentual mês a mês entre os dois últimos meses."""
    monthly = monthly_revenue(df)
    if len(monthly) < 2:
        return {
            "revenue_delta_pct": None,
            "orders_delta_pct": None,
            "current_month": monthly.iloc[-1]["mes"] if len(monthly) == 1 else None,
            "previous_month": None,
        }

    previous = monthly.iloc[-2]
    current = monthly.iloc[-1]

    prev_rev = float(previous["receita"])
    curr_rev = float(current["receita"])
    rev_delta = round(((curr_rev - prev_rev) / prev_rev) * 100, 2) if prev_rev > 0 else None

    prev_orders = int(previous["pedidos"])
    curr_orders = int(current["pedidos"])
    orders_delta = (
        round(((curr_orders - prev_orders) / prev_orders) * 100, 2) if prev_orders > 0 else None
    )

    return {
        "revenue_delta_pct": rev_delta,
        "orders_delta_pct": orders_delta,
        "current_month": str(current["mes"]),
        "previous_month": str(previous["mes"]),
    }


def top_cities_by_revenue(df: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    """Retorna o ranking das cidades com maior receita em pedidos concluídos."""
    valid = completed_orders(df)
    if valid.empty:
        return pd.DataFrame(columns=["cidade", "receita", "pedidos", "participacao_pct"])

    total = float(valid["receita"].sum())
    grouped = (
        valid.groupby("cidade", as_index=False)
        .agg(
            receita=("receita", "sum"),
            pedidos=("pedido_id", "nunique"),
        )
        .sort_values(by="receita", ascending=False)
        .head(max(1, int(limit)))
        .reset_index(drop=True)
    )
    grouped["receita"] = grouped["receita"].round(2)
    grouped["pedidos"] = grouped["pedidos"].astype(int)
    grouped["participacao_pct"] = (grouped["receita"] / total * 100).round(2) if total > 0 else 0.0
    return grouped


def revenue_by_channel(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa receita, pedidos e ticket médio por canal de venda."""
    valid = completed_orders(df)
    if valid.empty:
        return pd.DataFrame(
            columns=["canal", "receita", "pedidos", "ticket_medio", "participacao_pct"]
        )

    total = float(valid["receita"].sum())
    grouped = (
        valid.groupby("canal", as_index=False)
        .agg(
            receita=("receita", "sum"),
            pedidos=("pedido_id", "nunique"),
        )
        .sort_values(by="receita", ascending=False)
        .reset_index(drop=True)
    )
    grouped["receita"] = grouped["receita"].round(2)
    grouped["pedidos"] = grouped["pedidos"].astype(int)
    grouped["ticket_medio"] = (grouped["receita"] / grouped["pedidos"]).round(2)
    grouped["participacao_pct"] = (grouped["receita"] / total * 100).round(2) if total > 0 else 0.0
    return grouped


def revenue_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa receita e pedidos concluídos por categoria de produto."""
    valid = completed_orders(df)
    if valid.empty:
        return pd.DataFrame(columns=["categoria", "receita", "pedidos", "participacao_pct"])

    total = float(valid["receita"].sum())
    grouped = (
        valid.groupby("categoria", as_index=False)
        .agg(
            receita=("receita", "sum"),
            pedidos=("pedido_id", "nunique"),
        )
        .sort_values(by="receita", ascending=False)
        .reset_index(drop=True)
    )
    grouped["receita"] = grouped["receita"].round(2)
    grouped["pedidos"] = grouped["pedidos"].astype(int)
    grouped["participacao_pct"] = (grouped["receita"] / total * 100).round(2) if total > 0 else 0.0
    return grouped


def sales_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Consolida os principais KPIs das vendas em um único dicionário."""
    return {
        "receita_total": total_revenue(df),
        "total_pedidos": total_orders(df),
        "produtos_vendidos": products_sold(df),
        "clientes_unicos": unique_clients(df),
        "ticket_medio": average_ticket_value(df),
        "receita_media_por_cliente": average_revenue_per_client(df),
        "taxa_cancelamento_pct": cancellation_rate(df),
    }


def metrics_by_period(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    category: str | None = None,
) -> dict[str, Any]:
    """Calcula os principais KPIs para um período específico e categoria opcional."""
    filtered = filter_by_category(df, category) if category else df.copy()
    filtered = filter_by_period(filtered, start_date=start_date, end_date=end_date)
    summary = sales_summary(filtered)
    return {
        "periodo": {"inicio": start_date.strip(), "fim": end_date.strip()},
        "categoria": category.strip() if category else "todas",
        **summary,
    }
