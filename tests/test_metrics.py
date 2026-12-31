"""Testes da camada pura de métricas de negócio."""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pytest

from src.formatting import format_brl, format_delta_pct, format_int, format_pct
from src.metrics import (
    average_revenue_per_client,
    average_ticket_value,
    cancellation_rate,
    filter_by_category,
    filter_by_period,
    metrics_by_period,
    monthly_revenue,
    monthly_revenue_mom_delta,
    products_sold,
    revenue_by_category,
    revenue_by_channel,
    sales_summary,
    top_cities_by_revenue,
    total_orders,
    total_revenue,
    unique_clients,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "data": pd.Timestamp("2025-01-10"),
                "mes": "2025-01",
                "produto": "Produto A",
                "categoria": "Eletrônicos",
                "cliente_id": "CLI-1",
                "cidade": "São Paulo",
                "canal": "site",
                "quantidade": 2,
                "preco_unitario": 100.0,
                "status": "concluido",
                "receita": 200.0,
            },
            {
                "pedido_id": "PED-2",
                "data": pd.Timestamp("2025-01-20"),
                "mes": "2025-01",
                "produto": "Produto B",
                "categoria": "Móveis",
                "cliente_id": "CLI-1",
                "cidade": "Rio de Janeiro",
                "canal": "marketplace",
                "quantidade": 1,
                "preco_unitario": 300.0,
                "status": "concluido",
                "receita": 300.0,
            },
            {
                "pedido_id": "PED-3",
                "data": pd.Timestamp("2025-02-05"),
                "mes": "2025-02",
                "produto": "Produto C",
                "categoria": "Eletrônicos",
                "cliente_id": "CLI-2",
                "cidade": "São Paulo",
                "canal": "site",
                "quantidade": 3,
                "preco_unitario": 200.0,
                "status": "concluido",
                "receita": 600.0,
            },
            {
                "pedido_id": "PED-4",
                "data": pd.Timestamp("2025-02-10"),
                "mes": "2025-02",
                "produto": "Produto D",
                "categoria": "Móveis",
                "cliente_id": "CLI-3",
                "cidade": "Curitiba",
                "canal": "aplicativo",
                "quantidade": 1,
                "preco_unitario": 500.0,
                "status": "cancelado",
                "receita": 500.0,
            },
        ]
    )


def test_core_metrics() -> None:
    df = _sample_df()
    assert total_revenue(df) == Decimal("1100.00")
    assert total_orders(df) == 3
    assert products_sold(df) == 6
    assert unique_clients(df) == 2
    assert average_ticket_value(df) == Decimal("366.67")
    assert average_revenue_per_client(df) == Decimal("550.00")
    assert cancellation_rate(df) == 25.0

    summary = sales_summary(df)
    assert summary["receita_total"] == Decimal("1100.00")
    assert summary["receita_media_por_cliente"] == Decimal("550.00")


def test_empty_dataframe_metrics() -> None:
    empty = _sample_df().iloc[0:0]
    assert total_revenue(empty) == Decimal("0.00")
    assert total_orders(empty) == 0
    assert products_sold(empty) == 0
    assert unique_clients(empty) == 0
    assert average_ticket_value(empty) == Decimal("0.00")
    assert average_revenue_per_client(empty) == Decimal("0.00")
    assert cancellation_rate(empty) == 0.0
    assert monthly_revenue(empty).empty
    assert top_cities_by_revenue(empty).empty
    assert revenue_by_channel(empty).empty
    assert revenue_by_category(empty).empty


def test_filters_and_rankings() -> None:
    df = _sample_df()

    eletronicos = filter_by_category(df, "eletrônicos")
    assert len(eletronicos) == 2
    assert total_revenue(eletronicos) == Decimal("800.00")

    jan = filter_by_period(df, "2025-01-01", "2025-01-31")
    assert total_revenue(jan) == Decimal("500.00")

    period_summary = metrics_by_period(df, "2025-01-01", "2025-01-31", category="Eletrônicos")
    assert period_summary["receita_total"] == Decimal("200.00")
    assert period_summary["total_pedidos"] == 1

    cities = top_cities_by_revenue(df, limit=2)
    assert cities.iloc[0]["cidade"] == "São Paulo"
    assert cities.iloc[0]["receita"] == 800.0

    channels = revenue_by_channel(df)
    assert channels.iloc[0]["canal"] == "site"
    assert channels.iloc[0]["pedidos"] == 2

    categories = revenue_by_category(df)
    assert categories.iloc[0]["categoria"] == "Eletrônicos"

    mom = monthly_revenue_mom_delta(df)
    assert mom["current_month"] == "2025-02"
    assert mom["previous_month"] == "2025-01"
    assert mom["revenue_delta_pct"] == 20.0


def test_invalid_period_raises_value_error() -> None:
    df = _sample_df()
    with pytest.raises(ValueError, match="Data inválida"):
        filter_by_period(df, "2025-13-01", "2025-12-31")
    with pytest.raises(ValueError, match="não pode ser maior"):
        filter_by_period(df, "2025-06-01", "2025-01-01")


def test_ptbr_formatting() -> None:
    assert format_brl(Decimal("1234567.89")) == "R$ 1.234.567,89"
    assert format_brl(Decimal("-42.5")) == "-R$ 42,50"
    assert format_int(1482) == "1.482"
    assert format_pct(18.45, decimals=1) == "18,4%"
    assert format_delta_pct(12.5) == "+12,5% vs mês ant."
    assert format_delta_pct(-3.1) == "-3,1% vs mês ant."
    assert format_delta_pct(None) is None
