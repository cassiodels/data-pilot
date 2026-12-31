"""Testes do gerador de dados e do pipeline de ETL."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.generate_data import CSV_COLUMNS, generate_sales_csv
from src.preprocess import load_clean_sales, load_quality_report, preprocess_sales


def test_generate_and_preprocess_pipeline(tmp_path: Path) -> None:
    raw_path = tmp_path / "sales.csv"
    clean_path = tmp_path / "sales_clean.csv"
    report_path = tmp_path / "quality_report.json"

    generate_sales_csv(
        output_path=raw_path,
        seed=42,
        n_orders=200,
        invalid_dates=8,
        duplicates=10,
    )
    assert raw_path.exists()

    raw_df = pd.read_csv(raw_path)
    assert list(raw_df.columns) == CSV_COLUMNS
    assert len(raw_df) == 210

    clean_df, report = preprocess_sales(
        raw_path=raw_path,
        clean_path=clean_path,
        report_path=report_path,
    )
    assert clean_path.exists()
    assert report_path.exists()

    # Garante separador ';' e decimal ',' no arquivo salvo
    raw_clean_text = clean_path.read_text(encoding="utf-8")
    header = raw_clean_text.splitlines()[0]
    assert ";" in header

    reloaded = load_clean_sales(clean_path)
    assert len(reloaded) == len(clean_df) == 200
    assert "mes" in reloaded.columns
    assert "receita" in reloaded.columns
    assert set(reloaded["status"].unique()).issubset({"concluido", "cancelado"})
    assert int(reloaded["data"].isna().sum()) == report["invalid_dates_count"]
    assert int(reloaded["mes"].isna().sum()) == report["invalid_dates_count"]

    loaded_report = load_quality_report(report_path)
    assert loaded_report is not None
    assert loaded_report["raw_rows"] == 210
    assert loaded_report["clean_rows"] == 200
    assert loaded_report["duplicates_removed"] == 10
    assert loaded_report["invalid_dates_count"] == 8
    assert loaded_report["status_values_standardized"] > 0
