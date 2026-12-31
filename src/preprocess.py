"""Pipeline de ETL e relatório de qualidade de dados do Data Pilot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

RAW_PATH = Path("data/sales.csv")
CLEAN_PATH = Path("data_processed/sales_clean.csv")
REPORT_PATH = Path("data_processed/quality_report.json")

TEXT_COLUMNS = ("pedido_id", "produto", "categoria", "cliente_id", "cidade", "canal")


def preprocess_sales(
    raw_path: Path = RAW_PATH,
    clean_path: Path = CLEAN_PATH,
    report_path: Path = REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Limpa o sales.csv bruto e salva o CSV tratado (sep=';', decimal=',').

    Também gera um relatório JSON com métricas de qualidade antes e depois da limpeza.
    """
    df = pd.read_csv(raw_path, encoding="utf-8")
    raw_rows = int(len(df))
    raw_status_series = df["status"].astype(str)
    raw_status_variants = sorted(raw_status_series.unique().tolist())

    # 1. Conversão de datas (valores inválidos viram NaT)
    df["data"] = pd.to_datetime(df["data"], errors="coerce")

    # 2. Coluna auxiliar de mês (YYYY-MM), mantendo NaN para datas inválidas
    df["mes"] = df["data"].dt.strftime("%Y-%m")

    # 3. Padronização da coluna status (remove espaços e converte para minúsculas)
    clean_status_series = raw_status_series.str.strip().str.lower()
    status_values_standardized = int((raw_status_series != clean_status_series).sum())
    df["status"] = clean_status_series

    # 4. Remoção de espaços extras em colunas textuais
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # 5. Remoção de registros duplicados exatos
    before_dedup = int(len(df))
    df = df.drop_duplicates().copy()
    duplicates_removed = before_dedup - int(len(df))
    invalid_dates_count = int(df["data"].isna().sum())

    # 6. Cálculo da receita por linha
    df["quantidade"] = pd.to_numeric(df["quantidade"], errors="coerce").fillna(0).astype(int)
    df["preco_unitario"] = pd.to_numeric(df["preco_unitario"], errors="coerce").fillna(0.0)
    df["receita"] = (df["quantidade"] * df["preco_unitario"]).round(2)

    # 7. Persistência no padrão brasileiro (sep=';', decimal=',')
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, index=False, sep=";", decimal=",", encoding="utf-8")

    # 8. Relatório de qualidade de dados
    valid_dates = df["data"].dropna()
    date_min = valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None
    date_max = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None

    report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "duplicates_removed": duplicates_removed,
        "invalid_dates_count": invalid_dates_count,
        "status_values_standardized": status_values_standardized,
        "raw_status_variants": raw_status_variants,
        "clean_status_values": sorted(df["status"].unique().tolist()),
        "date_min": date_min,
        "date_max": date_max,
        "categories_count": int(df["categoria"].nunique()),
        "cities_count": int(df["cidade"].nunique()),
        "channels_count": int(df["canal"].nunique()),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return df, report


def load_clean_sales(path: Path = CLEAN_PATH) -> pd.DataFrame:
    """Lê o CSV limpo respeitando sep=';' e decimal=','."""
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8")
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    return df


def load_quality_report(path: Path = REPORT_PATH) -> dict[str, Any] | None:
    """Carrega o relatório de qualidade gerado pelo ETL, se existir."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    clean_df, quality_report = preprocess_sales()
    print("=== Resumo do ETL (Data Pilot) ===")
    print(f"Linhas brutas:            {quality_report['raw_rows']}")
    print(f"Linhas limpas:            {quality_report['clean_rows']}")
    print(f"Duplicados removidos:     {quality_report['duplicates_removed']}")
    print(f"Datas inválidas (NaT):    {quality_report['invalid_dates_count']}")
    print(f"Status padronizados:      {quality_report['status_values_standardized']}")
    print(f"Período válido:           {quality_report['date_min']} a {quality_report['date_max']}")
    print(f"Colunas finais ({len(clean_df.columns)}):     {', '.join(clean_df.columns)}")
    print(f"Arquivo salvo em:         {CLEAN_PATH}")
    print(f"Relatório salvo em:       {REPORT_PATH}")
