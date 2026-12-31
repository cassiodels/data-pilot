"""Gerador determinístico do dataset sintético de vendas do Data Pilot."""

from __future__ import annotations

import calendar
import csv
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DEFAULT_OUTPUT_PATH = Path("data/sales.csv")
DEFAULT_SEED = 42
DEFAULT_N_ORDERS = 1800
DEFAULT_YEAR = 2025
DEFAULT_INVALID_DATES = 24
DEFAULT_DUPLICATES = 35
DEFAULT_N_CLIENTS = 320

CSV_COLUMNS = [
    "pedido_id",
    "data",
    "produto",
    "categoria",
    "cliente_id",
    "cidade",
    "canal",
    "quantidade",
    "preco_unitario",
    "status",
]


@dataclass(frozen=True)
class ProductSpec:
    name: str
    category: str
    min_price: float
    max_price: float


CATALOG: tuple[ProductSpec, ...] = (
    # Eletrônicos
    ProductSpec('Monitor Ultrawide 29"', "Eletrônicos", 1199.90, 1599.90),
    ProductSpec('Tablet 10.4" Wi-Fi', "Eletrônicos", 1099.00, 1499.00),
    ProductSpec("Headset Wireless Pro", "Eletrônicos", 349.90, 529.90),
    ProductSpec("SSD NVMe 1TB", "Eletrônicos", 379.90, 549.90),
    ProductSpec("Caixa de Som Bluetooth", "Eletrônicos", 189.90, 329.90),
    # Casa Inteligente
    ProductSpec("Luminária Smart Wi-Fi", "Casa Inteligente", 129.90, 229.90),
    ProductSpec("Tomada Inteligente", "Casa Inteligente", 69.90, 119.90),
    ProductSpec("Fechadura Digital Biométrica", "Casa Inteligente", 549.90, 899.90),
    ProductSpec("Câmera Interna Full HD", "Casa Inteligente", 189.90, 299.90),
    ProductSpec("Assistente de Voz Mini", "Casa Inteligente", 249.90, 379.90),
    # Acessórios
    ProductSpec("Teclado Mecânico Compacto", "Acessórios", 249.90, 419.90),
    ProductSpec("Mouse Ergonômico sem Fio", "Acessórios", 119.90, 219.90),
    ProductSpec("Webcam Full HD 1080p", "Acessórios", 169.90, 279.90),
    ProductSpec("Hub USB-C 7 em 1", "Acessórios", 149.90, 249.90),
    ProductSpec("Carregador GaN 65W", "Acessórios", 139.90, 219.90),
    # Móveis
    ProductSpec("Cadeira Ergonômica Mesh", "Móveis", 799.90, 1399.90),
    ProductSpec("Mesa para Home Office 140cm", "Móveis", 599.90, 999.90),
    ProductSpec("Estante Modular 4 Prateleiras", "Móveis", 349.90, 589.90),
    ProductSpec("Suporte Articulado para Monitor", "Móveis", 179.90, 299.90),
    # Utilidades
    ProductSpec("Mochila Urban Impermeável", "Utilidades", 169.90, 279.90),
    ProductSpec("Suporte para Notebook Alumínio", "Utilidades", 89.90, 159.90),
    ProductSpec("Garrafa Térmica Inox 750ml", "Utilidades", 79.90, 139.90),
    ProductSpec("Organizador de Cabos Mesa", "Utilidades", 49.90, 99.90),
    ProductSpec("Kit Limpeza Eletrônicos", "Utilidades", 39.90, 74.90),
)

# Pesos de categoria para gerar mix realista
CATEGORY_WEIGHTS: dict[str, float] = {
    "Eletrônicos": 0.24,
    "Casa Inteligente": 0.19,
    "Acessórios": 0.22,
    "Móveis": 0.14,
    "Utilidades": 0.21,
}

# 10 cidades brasileiras com pesos distintos para rankings claros no Top 5
CITIES: tuple[str, ...] = (
    "São Paulo",
    "Rio de Janeiro",
    "Belo Horizonte",
    "Curitiba",
    "Brasília",
    "Salvador",
    "Porto Alegre",
    "Recife",
    "Fortaleza",
    "Campinas",
)
CITY_WEIGHTS: tuple[float, ...] = (
    0.26,
    0.15,
    0.12,
    0.10,
    0.09,
    0.07,
    0.07,
    0.05,
    0.05,
    0.04,
)

# 4 canais fiéis às aulas
CHANNELS: tuple[str, ...] = ("site", "marketplace", "aplicativo", "loja física")
CHANNEL_WEIGHTS: tuple[float, ...] = (0.34, 0.29, 0.23, 0.14)

# Sazonalidade mensal (2025): vale em fevereiro, picos em novembro e dezembro
MONTH_WEIGHTS: tuple[float, ...] = (
    0.068,  # jan
    0.055,  # fev
    0.072,  # mar
    0.074,  # abr
    0.080,  # mai
    0.078,  # jun
    0.081,  # jul
    0.083,  # ago
    0.082,  # set
    0.088,  # out
    0.122,  # nov (Black Friday)
    0.117,  # dez (Natal)
)

COMPLETED_VARIANTS: tuple[str, ...] = ("CONCLUIDO", "Concluido", "concluido", " Concluido ")
CANCELED_VARIANTS: tuple[str, ...] = ("cancelado", "Cancelado", "CANCELADO", " cancelado ")


def _pick_product(rng: random.Random) -> ProductSpec:
    categories = list(CATEGORY_WEIGHTS.keys())
    weights = list(CATEGORY_WEIGHTS.values())
    chosen_category = rng.choices(categories, weights=weights, k=1)[0]
    category_products = [item for item in CATALOG if item.category == chosen_category]
    return rng.choice(category_products)


def _pick_date(rng: random.Random, year: int) -> str:
    months = list(range(1, 13))
    month = rng.choices(months, weights=MONTH_WEIGHTS, k=1)[0]
    max_day = calendar.monthrange(year, month)[1]
    day = rng.randint(1, max_day)
    return date(year, month, day).isoformat()


def _pick_quantity(rng: random.Random, category: str) -> int:
    if category == "Móveis":
        return rng.choices([1, 2, 3], weights=[0.65, 0.28, 0.07], k=1)[0]
    if category == "Eletrônicos":
        return rng.choices([1, 2, 3, 4], weights=[0.52, 0.30, 0.13, 0.05], k=1)[0]
    return rng.choices([1, 2, 3, 4, 5], weights=[0.30, 0.28, 0.20, 0.13, 0.09], k=1)[0]


def generate_sales_csv(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    seed: int = DEFAULT_SEED,
    n_orders: int = DEFAULT_N_ORDERS,
    invalid_dates: int = DEFAULT_INVALID_DATES,
    duplicates: int = DEFAULT_DUPLICATES,
    n_clients: int = DEFAULT_N_CLIENTS,
    year: int = DEFAULT_YEAR,
) -> Path:
    """Gera o arquivo data/sales.csv no schema exato de 10 colunas das aulas.

    Inclui sujeiras controladas (datas inválidas, duplicados exatos e status sem
    padronização) para demonstrar o pipeline de ETL do Data Pilot.
    """
    rng = random.Random(seed)
    client_ids = [f"CLI-{idx:03d}" for idx in range(1, n_clients + 1)]
    # Clientes mais ativos no início da lista para simular recorrência realista
    client_weights = [1.0 / ((idx + 12) ** 0.55) for idx in range(n_clients)]

    rows: list[dict[str, str | int | float]] = []
    for order_idx in range(1, n_orders + 1):
        product = _pick_product(rng)
        price = round(rng.uniform(product.min_price, product.max_price), 2)
        # Variação realista no final de preço (.90 / .99 / valor cheio ocasional)
        cents_choice = rng.choice([0.00, 0.90, 0.99])
        if price >= 50:
            price = round(int(price) + cents_choice, 2)

        is_canceled = rng.random() < 0.18
        status = rng.choice(CANCELED_VARIANTS if is_canceled else COMPLETED_VARIANTS)

        rows.append(
            {
                "pedido_id": f"PED-{order_idx:04d}",
                "data": _pick_date(rng, year),
                "produto": product.name,
                "categoria": product.category,
                "cliente_id": rng.choices(client_ids, weights=client_weights, k=1)[0],
                "cidade": rng.choices(CITIES, weights=CITY_WEIGHTS, k=1)[0],
                "canal": rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS, k=1)[0],
                "quantidade": _pick_quantity(rng, product.category),
                "preco_unitario": f"{price:.2f}",
                "status": status,
            }
        )

    # Injeta datas inválidas de forma determinística
    invalid_count = min(invalid_dates, len(rows))
    for idx in rng.sample(range(len(rows)), k=invalid_count):
        rows[idx]["data"] = "data-invalida"

    # Anexa duplicados exatos no final para o ETL remover
    dup_count = min(duplicates, len(rows))
    for idx in rng.sample(range(len(rows)), k=dup_count):
        rows.append(dict(rows[idx]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, delimiter=",")
        writer.writeheader()
        writer.writerows(rows)

    return output_path


if __name__ == "__main__":
    path = generate_sales_csv()
    print(f"Dataset sintético gerado com sucesso em: {path}")
