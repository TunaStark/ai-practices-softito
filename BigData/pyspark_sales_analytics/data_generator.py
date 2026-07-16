"""Synthetic e-commerce data generator for the PySpark analytics example.

WHY synthetic data?
    Downloading a multi-GB public dataset is slow, flaky, and on Windows often runs
    into Hadoop/winutils pain. Generating data locally keeps the example fully
    offline, reproducible (fixed seeds), and lets us dial the row count so the whole
    job finishes in a few minutes.

The generator writes:
    data/raw/orders_part_XX.csv   -> the fact table (~2,000,000 rows total, chunked)
    data/raw/products.csv         -> a small products dimension table

Chunking the fact table into several CSV files also mirrors real "big data" layouts,
where a logical dataset is many physical files that Spark reads in parallel.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from faker import Faker

# --------------------------------------------------------------------------- #
# Constants (tune these to change dataset size / runtime).
# --------------------------------------------------------------------------- #
SEED: int = 42
TOTAL_ORDERS: int = 2_000_000          # CPU-fallback: drop to 200_000 for a quick smoke test
ROWS_PER_CHUNK: int = 250_000          # -> 8 CSV chunks at 2M rows
N_PRODUCTS: int = 500
N_CUSTOMERS: int = 100_000

COUNTRIES: list[str] = ["US", "GB", "DE", "FR", "TR", "IN", "BR", "JP"]
CATEGORIES: list[str] = ["Electronics", "Books", "Home", "Toys", "Sports", "Beauty"]
BRANDS: list[str] = ["Acme", "Globex", "Umbrella", "Initech", "Hooli", "Stark"]

# Order timestamps are spread across this 2-year window.
START_DATE: datetime = datetime(2023, 1, 1)
END_DATE: datetime = datetime(2024, 12, 31)
_DATE_RANGE_SECONDS: int = int((END_DATE - START_DATE).total_seconds())

# Paths are always relative to THIS file, never hardcoded absolute paths.
SCRIPT_DIR: Path = Path(__file__).resolve().parent
RAW_DIR: Path = SCRIPT_DIR / "data" / "raw"


def _seed_everything() -> None:
    """Seed every RNG so the dataset is byte-for-byte reproducible."""
    random.seed(SEED)
    np.random.seed(SEED)
    Faker.seed(SEED)


def _write_products(fake: Faker) -> Path:
    """Write the small products dimension table (product_id, category, brand, name)."""
    path = RAW_DIR / "products.csv"
    lines = ["product_id,category,brand,product_name"]
    for pid in range(1, N_PRODUCTS + 1):
        category = random.choice(CATEGORIES)
        brand = random.choice(BRANDS)
        # Sanitize the fake product name so it never breaks our naive CSV writing.
        name = fake.word().capitalize().replace(",", "")
        lines.append(f"{pid},{category},{brand},{name}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_orders_chunk(chunk_idx: int, n_rows: int) -> Path:
    """Write one CSV chunk of the orders fact table using vectorised numpy draws.

    We generate columns as numpy arrays (fast) instead of row-by-row Python loops,
    then join them into CSV text. This keeps 2M rows generating in seconds.
    """
    rng = np.random.default_rng(SEED + chunk_idx)  # per-chunk stream, still deterministic

    start_id = chunk_idx * ROWS_PER_CHUNK + 1
    order_ids = np.arange(start_id, start_id + n_rows)
    customer_ids = rng.integers(1, N_CUSTOMERS + 1, size=n_rows)
    product_ids = rng.integers(1, N_PRODUCTS + 1, size=n_rows)
    quantities = rng.integers(1, 6, size=n_rows)                       # 1..5 items
    unit_prices = np.round(rng.uniform(2.0, 500.0, size=n_rows), 2)    # $2..$500
    offsets = rng.integers(0, _DATE_RANGE_SECONDS, size=n_rows)
    country_idx = rng.integers(0, len(COUNTRIES), size=n_rows)

    # Inject a few "bad" rows so main.py has something real to clean:
    # ~0.5% get a non-positive quantity that the Spark job must drop.
    bad_mask = rng.random(n_rows) < 0.005
    quantities[bad_mask] = 0

    header = "order_id,customer_id,product_id,quantity,unit_price,order_ts,country"
    rows = [header]
    countries_arr = np.array(COUNTRIES)
    country_col = countries_arr[country_idx]
    for i in range(n_rows):
        ts = (START_DATE + timedelta(seconds=int(offsets[i]))).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(
            f"{order_ids[i]},{customer_ids[i]},{product_ids[i]},"
            f"{quantities[i]},{unit_prices[i]},{ts},{country_col[i]}"
        )

    path = RAW_DIR / f"orders_part_{chunk_idx:02d}.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def data_exists() -> bool:
    """Cache check: True if products + at least one orders chunk already exist."""
    products = RAW_DIR / "products.csv"
    chunks = list(RAW_DIR.glob("orders_part_*.csv"))
    return products.exists() and len(chunks) > 0


def generate() -> None:
    """Generate the full dataset, skipping work if it is already present."""
    if data_exists():
        print(f"[data_generator] Data already present in {RAW_DIR} - skipping generation.")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _seed_everything()
    fake = Faker()

    print(f"[data_generator] Writing products dimension ({N_PRODUCTS} products)...")
    p = _write_products(fake)
    print(f"[data_generator]   -> {p.name}")

    n_chunks = (TOTAL_ORDERS + ROWS_PER_CHUNK - 1) // ROWS_PER_CHUNK
    print(f"[data_generator] Writing {TOTAL_ORDERS:,} orders in {n_chunks} chunks...")
    written = 0
    for chunk_idx in range(n_chunks):
        n_rows = min(ROWS_PER_CHUNK, TOTAL_ORDERS - written)
        path = _write_orders_chunk(chunk_idx, n_rows)
        written += n_rows
        print(f"[data_generator]   -> {path.name} ({n_rows:,} rows, {written:,}/{TOTAL_ORDERS:,})")

    print("[data_generator] Done.")


if __name__ == "__main__":
    generate()
