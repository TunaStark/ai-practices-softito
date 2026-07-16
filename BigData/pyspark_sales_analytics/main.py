"""PySpark + Spark SQL e-commerce analytics — the full checklist in one story.

Pipeline (in order):
    1. Build a local SparkSession.
    2. Read raw CSVs with an EXPLICIT schema.
    3. DataFrame API: clean, derive `revenue`, aggregate.
    4. Spark SQL: temp views + 3 business questions using JOIN + window functions.
    5. .explain() a query and read the physical plan.
    6. Write Parquet partitioned by country, then read one partition back (pruning).
    7. Print every result with .show(truncate=False).

Run:  python main.py
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

import data_generator
import winutils_setup

# --------------------------------------------------------------------------- #
# Constants.
# --------------------------------------------------------------------------- #
# WHY set shuffle.partitions small: the default is 200, which is right for a real
# cluster but wildly wasteful on one laptop — 200 tiny tasks add scheduler overhead
# and spam the disk with tiny shuffle files. 8 roughly matches local core count.
SHUFFLE_PARTITIONS: int = 8

SCRIPT_DIR: Path = Path(__file__).resolve().parent
RAW_DIR: Path = SCRIPT_DIR / "data" / "raw"
PROCESSED_DIR: Path = SCRIPT_DIR / "data" / "processed"

# WHY an explicit schema instead of inferSchema:
#   - inferSchema triggers an extra full read of the data just to guess types —
#     doubling I/O on big datasets.
#   - Inference can guess wrong (e.g. a leading-zero id becomes an int) and silently
#     corrupt data.
#   - An explicit schema is self-documenting and fails loudly if the CSV drifts.
ORDERS_SCHEMA: StructType = StructType(
    [
        StructField("order_id", IntegerType(), nullable=False),
        StructField("customer_id", IntegerType(), nullable=False),
        StructField("product_id", IntegerType(), nullable=False),
        StructField("quantity", IntegerType(), nullable=True),
        StructField("unit_price", DoubleType(), nullable=True),
        StructField("order_ts", TimestampType(), nullable=True),
        StructField("country", StringType(), nullable=True),
    ]
)

PRODUCTS_SCHEMA: StructType = StructType(
    [
        StructField("product_id", IntegerType(), nullable=False),
        StructField("category", StringType(), nullable=True),
        StructField("brand", StringType(), nullable=True),
        StructField("product_name", StringType(), nullable=True),
    ]
)


# --------------------------------------------------------------------------- #
# 1. SparkSession.
# --------------------------------------------------------------------------- #
def build_spark() -> SparkSession:
    """Create a local-mode SparkSession tuned for a single laptop."""
    spark = (
        SparkSession.builder.appName("pyspark_sales_analytics")
        # local[*] = one JVM, as many worker threads as CPU cores. No cluster needed.
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", SHUFFLE_PARTITIONS)
        # Trim Spark's own logging noise so our prints stand out.
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    print(f"[main] Spark {spark.version} session ready (master={spark.sparkContext.master}).")
    return spark


# --------------------------------------------------------------------------- #
# 2. Read.
# --------------------------------------------------------------------------- #
def read_orders(spark: SparkSession) -> DataFrame:
    """Read all orders CSV chunks with the explicit schema."""
    df = (
        spark.read.option("header", "true")
        .schema(ORDERS_SCHEMA)
        .csv(str(RAW_DIR / "orders_part_*.csv"))
    )
    print(f"[main] Loaded orders with {len(df.columns)} columns.")
    return df


def read_products(spark: SparkSession) -> DataFrame:
    """Read the products dimension table with the explicit schema."""
    return (
        spark.read.option("header", "true")
        .schema(PRODUCTS_SCHEMA)
        .csv(str(RAW_DIR / "products.csv"))
    )


# --------------------------------------------------------------------------- #
# 3. DataFrame API: clean + derive + aggregate.
# --------------------------------------------------------------------------- #
def clean_and_enrich(orders: DataFrame) -> DataFrame:
    """Drop bad rows and add the derived `revenue` column.

    Bad rows = null keys or non-positive quantity/price (the generator injects some).
    revenue = quantity * unit_price is the core measure every question below builds on.
    """
    cleaned = (
        orders.dropna(subset=["order_id", "quantity", "unit_price", "order_ts", "country"])
        .filter((F.col("quantity") > 0) & (F.col("unit_price") > 0))
        .withColumn("revenue", F.round(F.col("quantity") * F.col("unit_price"), 2))
        # Derive month bucket once here; reused by SQL month-over-month growth.
        .withColumn("order_month", F.date_format("order_ts", "yyyy-MM"))
    )
    return cleaned


def revenue_per_country(orders: DataFrame) -> DataFrame:
    """Total revenue and order count per country (DataFrame API groupBy/agg)."""
    return (
        orders.groupBy("country")
        .agg(
            F.round(F.sum("revenue"), 2).alias("total_revenue"),
            F.count("*").alias("n_orders"),
        )
        .orderBy(F.desc("total_revenue"))
    )


def monthly_revenue_trend(orders: DataFrame) -> DataFrame:
    """Total revenue per month across all countries (DataFrame API)."""
    return (
        orders.groupBy("order_month")
        .agg(F.round(F.sum("revenue"), 2).alias("total_revenue"))
        .orderBy("order_month")
    )


# --------------------------------------------------------------------------- #
# 4. Spark SQL: temp views + 3 business questions.
# --------------------------------------------------------------------------- #
def register_views(orders: DataFrame, products: DataFrame) -> None:
    """Expose DataFrames to Spark SQL as temp views (session-scoped, in-memory)."""
    orders.createOrReplaceTempView("orders")
    products.createOrReplaceTempView("products")


def q_top_products(spark: SparkSession) -> DataFrame:
    """Q1: top-10 products by revenue, joined to the products dimension for names."""
    return spark.sql(
        """
        SELECT  p.product_id,
                p.product_name,
                p.category,
                p.brand,
                ROUND(SUM(o.revenue), 2) AS total_revenue
        FROM        orders   o
        JOIN        products p ON o.product_id = p.product_id
        GROUP BY    p.product_id, p.product_name, p.category, p.brand
        ORDER BY    total_revenue DESC
        LIMIT 10
        """
    )


def q_month_over_month_growth(spark: SparkSession) -> DataFrame:
    """Q2: month-over-month revenue growth % per country using the LAG window function.

    LAG(prev_month_revenue) pulls the previous month's value into the current row so
    we can compute growth without a self-join. PARTITION BY country keeps each
    country's series independent; ORDER BY month defines "previous".
    """
    return spark.sql(
        """
        WITH monthly AS (
            SELECT  country,
                    order_month,
                    SUM(revenue) AS revenue
            FROM     orders
            GROUP BY country, order_month
        )
        SELECT  country,
                order_month,
                ROUND(revenue, 2) AS revenue,
                ROUND(
                    LAG(revenue) OVER (PARTITION BY country ORDER BY order_month), 2
                ) AS prev_month_revenue,
                ROUND(
                    100.0 * (revenue - LAG(revenue) OVER (PARTITION BY country ORDER BY order_month))
                    / LAG(revenue) OVER (PARTITION BY country ORDER BY order_month),
                    2
                ) AS mom_growth_pct
        FROM     monthly
        ORDER BY country, order_month
        """
    )


def q_top_categories_per_country(spark: SparkSession) -> DataFrame:
    """Q3: top-3 categories per country by revenue using ROW_NUMBER window function.

    ROW_NUMBER assigns a rank within each country partition (highest revenue = 1);
    the outer filter rn <= 3 gives a classic "top-N per group" result that plain
    GROUP BY cannot express.
    """
    return spark.sql(
        """
        WITH cat_rev AS (
            SELECT  o.country,
                    p.category,
                    SUM(o.revenue) AS revenue
            FROM        orders   o
            JOIN        products p ON o.product_id = p.product_id
            GROUP BY    o.country, p.category
        ),
        ranked AS (
            SELECT  country,
                    category,
                    ROUND(revenue, 2) AS revenue,
                    ROW_NUMBER() OVER (PARTITION BY country ORDER BY revenue DESC) AS rn
            FROM     cat_rev
        )
        SELECT   country, category, revenue, rn AS rank
        FROM     ranked
        WHERE    rn <= 3
        ORDER BY country, rank
        """
    )


# --------------------------------------------------------------------------- #
# 5. explain().
# --------------------------------------------------------------------------- #
def explain_query(df: DataFrame) -> None:
    """Print the physical plan and a guide to reading it.

    HOW TO READ THE PLAN (bottom-up = execution order):
      * `FileScan csv ... PushedFilters: [...]` — predicate pushdown: filters are
        applied at the data source so fewer rows ever enter Spark.
      * `Exchange hashpartitioning(...)` — a SHUFFLE: data moves across partitions
        (expensive network/disk step). Every groupBy/join/window usually costs one.
      * `HashAggregate` appears twice around an Exchange — partial aggregation before
        the shuffle, final aggregation after. This is Spark minimising shuffled data.
      * `*(n)` markers = whole-stage codegen: fused operators compiled to one function.
    """
    print("\n[main] ---- explain() for revenue_per_country ----")
    df.explain(mode="formatted")


# --------------------------------------------------------------------------- #
# 6. Parquet write + partition-pruning read.
# --------------------------------------------------------------------------- #
def write_partitioned_parquet(country_revenue: DataFrame) -> None:
    """Write results as Parquet partitioned by country.

    Partitioning writes one sub-directory per country (country=US/, country=GB/, ...).
    Reads that filter on country can then skip whole directories — "partition pruning".
    """
    out = PROCESSED_DIR / "revenue_by_country"
    (
        country_revenue.write.mode("overwrite")
        .partitionBy("country")
        .parquet(str(out))
    )
    print(f"[main] Wrote partitioned Parquet -> {out}")


def read_one_partition(spark: SparkSession) -> DataFrame:
    """Read a single country partition back to prove pruning works.

    The `.filter(country == 'US')` lets Spark read only the country=US directory;
    check the plan's `PartitionFilters: [..., (country = US)]` to confirm the filter is
    applied at the directory level (pruning) rather than by scanning every partition.
    """
    out = PROCESSED_DIR / "revenue_by_country"
    df = spark.read.parquet(str(out)).filter(F.col("country") == "US")
    print("\n[main] ---- explain() for single-partition read (expect PartitionFilters: country = US) ----")
    df.explain(mode="formatted")
    return df


# --------------------------------------------------------------------------- #
# Orchestration.
# --------------------------------------------------------------------------- #
def main() -> None:
    print("[main] === Stage 0: ensure data exists ===")
    data_generator.generate()

    # On Windows, make sure Hadoop's native binaries are present before the JVM starts.
    winutils_setup.ensure_hadoop_native()

    spark = build_spark()
    try:
        print("\n[main] === Stage 1-2: read raw data with explicit schemas ===")
        orders_raw = read_orders(spark)
        products = read_products(spark)

        print("\n[main] === Stage 3: DataFrame API clean + derive + aggregate ===")
        orders = clean_and_enrich(orders_raw).cache()  # cache: reused by many queries
        n_clean = orders.count()  # materialises the cache once
        print(f"[main] Clean orders: {n_clean:,} rows")

        country_rev = revenue_per_country(orders)
        print("\n[main] Revenue per country:")
        country_rev.show(truncate=False)

        print("[main] Monthly revenue trend (first 12 months):")
        monthly_revenue_trend(orders).show(12, truncate=False)

        print("\n[main] === Stage 4: Spark SQL business questions ===")
        register_views(orders, products)

        print("[main] Q1 - Top 10 products by revenue:")
        q_top_products(spark).show(truncate=False)

        print("[main] Q2 - Month-over-month growth per country (sample):")
        q_month_over_month_growth(spark).show(15, truncate=False)

        print("[main] Q3 - Top 3 categories per country:")
        q_top_categories_per_country(spark).show(30, truncate=False)

        print("\n[main] === Stage 5: query plan ===")
        explain_query(country_rev)

        print("\n[main] === Stage 6: Parquet partitioned write + pruning read ===")
        write_partitioned_parquet(country_rev)
        us_partition = read_one_partition(spark)
        print("[main] US partition read back:")
        us_partition.show(truncate=False)

        print("\n[main] Done. Results in", PROCESSED_DIR)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
