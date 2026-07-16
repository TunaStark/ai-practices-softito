# PySpark + Spark SQL — E-commerce Sales Analytics

## What this demonstrates

A complete, end-to-end **PySpark** story on a laptop, hitting the whole big-data checklist:

- `SparkSession` setup in `local[*]` mode with laptop-friendly tuning.
- Reading CSV with an **explicit `StructType` schema** (not `inferSchema`).
- **DataFrame API**: cleaning, type-safe derived columns, `groupBy`/`agg`.
- **Spark SQL**: temp views, `JOIN`s, and window functions (`LAG`, `ROW_NUMBER`).
- **`.explain()`** on a query plan, with comments on how to read it.
- **Partitioned Parquet** output + reading one partition back to prove partition pruning.

The dataset (~2,000,000 orders + a products dimension) is **generated synthetically**,
so the example runs fully offline and reproducibly.

## The theory (short version)

Spark is a distributed engine that splits a dataset into **partitions** and runs
operations on them in parallel across worker threads/machines. The **DataFrame API** and
**Spark SQL** are two front-ends to the *same* engine: both compile down through the
**Catalyst optimizer** into an optimized physical plan, so choosing one over the other is
a matter of taste, not performance. Transformations (`filter`, `groupBy`, `join`) are
**lazy** — they only build a plan; nothing runs until an **action** (`show`, `count`,
`write`) forces execution. Wide transformations such as group-bys, joins, and window
functions require a **shuffle**: data is repartitioned across the network/disk by key,
which is the single most expensive thing Spark does, so minimizing shuffles is the core of
tuning. An **explicit schema** avoids a wasteful extra inference pass and prevents silent
type mistakes. **Window functions** (`LAG`, `ROW_NUMBER`, `RANK`) compute values across a
set of rows *related to the current row* — perfect for month-over-month growth and
top-N-per-group questions that plain `GROUP BY` cannot express. Writing **partitioned
Parquet** stores columnar data in per-key directories, letting later queries **prune**
whole partitions they don't need. Reading `.explain()` output bottom-up reveals these
mechanics: `FileScan ... PushedFilters` (predicate pushdown), `Exchange` (a shuffle), and
`HashAggregate` pairs (partial + final aggregation around a shuffle).

## Install & run

Requires Python 3.11+ and a JDK (Java 8/11/17) on `PATH` — Spark runs on the JVM.

```bash
cd BigData/pyspark_sales_analytics
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python main.py
```

First run generates the dataset (a few minutes, ~2M CSV rows), then runs the Spark job.
Subsequent runs skip generation (cache check on `data/raw/`).

> **Note:** This example uses **no GPU** — Spark is a CPU/JVM engine. The RTX 4070 Ti
> Super is irrelevant here; runtime is bound by CPU cores and disk.

### Windows / Hadoop note

`pip install pyspark` is enough to run **locally** — no separate Spark or Hadoop install.
But on Windows, Hadoop's filesystem layer needs the native binaries `winutils.exe` +
`hadoop.dll` **even to read local files** (without them Spark throws
`UnsatisfiedLinkError: NativeIO$Windows.access0` on the first CSV read).

`winutils_setup.py` handles this **automatically**: on the first run it downloads the
binaries matching PySpark's bundled Hadoop (3.3.x) into a local `.hadoop/bin/` and sets
`HADOOP_HOME` before Spark starts (cached, skipped on later runs). No system changes.

If the auto-download is blocked (offline / firewall), do it manually:

1. Download `winutils.exe` + `hadoop.dll` for hadoop-3.3.x from
   https://github.com/cdarlint/winutils.
2. Put them in `BigData/pyspark_sales_analytics/.hadoop/bin/` (or any `C:\hadoop\bin`).
3. If you used a different folder, set `HADOOP_HOME` to it and add its `bin` to `PATH`.

## Expected output

Console shows each stage: session banner, clean row count (~1.99M after dropping the
injected bad rows), and `.show()` tables for:

- Revenue + order count per country.
- Monthly revenue trend.
- **Q1** top-10 products by revenue (joined to names).
- **Q2** month-over-month growth % per country (`LAG`).
- **Q3** top-3 categories per country (`ROW_NUMBER`).
- Two `.explain()` plans (aggregation shuffle; single-partition pruning read).

Parquet results land in `data/processed/revenue_by_country/country=XX/`.

## What I learned

- DataFrame API and Spark SQL are interchangeable front-ends to Catalyst — I picked
  whichever read more clearly per query.
- Explicit schemas aren't just style: they skip an entire inference read of the data.
- Reading `.explain()` demystified performance — every `Exchange` is a shuffle to justify,
  and partial+final `HashAggregate` around it is Spark shrinking what crosses the network.
- Window functions (`LAG`, `ROW_NUMBER`) express "growth vs previous row" and
  "top-N per group" that `GROUP BY` alone can't.
- Partitioning by `country` turns a filter into a directory skip — visible as
  `PartitionCount: 1` in the plan.
```
