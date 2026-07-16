"""Measured prompt-engineering comparison.

Runs every technique x both tasks against a local LLM (Ollama), scores accuracy,
records mean latency, prints a results matrix, and saves a grouped bar chart.

Run:  python main.py
"""

from __future__ import annotations

import random
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: save PNGs, never pop a window
import matplotlib.pyplot as plt
import pandas as pd

import techniques as T
from eval_data import MATH, SENTIMENT
from llm import chat, ensure_server

# --- Constants (tune here) --------------------------------------------------
SEED = 42
TEMPERATURE = 0.0  # deterministic-ish so we measure the prompt, not sampling
OUTPUT_DIR = Path(__file__).parent / "outputs"

# Tasks: name -> (dataset, task_kind, gold_key)
TASKS = {
    "sentiment": (SENTIMENT, "sentiment", "label"),
    "math": (MATH, "math", "answer"),
}

random.seed(SEED)


def run_technique(name: str, dataset: list[dict], task: str, gold_key: str) -> tuple[float, float]:
    """Run one technique over one dataset. Return (accuracy, mean_latency_s)."""
    builder = T.TECHNIQUES[name]
    correct = 0
    latencies: list[float] = []

    for item in dataset:
        messages = builder(item["text"], task)
        raw, latency = chat(messages, temperature=TEMPERATURE)
        latencies.append(latency)

        # Each technique parses its own output shape.
        if name == "chain_of_thought":
            pred = T.parse_cot(raw, task)
        elif name == "structured_json":
            pred = T.parse_json(raw, task)
            if pred is None:  # self-healing: retry once with the error noted
                retry = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "That was not valid JSON. Reply with ONLY the JSON object."},
                ]
                raw, extra = chat(retry, temperature=TEMPERATURE)
                latencies[-1] += extra
                pred = T.parse_json(raw, task) or ""
        else:
            pred = T.parse_plain(raw, task)

        if str(pred).strip().lower() == str(item[gold_key]).strip().lower():
            correct += 1

    return correct / len(dataset), statistics.mean(latencies)


def main() -> None:
    ensure_server()
    OUTPUT_DIR.mkdir(exist_ok=True)

    acc_matrix: dict[str, dict[str, float]] = {}  # technique -> task -> accuracy
    lat_matrix: dict[str, list[float]] = {}       # technique -> [latencies]

    print("=" * 62)
    print("PROMPT-ENGINEERING COMPARISON  (model via local Ollama)")
    print("=" * 62)

    for tech_name in T.TECHNIQUES:
        acc_matrix[tech_name] = {}
        lat_matrix[tech_name] = []
        for task_name, (dataset, task_kind, gold_key) in TASKS.items():
            print(f"\n[running] {tech_name:<16} on {task_name:<10} "
                  f"({len(dataset)} items)...")
            acc, lat = run_technique(tech_name, dataset, task_kind, gold_key)
            acc_matrix[tech_name][task_name] = acc
            lat_matrix[tech_name].append(lat)
            print(f"          accuracy={acc:6.1%}   mean latency={lat:5.2f}s")

    # --- Results matrix (techniques as rows, tasks as columns) --------------
    df = pd.DataFrame(acc_matrix).T  # rows=techniques, cols=tasks
    df["mean_latency_s"] = [round(statistics.mean(v), 2) for v in lat_matrix.values()]
    df_pct = df.copy()
    for col in TASKS:
        df_pct[col] = (df_pct[col] * 100).round(1)

    print("\n" + "=" * 62)
    print("RESULTS MATRIX  (accuracy %, mean latency seconds)")
    print("=" * 62)
    print(df_pct.to_string())

    # --- Grouped bar chart --------------------------------------------------
    _save_chart(df, OUTPUT_DIR / "results.png")
    print(f"\nSaved chart -> {OUTPUT_DIR / 'results.png'}")


def _save_chart(df: pd.DataFrame, path: Path) -> None:
    techs = list(df.index)
    x = range(len(techs))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.bar([i - width / 2 for i in x], df["sentiment"] * 100, width,
            label="sentiment acc %", color="#4C72B0")
    ax1.bar([i + width / 2 for i in x], df["math"] * 100, width,
            label="math acc %", color="#55A868")
    ax1.set_ylabel("accuracy (%)")
    ax1.set_ylim(0, 100)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(techs, rotation=20, ha="right")

    # Overlay latency as a line on a second axis (the honest trade-off).
    ax2 = ax1.twinx()
    ax2.plot(list(x), df["mean_latency_s"], "o--", color="#C44E52",
             label="mean latency (s)")
    ax2.set_ylabel("mean latency per item (s)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.set_title("Prompt techniques: accuracy vs. latency")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
