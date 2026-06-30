"""
Evaluate zero-shot, few-shot, and fine-tuned models on execution accuracy.

Execution accuracy = does the generated SQL, when run against the actual
database, return the same result set as the gold SQL? This is more meaningful
than exact string match, since SQL has many equivalent valid forms.

Usage:
    python scripts/evaluate.py --adapter_path ./outputs/final_adapter
"""

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "src"))

from model_utils import load_quantized_model, load_finetuned_for_inference
from inference import generate_sql

import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_query(db_path: str, query: str):
    """Execute SQL against a sqlite db and return the result set, or None on error."""
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(query)
        result = cur.fetchall()
        conn.close()
        return result
    except Exception:
        return None


def execution_accuracy(predictions: list, gold: list, db_dir: str) -> float:
    correct = 0
    for pred, gold_ex in zip(predictions, gold):
        db_path = f"{db_dir}/{gold_ex['db_id']}/{gold_ex['db_id']}.sqlite"
        pred_result = run_query(db_path, pred)
        gold_result = run_query(db_path, gold_ex["output"])
        if pred_result is not None and pred_result == gold_result:
            correct += 1
    return correct / len(gold) if gold else 0.0


def evaluate_method(model, tokenizer, test_examples: list, mode: str, db_dir: str) -> dict:
    predictions = []
    latencies = []

    for ex in test_examples:
        schema = ex["instruction"].split("### Question:")[0].replace("### Database Schema:\n", "").strip()
        question = ex["instruction"].split("### Question:")[1].split("### SQL Query:")[0].strip()

        start = time.time()
        sql = generate_sql(model, tokenizer, schema, question, mode=mode)
        latencies.append(time.time() - start)
        predictions.append(sql)

    acc = execution_accuracy(predictions, test_examples, db_dir)
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    return {"execution_accuracy": acc, "avg_latency_sec": avg_latency, "predictions": predictions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/qlora_config.yaml")
    parser.add_argument("--adapter_path", type=str, default="./outputs/final_adapter")
    parser.add_argument("--db_dir", type=str, default="./data/spider_databases")
    parser.add_argument("--test_file", type=str, default="data/processed/test.jsonl")
    args = parser.parse_args()

    cfg = load_config(args.config)
    test_examples = [json.loads(l) for l in open(args.test_file)]

    results = {}

    print("Loading base model for zero-shot / few-shot eval...")
    base_model, tokenizer = load_quantized_model(cfg["model"]["base_model"], cfg["quantization"])

    print("Evaluating zero-shot...")
    results["zero_shot"] = evaluate_method(base_model, tokenizer, test_examples, "zero_shot", args.db_dir)

    print("Evaluating few-shot...")
    results["few_shot"] = evaluate_method(base_model, tokenizer, test_examples, "few_shot", args.db_dir)

    del base_model

    print("Loading fine-tuned model...")
    ft_model, ft_tokenizer = load_finetuned_for_inference(
        cfg["model"]["base_model"], args.adapter_path, cfg["quantization"]
    )

    print("Evaluating fine-tuned...")
    results["fine_tuned"] = evaluate_method(ft_model, ft_tokenizer, test_examples, "zero_shot", args.db_dir)

    print("\n=== Results ===")
    for method, r in results.items():
        print(f"{method}: exec_acc={r['execution_accuracy']:.3f}, avg_latency={r['avg_latency_sec']:.2f}s")

    out_path = Path("results/comparison_table.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {k: {"execution_accuracy": v["execution_accuracy"], "avg_latency_sec": v["avg_latency_sec"]} for k, v in results.items()},
            f,
            indent=2,
        )
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
