"""
Download and format the Spider text-to-SQL dataset into an instruction-tuning format.

Output format (per example):
{
  "instruction": "<schema> + <question>",
  "output": "<gold SQL query>"
}

Saved as JSONL files in data/processed/{train,val,test}.jsonl
"""

import json
import os
import random
from pathlib import Path

from datasets import load_dataset

OUTPUT_DIR = Path(__file__).parent / "processed"
random.seed(42)

PROMPT_TEMPLATE = """### Database Schema:
{schema}

### Question:
{question}

### SQL Query:
"""


def format_schema(db_id: str, schemas: dict) -> str:
    """Format table/column info into a compact schema string the model can condition on."""
    tables = schemas.get(db_id, {})
    lines = []
    for table_name, columns in tables.items():
        col_str = ", ".join(columns)
        lines.append(f"{table_name}({col_str})")
    return "\n".join(lines)


def build_schema_lookup(spider_dataset) -> dict:
    """Build a {db_id: {table_name: [columns]}} lookup from the Spider 'tables' metadata."""
    # NOTE: when running for real, load Spider's tables.json (included in the official
    # dataset download) rather than relying solely on the HF dataset card, since column
    # types/foreign keys live there. This is a placeholder structure showing the shape.
    raise NotImplementedError(
        "Load tables.json from the official Spider release and build the lookup here."
    )


def main(train_subset_size: int = 1500, eval_subset_size: int = 200, test_subset_size: int = 200):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Spider dataset from Hugging Face Hub...")
    dataset = load_dataset("spider")

    # The HF 'spider' dataset already ships with 'question', 'query', and 'db_id' fields.
    # For a production run, also pull tables.json from the official Spider repo for
    # full schema (column types, primary/foreign keys) to enrich the prompt.

    train_data = dataset["train"].shuffle(seed=42).select(range(min(train_subset_size, len(dataset["train"]))))
    val_test = dataset["validation"].shuffle(seed=42)
    val_data = val_test.select(range(min(eval_subset_size, len(val_test))))
    test_data = val_test.select(range(eval_subset_size, eval_subset_size + test_subset_size))

    splits = {"train": train_data, "val": val_data, "test": test_data}

    for split_name, split_data in splits.items():
        out_path = OUTPUT_DIR / f"{split_name}.jsonl"
        with open(out_path, "w") as f:
            for ex in split_data:
                # Simplified: using db_id as a stand-in for schema text until tables.json
                # is wired in. Replace `ex['db_id']` line with `format_schema(...)` call.
                schema_text = f"[schema for db: {ex['db_id']}]"
                prompt = PROMPT_TEMPLATE.format(schema=schema_text, question=ex["question"])
                record = {
                    "db_id": ex["db_id"],
                    "instruction": prompt,
                    "output": ex["query"],
                }
                f.write(json.dumps(record) + "\n")
        print(f"Wrote {len(split_data)} examples to {out_path}")


if __name__ == "__main__":
    main()
