# Text-to-SQL Fine-Tuning with QLoRA

Fine-tuning Mistral-7B-Instruct to generate SQL queries from natural language questions, using QLoRA (4-bit quantized LoRA) for parameter-efficient training on free-tier GPU compute (Colab T4).

This project compares three approaches on the same held-out test set:
1. **Zero-shot** — base instruct model, no examples
2. **Few-shot** — base instruct model with 3 in-context examples
3. **Fine-tuned** — QLoRA-adapted model

Evaluation is done by **execution accuracy**: the generated SQL is run against the actual database and the result set is compared to the ground-truth result set (not just string-matching the SQL).

## Results

| Method        | Execution Accuracy | Avg. Latency |
|---------------|--------------------|--------------|
| Zero-shot     | TBD                | TBD          |
| Few-shot      | TBD                | TBD          |
| Fine-tuned    | TBD                | TBD          |

*(Fill in after running `scripts/evaluate.py` on each method — see `results/` for full logs and qualitative examples.)*

## Why fine-tune instead of just prompting?

Few-shot prompting a 7B model gets reasonable results on simple queries but degrades on multi-table joins, nested subqueries, and schema-specific quirks. Fine-tuning teaches the model the SQL dialect and schema conventions directly, removing the need for long few-shot prompts at inference time — which matters for latency and cost in production. This project quantifies that gap directly rather than asserting it.

## Repo structure

```
text-to-sql-qlora/
├── README.md
├── requirements.txt
├── configs/
│   └── qlora_config.yaml       # LoRA rank, alpha, target modules, training hyperparams
├── data/
│   └── prepare_data.py         # Downloads + formats Spider dataset into instruction format
├── src/
│   ├── model_utils.py          # Model/tokenizer loading with 4-bit quantization
│   ├── train.py                # QLoRA training loop (uses trl.SFTTrainer)
│   └── inference.py            # Load fine-tuned adapter, generate SQL from question
├── scripts/
│   └── evaluate.py             # Execution-accuracy evaluation across all 3 methods
├── notebooks/
│   └── colab_train.ipynb       # Self-contained Colab notebook (run end-to-end on free T4)
└── results/
    ├── training_curves.png     # W&B training loss/eval curves
    ├── comparison_table.md     # Full metrics table
    └── qualitative_examples.md # 10 examples showing fine-tuning fixing failure modes
```

## Setup

```bash
git clone https://github.com/<your-username>/text-to-sql-qlora.git
cd text-to-sql-qlora
pip install -r requirements.txt
```

## Quickstart (Colab)

The easiest way to reproduce this is `notebooks/colab_train.ipynb` — open it in Colab, select a T4 GPU runtime, and run all cells. It handles data prep, training, and evaluation in one notebook, checkpointing LoRA adapters to Google Drive every N steps in case the session disconnects.

## Local / scripted run

```bash
# 1. Prepare data
python data/prepare_data.py

# 2. Train
python src/train.py --config configs/qlora_config.yaml

# 3. Evaluate (zero-shot, few-shot, and fine-tuned, all three)
python scripts/evaluate.py --adapter_path ./outputs/final_adapter
```

## Dataset

[Spider](https://yale-lily.github.io/spider) — a large-scale, cross-domain text-to-SQL benchmark with 200 databases across 138 domains. We use a subset (~1,500 train examples) to keep training time reasonable on free-tier Colab.

## Model & method

- **Base model:** `mistralai/Mistral-7B-Instruct-v0.2`
- **Quantization:** 4-bit NF4 (bitsandbytes)
- **Fine-tuning method:** LoRA (rank=16, alpha=32, target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`)
- **Trainer:** `trl.SFTTrainer`
- **Tracking:** Weights & Biases

See `configs/qlora_config.yaml` for the full hyperparameter set and reasoning behind each choice in `results/comparison_table.md`.

## License

MIT
