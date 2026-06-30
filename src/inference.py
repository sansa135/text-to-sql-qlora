"""
Generate a SQL query from a natural-language question, using either:
  - the base model (zero-shot or few-shot), or
  - the fine-tuned LoRA adapter
"""

import torch

FEW_SHOT_EXAMPLES = """### Database Schema:
employees(id, name, department, salary)

### Question:
List the names of employees earning more than 50000.

### SQL Query:
SELECT name FROM employees WHERE salary > 50000;

### Database Schema:
orders(id, customer_id, total, order_date)

### Question:
What is the total revenue from orders placed in 2023?

### SQL Query:
SELECT SUM(total) FROM orders WHERE strftime('%Y', order_date) = '2023';

"""


def build_prompt(schema: str, question: str, mode: str = "zero_shot") -> str:
    base = f"### Database Schema:\n{schema}\n\n### Question:\n{question}\n\n### SQL Query:\n"
    if mode == "few_shot":
        return FEW_SHOT_EXAMPLES + base
    return base


def generate_sql(model, tokenizer, schema: str, question: str, mode: str = "zero_shot", max_new_tokens: int = 128) -> str:
    prompt = build_prompt(schema, question, mode)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # Stop at first newline or next '###' section marker — model sometimes keeps generating
    sql = generated.split("###")[0].strip().split("\n")[0].strip()
    return sql
