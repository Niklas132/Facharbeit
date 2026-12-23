from datasets import load_dataset
import random

def load_gsm8k(n, seed):
    ds = load_dataset("openai/gsm8k", "main", split="test")

    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)

    items = []
    for j in idx[:n]:
        row = ds[j]
        truth = row["answer"].split("####")[-1]
        truth = truth.strip().replace(",", "")

        items.append({
            "id": f"gsm8k_{j}",
            "task": "gsm8k",
            "kind": "num",
            "question": row["question"],
            "truth": truth,
            "cot": "",
        })

    return items
