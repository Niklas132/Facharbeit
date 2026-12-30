import argparse
import csv
import os
import sys
import time
from pathlib import Path

import ollama

import prompts
from evaluation.evaluation import extract_answer, is_correct, truth_as_text
from tasks.coin_turn import gen_coin_turn
from tasks.gsm8k import load_gsm8k
from tasks.last_letter import gen_letters, gen_extract

# Results always go to the results/ folder next to this file, no matter where the script is started from
RESULTS_DIR = Path(__file__).resolve().parent / "results"

COLUMNS = ["model", "mode", "task", "item_id", "truth", "raw_output", "pred", "correct",
           "parsed", "prompt_tokens", "output_tokens", "seconds", "done_reason"]


def build_items(n, seed):
    """Builds a list of items for evaluation."""
    items = load_gsm8k(n, seed)                 
    items += gen_coin_turn(n, seed, people=2)  
    items += gen_coin_turn(n, seed, people=4)  
    items += gen_letters(n, seed, words=2)     
    items += gen_letters(n, seed, words=4)   
    items += gen_extract(n, seed)
    return items


def check_few_shot_test_item(items):
    """Checks that no test item is also a few-shot example."""
    for item in items:
        if item["question"] in prompts.example_questions(item["task"]):
            raise RuntimeError(f"Test item {item['id']} is also a few-shot example ({item['task']})")


def ask_model(client, model, prompt, max_tokens=512):
    """Queries the model with the given prompt and returns the raw output, token counts, time taken, and done reason."""
    options = {
        "temperature": 0,
        "seed": 0,
        "num_predict": max_tokens,
        "num_ctx": 4096,
        "stop": ["\nQ:", "\n\n"], 
    }
    start = time.time()
    r = client.generate(model=model, prompt=prompt, stream=False, raw=True, options=options)
    seconds = time.time() - start

    text = r.response
    prompt_tokens = r.prompt_eval_count or 0  
    output_tokens = r.eval_count or 0
    done_reason = str(r.done_reason or "")  

    return text, prompt_tokens, output_tokens, seconds, done_reason

def main():
    """Main function to run the evaluation of models on various tasks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llama3.2:3b", "qwen2.5:7b", "llama3.1:8b"])
    ap.add_argument("--n", type=int, default=200, help="Items per task")
    ap.add_argument("--seed", type=int, default=28)
    ap.add_argument("--out", default=str(RESULTS_DIR / "results.csv"))
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    client = ollama.Client(timeout=600)

    items = build_items(args.n, args.seed)
    check_few_shot_test_item(items)

    if os.path.exists(args.out):
        sys.exit(f"{args.out} already exists, please choose a new name with --out.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    f = open(args.out, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=COLUMNS)
    writer.writeheader()

    total = len(args.models) * 2 * len(items)
    count = 0
    for model in args.models:
        ask_model(client, model, prompts.build_prompt(items[0], "direct"), max_tokens=8)

        for mode in ("direct", "cot"):
            for item in items:
                count += 1
                prompt = prompts.build_prompt(item, mode)
                text, pt, ot, sec, reason = ask_model(client, model, prompt, args.max_tokens)
                pred = extract_answer(text, item["kind"])

                writer.writerow({
                    "model": model,
                    "mode": mode,
                    "task": item["task"],
                    "item_id": item["id"],
                    "truth": truth_as_text(item),
                    "raw_output": text.replace("\n", "\\n"),
                    "pred": pred,
                    "correct": int(is_correct(pred, item["truth"], item["kind"])),
                    "parsed": int(pred is not None),
                    "prompt_tokens": pt,
                    "output_tokens": ot,
                    "seconds": round(sec, 3),
                    "done_reason": reason,
                })

                if count % 25 == 0:
                    f.flush()
                    print(f"{count}/{total}  {model} {mode} {item['task']}")

    f.close()
    print("done ->", args.out)


if __name__ == "__main__":
    main()
