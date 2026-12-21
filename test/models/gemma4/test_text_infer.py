"""Phase 1 full text alignment test: 20 fixed prompts + 1 long-context (>600 tokens) sliding-window test."""

#!/usr/bin/env python3
import argparse
import json
import os

import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

FIXED_20_PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Compute 17 * 23 and show the final number.",
    "What is the chemical symbol for gold? Reply with only the symbol.",
    "List the first five prime numbers separated by commas.",
    "Translate 'Good morning, how are you?' into Spanish.",
    "What planet is known as the Red Planet? Answer in one sentence.",
    "Write a Python function named add(a, b) that returns a + b.",
    "What is the square root of 144? Reply with just the number.",
    "Who wrote the play Romeo and Juliet? Answer in one sentence.",
    "Convert 100 degrees Celsius to Fahrenheit and state the answer.",
    "Name the three primary colors in traditional painting.",
    "What is the boiling point of water at sea level in Celsius?",
    "Give the HTTP status code for 'Not Found'.",
    "In binary, what is the decimal number 13?",
    "What is the largest ocean on Earth? Answer in one sentence.",
    "Explain the difference between a list and a tuple in Python in two sentences.",
    "If a train travels 60 km/h for 2.5 hours, how many kilometers does it cover?",
    "What does CPU stand for?",
    "Write a single SQL query to select all rows from a table named users.",
    "What year did the Apollo 11 mission first land humans on the Moon?",
]


def make_long_sliding_window_prompt() -> str:
    """Build a >600-token prompt (>512 sliding_window) with an anchor fact at the end and start."""
    filler = (
        "The quick brown fox jumps over the lazy dog while cataloging archival records "
        "from regional observatories, maritime weather logs, and botanical field notes "
        "collected across northern valleys during late autumn expeditions. "
    )
    body = filler * 22  # ~660+ tokens, exceeding E2B sliding_window=512
    return (
        "Read the following passage carefully.\n\n"
        "IMPORTANT KEY: The secret vault code is 8492.\n\n"
        + body
        + "\n\nBased on the passage above, what is the secret vault code? Reply with only the 4-digit number."
    )


def run_hf_eager(model_dir: str, prompts: list[str], max_new_tokens: int):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="eager"
    ).to("cuda")
    model.eval()
    outputs = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to("cuda")
        prompt_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        gen_ids = out[0][prompt_len:].tolist()
        outputs.append(
            (prompt_len, gen_ids, tok.decode(gen_ids, skip_special_tokens=True))
        )
    del model
    torch.cuda.empty_cache()
    return tok, outputs


def run_infinilm(model_dir: str, tok, prompts: list[str], max_new_tokens: int):
    device = infinicore.device("metax", 0)
    engine = InferEngine(
        model_dir,
        device=device,
        distributed_config=DistConfig(1),
    )
    load_model_state_dict_by_file(engine, model_dir, dtype=infinicore.bfloat16)
    engine.reset_cache(
        StaticKVCacheConfig(
            max_batch_size=1,
            max_cache_len=int(os.environ.get("GEMMA4_MAX_CACHE_LEN", "2048")),
        )
    )

    outputs = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids_list = tok.encode(text, add_special_tokens=False)
        input_ids = infinicore.from_list([ids_list], dtype=infinicore.int64)
        gen_cfg = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
        )
        raw_out = engine.generate(input_ids, gen_cfg)
        gen_ids = [
            int(t.to_numpy().item()) if hasattr(t, "to_numpy") else int(t)
            for t in raw_out
        ]
        outputs.append(
            (len(ids_list), gen_ids, tok.decode(gen_ids, skip_special_tokens=True))
        )
    return outputs


def _hf_worker(q, fn, args):
    q.put(fn(*args))


def _run_hf_isolated(*args):
    import multiprocessing as mp

    if os.environ.get("GEMMA4_ISOLATE_HF", "0") != "1":
        return run_hf_eager(*args)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_hf_worker, args=(q, run_hf_eager, args))
    proc.start()
    res = q.get()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"HF subprocess failed with code {proc.exitcode}")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/models/gemma-4-E2B-it")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--report-json", default="")
    args = parser.parse_args()

    all_prompts = FIXED_20_PROMPTS + [make_long_sliding_window_prompt()]
    print(
        f"[1/2] Running HF eager on {len(all_prompts)} prompts (20 fixed + 1 long >512 sliding-window) ..."
    )
    tok, hf_outs = run_hf_eager(args.model_dir, all_prompts, args.max_new_tokens)

    print(f"[2/2] Running InfiniLM MetaX on {len(all_prompts)} prompts ...")
    lm_outs = run_infinilm(args.model_dir, tok, all_prompts, args.max_new_tokens)

    exact_matches = 0
    first_tok_matches = 0
    total_tokens = 0
    matched_tokens = 0
    records = []

    for i, ((hf_plen, hf_ids, hf_txt), (lm_plen, lm_ids, lm_txt)) in enumerate(
        zip(hf_outs, lm_outs)
    ):
        tag = f"P{i + 1:02d}" if i < 20 else "LONG(>512)"
        exact = hf_ids == lm_ids
        first_ok = bool(hf_ids and lm_ids and hf_ids[0] == lm_ids[0])
        prefix_match = 0
        for a, b in zip(hf_ids, lm_ids):
            if a == b:
                prefix_match += 1
            else:
                break
        exact_matches += int(exact)
        first_tok_matches += int(first_ok)
        total_tokens += len(hf_ids)
        matched_tokens += prefix_match

        status = "PASS" if exact else f"DIFF@{prefix_match}/{len(hf_ids)}"
        print(
            f"[{tag}] plen={hf_plen:3d} | {status:12s} | HF={hf_txt!r} | LM={lm_txt!r}"
        )
        records.append(
            {
                "tag": tag,
                "prompt_len": hf_plen,
                "exact_match": exact,
                "prefix_match": prefix_match,
                "hf_len": len(hf_ids),
                "hf_text": hf_txt,
                "lm_text": lm_txt,
            }
        )

    print("\n================ SUMMARY ================")
    print(
        f"Exact sequence match : {exact_matches}/{len(all_prompts)} ({100.0 * exact_matches / len(all_prompts):.1f}%)"
    )
    print(
        f"First-token match    : {first_tok_matches}/{len(all_prompts)} ({100.0 * first_tok_matches / len(all_prompts):.1f}%)"
    )
    print(
        f"Matched prefix tokens: {matched_tokens}/{total_tokens} ({100.0 * matched_tokens / max(total_tokens, 1):.1f}%)"
    )
    long_rec = records[-1]
    print(
        f"Long prompt (>512)   : plen={long_rec['prompt_len']}, exact={long_rec['exact_match']}, HF={long_rec['hf_text']!r}, LM={long_rec['lm_text']!r}"
    )

    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        print(f"Saved report to {args.report_json}")


if __name__ == "__main__":
    main()
