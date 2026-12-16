#!/usr/bin/env python3
"""Phase 1 sanity & HF-alignment test for Gemma 4 text-only inference on InfiniLM (MetaX)."""

import argparse

import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Compute 17 * 23 and show the final number.",
    "Write a haiku about autumn leaves.",
]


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
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :].tolist()
        outputs.append((gen_ids, tok.decode(gen_ids, skip_special_tokens=True)))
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
    engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=2048))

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
        outputs.append((gen_ids, tok.decode(gen_ids, skip_special_tokens=True)))
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/models/gemma-4-E2B-it")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    print(f"[1/2] Running HF eager reference on {args.model_dir} ...")
    tok, hf_outs = run_hf_eager(args.model_dir, PROMPTS, args.max_new_tokens)

    print(f"[2/2] Running InfiniLM MetaX on {args.model_dir} ...")
    lm_outs = run_infinilm(args.model_dir, tok, PROMPTS, args.max_new_tokens)

    all_match = True
    for i, (p, (hf_ids, hf_txt), (lm_ids, lm_txt)) in enumerate(
        zip(PROMPTS, hf_outs, lm_outs)
    ):
        match = hf_ids == lm_ids
        all_match = all_match and match
        print(f"\n--- Prompt {i + 1}: {p}")
        print(f"  HF EAGER : {hf_txt!r} (ids[:10]={hf_ids[:10]})")
        print(f"  INFINILM : {lm_txt!r} (ids[:10]={lm_ids[:10]})")
        print(f"  EXACT ID MATCH: {match}")

    if not all_match:
        raise SystemExit("MISMATCH between HF eager and InfiniLM!")
    print("\nALL PROMPTS MATCHED EXACTLY!")


if __name__ == "__main__":
    main()
