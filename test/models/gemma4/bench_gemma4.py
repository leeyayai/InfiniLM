#!/usr/bin/env python3
"""Performance benchmark for Gemma 4 models on InfiniLM (MetaX C550 / CUDA).

Measures weight load time, GPU peak memory, TTFT, Prefill TPS, TPOT, Decode TPS,
and estimated effective HBM bandwidth.
"""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer


def get_gpu_mem_mib() -> int:
    try:
        out = subprocess.check_output("mx-smi | grep MiB", shell=True, text=True)
        pass
        # fallback: parse "12345/65536 MiB"
        import re

        m = re.search(r"(\d+)\s*/\s*(\d+)\s*MiB", out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return -1


def build_prompt_ids(tok, target_len: int) -> list[int]:
    base = (
        "Explain how transformer self-attention, rotary position embeddings, "
        "and KV caching work together during autoregressive LLM inference. "
        "Provide a detailed step-by-step technical breakdown with numbered sections."
    )
    filler = (
        " Please keep the technical explanation thorough, structured, and concrete."
    )
    text = base
    while True:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(chat, add_special_tokens=False)
        if len(ids) >= target_len:
            return ids[:target_len]
        text += filler


def run_once(engine, input_ids: list[int], max_new_tokens: int, cache_len: int):
    engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=cache_len))
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
    )
    t0 = time.perf_counter()
    out_ids = list(
        engine.generate(
            infinicore.from_list([input_ids], dtype=infinicore.int64), gen_cfg
        )
    )
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0, len(out_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt-lens", default="128,512")
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-cache-len", type=int, default=1024)
    ap.add_argument(
        "--active-gb",
        type=float,
        default=0.0,
        help="Active weight size in GB per decode token (for effective BW estimate)",
    )
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    model_name = Path(args.model_dir).name
    tok = AutoTokenizer.from_pretrained(args.model_dir)

    mem_start = get_gpu_mem_mib()
    t_init0 = time.perf_counter()
    dev = infinicore.device("metax", 0)
    engine = InferEngine(args.model_dir, device=dev, distributed_config=DistConfig(1))
    t_init1 = time.perf_counter()
    mem_init = get_gpu_mem_mib()

    t_load0 = time.perf_counter()
    load_model_state_dict_by_file(engine, args.model_dir, dtype=infinicore.bfloat16)
    t_load1 = time.perf_counter()
    mem_load = get_gpu_mem_mib()

    # Warmup
    warm_ids = build_prompt_ids(tok, 64)
    run_once(engine, warm_ids, 4, args.max_cache_len)
    mem_peak = get_gpu_mem_mib()

    results = []
    for plen in [int(x) for x in args.prompt_lens.split(",") if x.strip()]:
        ids = build_prompt_ids(tok, plen)
        run_once(engine, ids, 1, args.max_cache_len)  # per-length warmup
        ttft_samples = []
        for _ in range(args.repeats):
            ms, _ = run_once(engine, ids, 1, args.max_cache_len)
            ttft_samples.append(ms)
        ttft_ms = statistics.median(ttft_samples)
        prefill_tps = plen / (ttft_ms / 1000.0)

        total_samples = []
        actual_ntok = args.decode_tokens
        for _ in range(args.repeats):
            ms, ntok = run_once(engine, ids, args.decode_tokens, args.max_cache_len)
            total_samples.append(ms)
            actual_ntok = ntok
            mem_peak = max(mem_peak, get_gpu_mem_mib())
        total_ms = statistics.median(total_samples)
        decode_steps = max(actual_ntok - 1, 1)
        tpot_ms = max(total_ms - ttft_ms, 1e-3) / decode_steps
        decode_tps = 1000.0 / tpot_ms
        eff_bw = args.active_gb * decode_tps if args.active_gb > 0 else 0.0

        row = {
            "prompt_len": plen,
            "decode_tokens": actual_ntok,
            "ttft_ms": round(ttft_ms, 2),
            "prefill_tps": round(prefill_tps, 2),
            "tpot_ms": round(tpot_ms, 2),
            "decode_tps": round(decode_tps, 2),
            "eff_bw_gbs": round(eff_bw, 2),
        }
        results.append(row)

    summary = {
        "model": model_name,
        "init_s": round(t_init1 - t_init0, 2),
        "load_s": round(t_load1 - t_load0, 2),
        "mem_start_mib": mem_start,
        "mem_init_mib": mem_init,
        "mem_load_mib": mem_load,
        "mem_peak_mib": mem_peak,
        "benchmarks": results,
    }
    print(f"\n================ BENCHMARK: {model_name} ================")
    print(
        f"Init: {summary['init_s']}s | Load: {summary['load_s']}s | "
        f"GPU Mem (init/load/peak): {mem_init}/{mem_load}/{mem_peak} MiB"
    )
    print(
        f"{'PromptLen':>9} | {'GenTok':>6} | {'TTFT(ms)':>9} | {'Prefill(t/s)':>12} | "
        f"{'TPOT(ms)':>9} | {'Decode(t/s)':>11} | {'EffBW(GB/s)':>11}"
    )
    print("-" * 82)
    for r in results:
        print(
            f"{r['prompt_len']:>9} | {r['decode_tokens']:>6} | {r['ttft_ms']:>9.2f} | "
            f"{r['prefill_tps']:>12.2f} | {r['tpot_ms']:>9.2f} | "
            f"{r['decode_tps']:>11.2f} | {r['eff_bw_gbs']:>11.2f}"
        )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
