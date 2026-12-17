#!/usr/bin/env python3
"""End-to-end Audio+Text greedy alignment test for Gemma 4 (InfiniLM MetaX vs HF eager)."""

import argparse

import numpy as np
import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoModelForMultimodalLM, AutoProcessor


def torch_to_infinicore(t: torch.Tensor, dtype, dev):
    t = t.contiguous().cpu()
    if dtype == infinicore.bfloat16:
        arr = t.to(torch.bfloat16).view(torch.uint16).numpy()
        return infinicore.from_blob(
            arr.ctypes.data,
            list(t.shape),
            dtype=dtype,
            device=infinicore.device("cpu", 0),
        ).to(dev)
    if dtype == infinicore.int64:
        arr = t.to(torch.int64).numpy()
        return infinicore.from_blob(
            arr.ctypes.data,
            list(t.shape),
            dtype=dtype,
            device=infinicore.device("cpu", 0),
        ).to(dev)
    arr = t.to(torch.float32).numpy()
    return infinicore.from_blob(
        arr.ctypes.data, list(t.shape), dtype=dtype, device=infinicore.device("cpu", 0)
    ).to(dev)


def make_audio_cases():
    sr = 16000
    t1 = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sine_440 = (0.3 * np.sin(2 * np.pi * 440.0 * t1)).astype(np.float32)

    t2 = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    two_tone = np.concatenate(
        [
            0.3 * np.sin(2 * np.pi * 300.0 * t2[: sr // 2]),
            0.3 * np.sin(2 * np.pi * 900.0 * t2[sr // 2 :]),
        ]
    ).astype(np.float32)

    t3 = np.linspace(0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    silence = np.zeros_like(t3)

    sine_880 = (0.3 * np.sin(2 * np.pi * 880.0 * t1)).astype(np.float32)

    return [
        (
            "AUD01_sine440",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": sine_440},
                        {
                            "type": "text",
                            "text": "Describe what you hear in one short sentence.",
                        },
                    ],
                }
            ],
            24,
        ),
        (
            "AUD02_two_tone",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": two_tone},
                        {
                            "type": "text",
                            "text": "Does the pitch stay constant or change? Answer briefly.",
                        },
                    ],
                }
            ],
            24,
        ),
        (
            "AUD03_silence",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": silence},
                        {
                            "type": "text",
                            "text": "Is there speech in this audio clip? Answer yes or no and explain briefly.",
                        },
                    ],
                }
            ],
            24,
        ),
        (
            "AUD04_two_clips",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": sine_440},
                        {"type": "audio", "audio": sine_880},
                        {
                            "type": "text",
                            "text": "Are there two audio clips provided? Answer with Yes or No only.",
                        },
                    ],
                }
            ],
            24,
        ),
    ]


def run_hf(model_dir, processor, cases):
    model = (
        AutoModelForMultimodalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda:0")
        .eval()
    )

    results = []
    with torch.no_grad():
        for name, messages, max_new in cases:
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda:0")
            plen = int(inputs["input_ids"].shape[1])
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            gen_ids = out[0, plen:].tolist()
            text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append((name, plen, gen_ids, text))

    del model
    torch.cuda.empty_cache()
    return results


def run_infinilm(model_dir, processor, cases):
    dev = infinicore.device("metax", 0)
    engine = InferEngine(model_dir, device=dev, distributed_config=DistConfig(1))
    load_model_state_dict_by_file(engine, model_dir, dtype=infinicore.bfloat16)

    results = []
    for name, messages, max_new in cases:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        ids_list = inputs["input_ids"][0].tolist()
        plen = len(ids_list)
        input_ids_ic = infinicore.from_list([ids_list], dtype=infinicore.int64)

        feat_all = inputs["input_features"].to(torch.bfloat16)  # [N_aud, T, 128]
        mask_all = inputs["input_features_mask"].to(torch.int64)  # [N_aud, T]

        feat_list = [
            torch_to_infinicore(feat_all[i], infinicore.bfloat16, dev)
            for i in range(feat_all.shape[0])
        ]
        mask_list = [
            torch_to_infinicore(mask_all[i], infinicore.int64, dev)
            for i in range(mask_all.shape[0])
        ]

        engine.reset_cache(
            StaticKVCacheConfig(
                max_batch_size=1, max_cache_len=max(2048, plen + max_new + 64)
            )
        )
        gen_cfg = GenerationConfig(
            max_new_tokens=max_new, temperature=0.0, top_k=1, top_p=1.0
        )
        raw_out = engine.generate(
            input_ids_ic,
            gen_cfg,
            input_features=feat_list,
            input_features_mask=mask_list,
        )
        gen_ids = [
            int(t.to_numpy().reshape(-1)[0]) if hasattr(t, "to_numpy") else int(t)
            for t in raw_out
        ]
        text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        results.append((name, plen, gen_ids, text))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/models/gemma-4-E2B-it")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model_dir)
    cases = make_audio_cases()

    print(f"[1/2] Running HF eager Audio+Text on {len(cases)} cases ...")
    hf_res = run_hf(args.model_dir, processor, cases)

    print(f"[2/2] Running InfiniLM MetaX Audio+Text on {len(cases)} cases ...")
    lm_res = run_infinilm(args.model_dir, processor, cases)

    exact = 0
    first_ok = 0
    matched_toks = 0
    total_toks = 0

    print()
    for (name, plen, hf_ids, hf_txt), (_, _, lm_ids, lm_txt) in zip(hf_res, lm_res):
        n = min(len(hf_ids), len(lm_ids))
        prefix = 0
        for a, b in zip(hf_ids, lm_ids):
            if a == b:
                prefix += 1
            else:
                break
        is_exact = hf_ids == lm_ids
        if is_exact:
            exact += 1
        if n > 0 and hf_ids[0] == lm_ids[0]:
            first_ok += 1
        matched_toks += prefix
        total_toks += len(hf_ids)
        status = "PASS" if is_exact else f"DIFF@{prefix}/{len(hf_ids)}"
        print(
            f"[{name:16s}] plen={plen:4d} | {status:12s} | HF={hf_txt!r} | LM={lm_txt!r}"
        )

    print("\n================ AUDIO SUMMARY ================")
    print(
        f"Exact sequence match : {exact}/{len(cases)} ({100.0 * exact / len(cases):.1f}%)"
    )
    print(
        f"First-token match    : {first_ok}/{len(cases)} ({100.0 * first_ok / len(cases):.1f}%)"
    )
    print(
        f"Matched prefix tokens: {matched_toks}/{total_toks} ({100.0 * matched_toks / max(total_toks, 1):.1f}%)"
    )


if __name__ == "__main__":
    main()
