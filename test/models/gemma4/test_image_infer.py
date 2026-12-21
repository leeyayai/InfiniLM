"""Phase 2A Vision + Text alignment test: InfiniLM (MetaX) vs HuggingFace eager."""

#!/usr/bin/env python3
import argparse
import os

import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Gemma4ForConditionalGeneration


def make_test_cases():
    # 1. Solid red square (256x256)
    img_red = Image.new("RGB", (256, 256), color=(220, 20, 20))

    # 2. Blue circle on white background (320x320)
    img_circle = Image.new("RGB", (320, 320), color=(255, 255, 255))
    draw = ImageDraw.Draw(img_circle)
    draw.ellipse((60, 60, 260, 260), fill=(20, 60, 220))

    # 3. Non-square aspect ratio (320x200) horizontal yellow/black stripes
    img_stripes = Image.new("RGB", (320, 200), color=(0, 0, 0))
    draw_s = ImageDraw.Draw(img_stripes)
    for y in range(0, 200, 40):
        draw_s.rectangle((0, y, 320, y + 20), fill=(245, 210, 20))

    # 4. Solid green square for multi-image comparison
    img_green = Image.new("RGB", (256, 256), color=(20, 180, 40))

    return [
        (
            "IMG01_red",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img_red},
                        {
                            "type": "text",
                            "text": "What color is this image? Answer in one short sentence.",
                        },
                    ],
                }
            ],
            24,
        ),
        (
            "IMG02_blue_circle",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img_circle},
                        {
                            "type": "text",
                            "text": "What shape and color are in the center of this image?",
                        },
                    ],
                }
            ],
            32,
        ),
        (
            "IMG03_stripes_nonsquare",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img_stripes},
                        {
                            "type": "text",
                            "text": "Describe the pattern and colors in this image briefly.",
                        },
                    ],
                }
            ],
            32,
        ),
        (
            "IMG04_two_images",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img_red},
                        {"type": "image", "image": img_green},
                        {
                            "type": "text",
                            "text": "What are the colors of the first image and the second image?",
                        },
                    ],
                }
            ],
            32,
        ),
    ]


def torch_to_infinicore(t: torch.Tensor, ic_dtype, ic_device):
    t_cpu = t.detach().contiguous().cpu()
    t_ic = infinicore.from_blob(
        t_cpu.data_ptr(),
        list(t_cpu.shape),
        dtype=ic_dtype,
        device="cpu",
        owner=t_cpu,
    )
    if ic_device is not None:
        t_ic = t_ic.to(ic_device)
    return t_ic


def run_hf(model_dir, processor, cases):
    model = (
        Gemma4ForConditionalGeneration.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            attn_implementation="eager",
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
            out = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
            )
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

        pv_all = inputs["pixel_values"].to(
            torch.bfloat16
        )  # [N_img, max_patches, patch_pixels]
        pos_all = inputs["image_position_ids"].to(
            torch.int64
        )  # [N_img, max_patches, 2]

        pixel_values_list = [
            torch_to_infinicore(pv_all[i], infinicore.bfloat16, dev)
            for i in range(pv_all.shape[0])
        ]
        tgt_sizes_list = [
            torch_to_infinicore(pos_all[i], infinicore.int64, dev)
            for i in range(pos_all.shape[0])
        ]

        engine.reset_cache(
            StaticKVCacheConfig(
                max_batch_size=1,
                max_cache_len=max(
                    int(os.environ.get("GEMMA4_MAX_CACHE_LEN", "2048")),
                    plen + max_new + 64,
                ),
            )
        )
        gen_cfg = GenerationConfig(
            max_new_tokens=max_new,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
        )
        raw_out = engine.generate(
            input_ids_ic,
            gen_cfg,
            pixel_values=pixel_values_list,
            tgt_sizes=tgt_sizes_list,
        )
        gen_ids = [
            int(t.to_numpy().reshape(-1)[0]) if hasattr(t, "to_numpy") else int(t)
            for t in raw_out
        ]
        text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        results.append((name, plen, gen_ids, text))

    return results


def _hf_worker(q, fn, args):
    q.put(fn(*args))


def _run_hf_isolated(*args):
    import multiprocessing as mp

    if os.environ.get("GEMMA4_ISOLATE_HF", "0") != "1":
        return run_hf(*args)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_hf_worker, args=(q, run_hf, args))
    proc.start()
    res = q.get()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"HF subprocess failed with code {proc.exitcode}")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/models/gemma-4-E2B-it")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model_dir)
    cases = make_test_cases()

    print(f"[1/2] Running HF eager Vision+Text on {len(cases)} cases ...")
    hf_res = _run_hf_isolated(args.model_dir, processor, cases)

    print(f"[2/2] Running InfiniLM MetaX Vision+Text on {len(cases)} cases ...")
    lm_res = run_infinilm(args.model_dir, processor, cases)

    exact = 0
    first_tok = 0
    matched_prefix = 0
    total_tokens = 0
    print()
    for (name, plen, hf_ids, hf_txt), (_, _, lm_ids, lm_txt) in zip(hf_res, lm_res):
        n = min(len(hf_ids), len(lm_ids))
        pref = 0
        while pref < n and hf_ids[pref] == lm_ids[pref]:
            pref += 1
        is_exact = hf_ids == lm_ids
        if is_exact:
            exact += 1
        if n > 0 and hf_ids[0] == lm_ids[0]:
            first_tok += 1
        matched_prefix += pref
        total_tokens += len(hf_ids)
        status = "PASS" if is_exact else f"DIFF@{pref}/{len(hf_ids)}"
        print(
            f"[{name:23s}] plen={plen:4d} | {status:12s} | HF={hf_txt!r} | LM={lm_txt!r}"
        )

    print("\n================ VISION SUMMARY ================")
    print(
        f"Exact sequence match : {exact}/{len(cases)} ({100.0 * exact / len(cases):.1f}%)"
    )
    print(
        f"First-token match    : {first_tok}/{len(cases)} ({100.0 * first_tok / len(cases):.1f}%)"
    )
    print(
        f"Matched prefix tokens: {matched_prefix}/{total_tokens} ({100.0 * matched_prefix / max(total_tokens, 1):.1f}%)"
    )


if __name__ == "__main__":
    main()
