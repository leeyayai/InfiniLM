#!/usr/bin/env python3
"""Reusable Decoder-side tensor comparison (HF eager vs InfiniLM) on multimodal prefill."""

import os

import numpy as np
import torch
import torch.nn.functional as F
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL = os.environ.get("GEMMA4_MODEL", "/data/models/gemma-4-E2B-it")
DUMP = os.environ.get("GEMMA4_DEC_DUMP_DIR", "/tmp/gemma4_dec_dump")


def torch_to_ic(t, dtype, dev):
    t = t.contiguous().cpu()
    if dtype == infinicore.bfloat16:
        arr = t.to(torch.bfloat16).view(torch.uint16).numpy()
        ic = infinicore.from_numpy(arr)
        return (
            ic.to(dev)
            if hasattr(ic, "to")
            else infinicore.from_list(t.float().tolist(), dtype=dtype, device=dev)
        )
    return infinicore.from_list(t.tolist(), dtype=dtype, device=dev)


def compare(tag, hf_t, lm_t, img_mask):
    for label, mask in [
        ("ALL ", torch.ones_like(img_mask, dtype=torch.bool)),
        ("IMG ", img_mask),
        ("TEXT", ~img_mask),
    ]:
        a = hf_t[mask].float()
        b = lm_t[mask].float()
        diff = (a - b).abs()
        rel = diff.norm() / (a.norm() + 1e-12)
        cos = F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
        print(
            f"[{tag:20s} | {label}] rows={int(mask.sum()):3d} "
            f"MaxAbs={diff.max().item():.5f} | RelL2={rel.item():.6f} | CosSim={cos:.8f}"
        )


def main():
    os.makedirs(DUMP, exist_ok=True)
    os.environ["GEMMA4_DEC_DUMP_DIR"] = DUMP

    proc = AutoProcessor.from_pretrained(MODEL)
    img = Image.new("RGB", (256, 256), color=(220, 20, 20))
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {
                    "type": "text",
                    "text": "What color is this image? Answer in one short sentence.",
                },
            ],
        }
    ]
    inp = proc.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    ids = inp["input_ids"][0]
    img_token_id = proc.tokenizer.convert_tokens_to_ids("<|image|>")
    img_mask = ids == img_token_id
    print(
        f"seq_len={len(ids)}, image_token_id={img_token_id}, image_slots={int(img_mask.sum())}"
    )

    # 1. HF eager capture
    hf_cap = {}
    model = (
        AutoModelForMultimodalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda:0")
        .eval()
    )

    def lm_pre_hook(m, args, kwargs):
        if (
            kwargs.get("inputs_embeds") is not None
            and "dec_inputs_embeds" not in hf_cap
        ):
            hf_cap["dec_inputs_embeds"] = kwargs["inputs_embeds"][0].float().cpu()
        if (
            kwargs.get("per_layer_inputs") is not None
            and "dec_per_layer_inputs" not in hf_cap
        ):
            hf_cap["dec_per_layer_inputs"] = kwargs["per_layer_inputs"][0].float().cpu()

    def l0_hook(m, args, out):
        if "dec_layer0_out" not in hf_cap:
            t = out[0] if isinstance(out, tuple) else out
            hf_cap["dec_layer0_out"] = t[0].float().cpu()

    h1 = model.model.language_model.register_forward_pre_hook(
        lm_pre_hook, with_kwargs=True
    )
    h2 = model.model.language_model.layers[0].register_forward_hook(l0_hook)
    with torch.no_grad():
        hf_in = {k: v.to("cuda:0") for k, v in inp.items()}
        hf_out = model(**hf_in)
        hf_top1 = int(hf_out.logits[0, -1].argmax().item())
    h1.remove()
    h2.remove()
    print(f"HF prefill top1 token: {hf_top1} ({proc.tokenizer.decode([hf_top1])!r})")
    del model
    torch.cuda.empty_cache()

    # 2. InfiniLM prefill (max_new_tokens=1)
    dev = infinicore.device("metax", 0)
    engine = InferEngine(MODEL, device=dev, distributed_config=DistConfig(1))
    load_model_state_dict_by_file(engine, MODEL, dtype=infinicore.bfloat16)

    ids_list = ids.tolist()
    input_ids_ic = infinicore.from_list([ids_list], dtype=infinicore.int64)
    pv_all = inp["pixel_values"].to(torch.bfloat16)
    pos_all = inp["image_position_ids"].to(torch.int64)
    import sys

    sys.path.insert(0, "test/models/gemma4")
    from test_image_infer import torch_to_infinicore

    pv_list = [
        torch_to_infinicore(pv_all[i], infinicore.bfloat16, dev)
        for i in range(pv_all.shape[0])
    ]
    pos_list = [
        torch_to_infinicore(pos_all[i], infinicore.int64, dev)
        for i in range(pos_all.shape[0])
    ]

    engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=2048))
    raw_out = engine.generate(
        input_ids_ic,
        GenerationConfig(max_new_tokens=1, temperature=0.0, top_k=1, top_p=1.0),
        pixel_values=pv_list,
        tgt_sizes=pos_list,
    )
    lm_top1 = (
        int(raw_out[0].to_numpy().reshape(-1)[0])
        if hasattr(raw_out[0], "to_numpy")
        else int(raw_out[0])
    )
    print(f"LM prefill top1 token: {lm_top1} ({proc.tokenizer.decode([lm_top1])!r})")

    print("\n=== Decoder-Side Full-Tensor Metrics (HF vs InfiniLM) ===")
    for tag in ["dec_inputs_embeds", "dec_per_layer_inputs", "dec_layer0_out"]:
        hf_t = hf_cap[tag]
        lm_t = torch.from_numpy(
            np.fromfile(f"{DUMP}/lm_{tag}.bin", dtype=np.float32)
        ).reshape_as(hf_t)
        compare(tag, hf_t, lm_t, img_mask)
        idx0 = int(img_mask.nonzero()[0].item())
        print(
            f"  img_row[{idx0}] HF[:5]={np.round(hf_t[idx0].reshape(-1)[:5].numpy(), 5).tolist()}"
        )
        print(
            f"  img_row[{idx0}] LM[:5]={np.round(lm_t[idx0].reshape(-1)[:5].numpy(), 5).tolist()}"
        )


if __name__ == "__main__":
    main()
