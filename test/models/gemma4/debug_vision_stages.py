#!/usr/bin/env python3
"""Stage-level Vision Tower alignment debugger (HF eager vs InfiniLM MetaX)."""

import argparse
import os

import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration


def show_hf(tag: str, t: torch.Tensor):
    f = t.detach().float().cpu().reshape(-1)
    first5 = [round(x, 6) for x in f[:5].tolist()]
    print(
        f"[HF_VIS] {tag:22s} shape={list(t.shape)} absmean={f.abs().mean().item():.6g} first5={first5}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/models/gemma-4-E2B-it")
    parser.add_argument("--color", default="220,20,20")
    parser.add_argument("--size", default="256,256")
    args = parser.parse_args()

    os.environ["GEMMA4_DEBUG_VISION"] = "1"
    rgb = tuple(int(x) for x in args.color.split(","))
    wh = tuple(int(x) for x in args.size.split(","))

    proc = AutoProcessor.from_pretrained(args.model_dir)
    img = Image.new("RGB", wh, color=rgb)
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "What color is this image?"},
            ],
        }
    ]
    inputs = proc.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    print("=== [1/2] HF eager Vision stages (step1 ~ step4b) ===")
    hf = (
        Gemma4ForConditionalGeneration.from_pretrained(
            args.model_dir, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda:0")
        .eval()
    )
    with torch.no_grad():
        pv = inputs["pixel_values"].to("cuda:0", dtype=torch.bfloat16)
        pos = inputs["image_position_ids"].to("cuda:0")
        pad = (pos == -1).all(dim=-1)
        vt = hf.model.vision_tower
        cap = {}
        h0 = vt.encoder.layers[0].register_forward_hook(
            lambda m, i, o: cap.__setitem__("l0", o[0] if isinstance(o, tuple) else o)
        )
        hl = vt.encoder.layers[-1].register_forward_hook(
            lambda m, i, o: cap.__setitem__("ll", o[0] if isinstance(o, tuple) else o)
        )
        show_hf("step1_pv", pv[0])
        pe = vt.patch_embedder(pv, pos, pad)
        show_hf("step2_patch_emb", pe[0])
        vis_out = vt(pixel_values=pv, pixel_position_ids=pos).last_hidden_state
        h0.remove()
        hl.remove()
        show_hf("step3_layer0", cap["l0"][0])
        show_hf("step3_layer_last", cap["ll"][0])
        show_hf("step4a_pooled_768", vis_out)
        proj_out = hf.model.embed_vision(vis_out)
        show_hf("step4b_proj_1536", proj_out)
    del hf
    torch.cuda.empty_cache()

    print("\n=== [2/2] InfiniLM MetaX Vision stages ===")
    dev = infinicore.device("metax", 0)
    engine = InferEngine(args.model_dir, device=dev, distributed_config=DistConfig(1))
    load_model_state_dict_by_file(engine, args.model_dir, dtype=infinicore.bfloat16)

    ids = infinicore.from_list(
        [inputs["input_ids"][0].tolist()], dtype=infinicore.int64
    )
    pv_cpu = inputs["pixel_values"][0].to(torch.bfloat16).contiguous().cpu()
    pos_cpu = inputs["image_position_ids"][0].to(torch.int64).contiguous().cpu()
    pv_ic = infinicore.from_blob(
        pv_cpu.data_ptr(),
        list(pv_cpu.shape),
        dtype=infinicore.bfloat16,
        device="cpu",
        owner=pv_cpu,
    ).to(dev)
    pos_ic = infinicore.from_blob(
        pos_cpu.data_ptr(),
        list(pos_cpu.shape),
        dtype=infinicore.int64,
        device="cpu",
        owner=pos_cpu,
    ).to(dev)

    engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=2048))
    engine.generate(
        ids,
        GenerationConfig(max_new_tokens=1, temperature=0.0, top_k=1, top_p=1.0),
        pixel_values=[pv_ic],
        tgt_sizes=[pos_ic],
    )


if __name__ == "__main__":
    main()
