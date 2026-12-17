#!/usr/bin/env python3
"""Reusable Vision Encoder & Block 0 tensor alignment debugger (HF eager vs InfiniLM MetaX)."""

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
from transformers.models.gemma4.modeling_gemma4 import apply_multidimensional_rope


def show_hf(tag: str, t: torch.Tensor):
    f = t.detach().float().cpu().reshape(-1)
    first5 = [round(x, 6) for x in f[:5].tolist()]
    print(
        f"[HF_VIS] {tag:18s} shape={list(t.shape)} absmean={f.abs().mean().item():.6g} first5={first5}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/models/gemma-4-E2B-it")
    parser.add_argument(
        "--color", default="220,20,20", help="RGB triplet for test image"
    )
    parser.add_argument("--size", default="256,256", help="W,H for test image")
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

    print("=== [1/2] HF eager Vision Block 0 breakdown ===")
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
        b0 = vt.encoder.layers[0]

        cap = {}
        hooks = [
            b0.input_layernorm.register_forward_hook(
                lambda m, i, o: cap.__setitem__("b0_norm1", o)
            ),
            b0.self_attn.q_proj.register_forward_hook(
                lambda m, i, o: cap.__setitem__("b0_q_proj", o)
            ),
            b0.self_attn.k_proj.register_forward_hook(
                lambda m, i, o: cap.__setitem__("b0_k_proj", o)
            ),
            b0.self_attn.v_proj.register_forward_hook(
                lambda m, i, o: cap.__setitem__("b0_v_proj", o)
            ),
            b0.self_attn.q_norm.register_forward_hook(
                lambda m, i, o: cap.__setitem__("b0_q_norm", o)
            ),
            b0.self_attn.k_norm.register_forward_hook(
                lambda m, i, o: cap.__setitem__("b0_k_norm", o)
            ),
            b0.self_attn.register_forward_hook(
                lambda m, i, o: cap.__setitem__("b0_attn_out", o[0])
            ),
            b0.mlp.register_forward_hook(
                lambda m, i, o: cap.__setitem__("b0_mlp_out", o)
            ),
            b0.register_forward_hook(
                lambda m, i, o: cap.__setitem__(
                    "b0_out", o[0] if isinstance(o, tuple) else o
                )
            ),
        ]

        pe = vt.patch_embedder(pv, pos, pad)
        vis_out = vt(pixel_values=pv, pixel_position_ids=pos).last_hidden_state
        for h in hooks:
            h.remove()

        cos, sin = vt.encoder.rotary_emb(pe, pos)
        q_rope = apply_multidimensional_rope(cap["b0_q_norm"], cos, sin, pos)
        k_rope = apply_multidimensional_rope(cap["b0_k_norm"], cos, sin, pos)

        show_hf("1_patch_emb", pe[0])
        show_hf("2_b0_norm1", cap["b0_norm1"][0])
        show_hf("3_b0_q_proj", cap["b0_q_proj"][0])
        show_hf("3_b0_k_proj", cap["b0_k_proj"][0])
        show_hf("3_b0_v_proj", cap["b0_v_proj"][0])
        show_hf("4_b0_q_rope", q_rope[0])
        show_hf("4_b0_k_rope", k_rope[0])
        show_hf("5_b0_attn_out", cap["b0_attn_out"][0])
        show_hf("6_b0_mlp_out", cap["b0_mlp_out"][0])
        show_hf("6_b0_out", cap["b0_out"][0])
        show_hf("7_pooled_768", vis_out)
    del hf
    torch.cuda.empty_cache()

    print("\n=== [2/2] InfiniLM MetaX Vision Block 0 breakdown ===")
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
