#!/usr/bin/env python3
"""Block 0 breakdown + Clamp before/after full-tensor error metrics (MaxAbsDiff, RelL2, CosineSim)."""

import argparse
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
from transformers import AutoProcessor, Gemma4ForConditionalGeneration
from transformers.models.gemma4.modeling_gemma4 import apply_multidimensional_rope


def show_hf(tag: str, t: torch.Tensor, dump_dir: str = None):
    f = t.detach().float().cpu().reshape(-1)
    first5 = [round(x, 6) for x in f[:5].tolist()]
    print(
        f"[HF_BLK0] {tag:22s} shape={list(t.shape)} absmean={f.abs().mean().item():.6g} first5={first5}"
    )
    if dump_dir:
        np.save(
            os.path.join(dump_dir, f"hf_{tag}.npy"), t.detach().float().cpu().numpy()
        )


def compare_dumps(dump_dir: str, tags):
    print("\n=== Full-Tensor Error Metrics (HF vs InfiniLM) ===")
    for tag in tags:
        hf_p = os.path.join(dump_dir, f"hf_{tag}.npy")
        lm_p = os.path.join(dump_dir, f"lm_{tag}.bin")
        if not (os.path.exists(hf_p) and os.path.exists(lm_p)):
            continue
        a = torch.from_numpy(np.load(hf_p)).float().reshape(-1)
        b = torch.from_numpy(np.fromfile(lm_p, dtype=np.float32)).float().reshape(-1)
        if a.numel() != b.numel():
            print(f"[METRIC] {tag:22s} size mismatch: HF={a.numel()} LM={b.numel()}")
            continue
        max_abs = (a - b).abs().max().item()
        rel_l2 = ((a - b).norm() / (a.norm() + 1e-12)).item()
        cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        print(
            f"[METRIC] {tag:22s} MaxAbsDiff={max_abs:.6f} | RelL2={rel_l2:.6f} | CosSim={cos:.8f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/models/gemma-4-E2B-it")
    parser.add_argument("--dump-dir", default="/tmp/gemma4_blk0_dump")
    args = parser.parse_args()

    os.makedirs(args.dump_dir, exist_ok=True)
    os.environ["GEMMA4_DEBUG_VISION"] = "1"
    os.environ["GEMMA4_DUMP_DIR"] = args.dump_dir

    proc = AutoProcessor.from_pretrained(args.model_dir)
    img = Image.new("RGB", (256, 256), color=(220, 20, 20))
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

    print("=== [1/2] HF eager Block 0 + Clamp before/after ===")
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
        qp = b0.self_attn.q_proj

        cap = {}
        hooks = [
            b0.input_layernorm.register_forward_hook(
                lambda m, i, o: cap.__setitem__("2_b0_norm1", o)
            ),
            qp.linear.register_forward_hook(
                lambda m, i, o: cap.update({"q_in_clamp": i[0], "q_out_raw": o})
            ),
            qp.register_forward_hook(lambda m, i, o: cap.__setitem__("3_b0_q_proj", o)),
            b0.self_attn.k_proj.register_forward_hook(
                lambda m, i, o: cap.__setitem__("3_b0_k_proj", o)
            ),
            b0.self_attn.v_proj.register_forward_hook(
                lambda m, i, o: cap.__setitem__("3_b0_v_proj", o)
            ),
            b0.self_attn.q_norm.register_forward_hook(
                lambda m, i, o: cap.__setitem__("q_norm", o)
            ),
            b0.self_attn.k_norm.register_forward_hook(
                lambda m, i, o: cap.__setitem__("k_norm", o)
            ),
            b0.self_attn.register_forward_hook(
                lambda m, i, o: cap.__setitem__("5_b0_attn_out", o[0])
            ),
            b0.mlp.register_forward_hook(
                lambda m, i, o: cap.__setitem__("6_b0_mlp_out", o)
            ),
            b0.register_forward_hook(
                lambda m, i, o: cap.__setitem__(
                    "6_b0_out", o[0] if isinstance(o, tuple) else o
                )
            ),
        ]
        pe = vt.patch_embedder(pv, pos, pad)
        _ = vt(pixel_values=pv, pixel_position_ids=pos)
        for h in hooks:
            h.remove()

        cos, sin = vt.encoder.rotary_emb(pe, pos)
        q_rope = apply_multidimensional_rope(cap["q_norm"], cos, sin, pos)
        k_rope = apply_multidimensional_rope(cap["k_norm"], cos, sin, pos)

        show_hf("1_patch_emb", pe[0], args.dump_dir)
        show_hf("2_b0_norm1", cap["2_b0_norm1"][0], args.dump_dir)
        show_hf("q_in_clamp", cap["q_in_clamp"][0], args.dump_dir)
        show_hf("q_out_raw", cap["q_out_raw"][0], args.dump_dir)
        show_hf("3_b0_q_proj", cap["3_b0_q_proj"][0], args.dump_dir)
        show_hf("3_b0_k_proj", cap["3_b0_k_proj"][0], args.dump_dir)
        show_hf("3_b0_v_proj", cap["3_b0_v_proj"][0], args.dump_dir)
        show_hf("4_b0_q_rope", q_rope[0], args.dump_dir)
        show_hf("4_b0_k_rope", k_rope[0], args.dump_dir)
        show_hf("5_b0_attn_out", cap["5_b0_attn_out"][0], args.dump_dir)
        show_hf("6_b0_mlp_out", cap["6_b0_mlp_out"][0], args.dump_dir)
        show_hf("6_b0_out", cap["6_b0_out"][0], args.dump_dir)
    del hf
    torch.cuda.empty_cache()

    print("\n=== [2/2] InfiniLM MetaX Block 0 + Clamp before/after ===")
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

    compare_dumps(
        args.dump_dir,
        [
            "2_b0_norm1",
            "q_in_clamp",
            "q_out_raw",
            "3_b0_q_proj",
            "3_b0_k_proj",
            "3_b0_v_proj",
            "4_b0_q_rope",
            "4_b0_k_rope",
            "5_b0_attn_out",
            "6_b0_mlp_out",
        ],
    )


if __name__ == "__main__":
    main()
