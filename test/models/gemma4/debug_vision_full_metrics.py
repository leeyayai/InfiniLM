#!/usr/bin/env python3
"""Reusable full-tensor comparison (MaxAbs / RelL2 / CosSim) for Vision Tower stages."""

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL = os.environ.get("GEMMA4_MODEL", "/data/models/gemma-4-E2B-it")
DUMP = os.environ.get("GEMMA4_DUMP_DIR", "/tmp/gemma4_blk0_dump")


def main():
    proc = AutoProcessor.from_pretrained(MODEL)
    img = Image.new("RGB", (256, 256), color=(220, 20, 20))
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "What color?"},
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

    model = (
        AutoModelForMultimodalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda:0")
        .eval()
    )

    pv = inp["pixel_values"].to("cuda:0", dtype=torch.bfloat16)
    pos = inp["image_position_ids"].to("cuda:0")
    valid = (pos[0] >= 0).all(dim=-1).cpu()

    cap = {}
    h_last = model.model.vision_tower.encoder.layers[-1].register_forward_hook(
        lambda m, i, o: cap.update(
            {"step3_layer_last": (o[0] if isinstance(o, tuple) else o)[0].float().cpu()}
        )
    )
    with torch.no_grad():
        vis_out = model.model.vision_tower(pv, pixel_position_ids=pos)
        pooled = vis_out.last_hidden_state.squeeze(0).float().cpu()
        proj = (
            model.model.embed_vision(vis_out.last_hidden_state).squeeze(0).float().cpu()
        )
    h_last.remove()

    cap["step4a_pooled_768"] = pooled
    cap["step4b_proj_1536"] = proj

    print(
        f"=== Full-Tensor Vision Stage Metrics (HF eager vs InfiniLM, dump={DUMP}) ==="
    )
    for tag in ["step3_layer_last", "step4a_pooled_768", "step4b_proj_1536"]:
        p = os.path.join(DUMP, f"lm_{tag}.bin")
        if not os.path.exists(p):
            print(f"[MISSING] {p} (run debug_vision_block0.py first to populate dump)")
            continue
        a = cap[tag]
        b = torch.from_numpy(np.fromfile(p, dtype=np.float32)).reshape_as(a)
        if tag == "step3_layer_last":
            a, b = a[valid], b[valid]
        diff = (a - b).abs()
        rel = diff.norm() / (a.norm() + 1e-12)
        cos = F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
        print(
            f"[FULL] {tag:18s} shape={str(list(a.shape)):12s} "
            f"MaxAbs={diff.max().item():.5f} | RelL2={rel.item():.6f} | CosSim={cos:.8f}"
        )


if __name__ == "__main__":
    main()
