#!/usr/bin/env python3
"""Reusable Layer-0 sub-block comparison (ffw1 / attn / lconv1d / ffw2) for Audio Tower."""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoModelForMultimodalLM, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_audio_infer import torch_to_infinicore

MODEL = os.environ.get("GEMMA4_MODEL", "/data/models/gemma-4-E2B-it")
DUMP = os.environ.get("GEMMA4_AUDIO_DUMP_DIR", "/tmp/gemma4_audio_dump")


def main():
    os.makedirs(DUMP, exist_ok=True)
    os.environ["GEMMA4_AUDIO_DUMP_DIR"] = DUMP
    os.environ["GEMMA4_AUDIO_L0_DUMP"] = "1"

    proc = AutoProcessor.from_pretrained(MODEL)
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    wav = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": wav},
                {
                    "type": "text",
                    "text": "Describe what you hear in one short sentence.",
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

    model = (
        AutoModelForMultimodalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda:0")
        .eval()
    )

    l0 = model.model.audio_tower.layers[0]
    cap = {}
    hooks = [
        l0.feed_forward1.register_forward_hook(
            lambda m, i, o: cap.update({"l0_ffw1": o[0].float().cpu()})
        ),
        l0.self_attn.register_forward_hook(
            lambda m, i, o: cap.update({"l0_attn_raw": o[0][0].float().cpu()})
        ),
        l0.lconv1d.register_forward_hook(
            lambda m, i, o: cap.update({"l0_lconv": o[0].float().cpu()})
        ),
        l0.feed_forward2.register_forward_hook(
            lambda m, i, o: cap.update({"l0_ffw2": o[0].float().cpu()})
        ),
        l0.register_forward_hook(
            lambda m, i, o: cap.update(
                {"layer0": (o[0] if isinstance(o, tuple) else o)[0].float().cpu()}
            )
        ),
    ]
    with torch.no_grad():
        feat = inp["input_features"].to("cuda:0", dtype=torch.bfloat16)
        mask = inp["input_features_mask"].to("cuda:0")
        model.model.audio_tower(feat, attention_mask=mask)
    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()

    dev = infinicore.device("metax", 0)
    engine = InferEngine(MODEL, device=dev, distributed_config=DistConfig(1))
    load_model_state_dict_by_file(engine, MODEL, dtype=infinicore.bfloat16)
    ids_list = inp["input_ids"][0].tolist()
    input_ids_ic = infinicore.from_list([ids_list], dtype=infinicore.int64)
    feat_all = inp["input_features"].to(torch.bfloat16)
    mask_all = inp["input_features_mask"].to(torch.int64)
    feat_list = [
        torch_to_infinicore(feat_all[i], infinicore.bfloat16, dev)
        for i in range(feat_all.shape[0])
    ]
    mask_list = [
        torch_to_infinicore(mask_all[i], infinicore.int64, dev)
        for i in range(mask_all.shape[0])
    ]

    engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=2048))
    engine.generate(
        input_ids_ic,
        GenerationConfig(max_new_tokens=1, temperature=0.0, top_k=1, top_p=1.0),
        input_features=feat_list,
        input_features_mask=mask_list,
    )

    print("\n=== Audio Layer 0 Sub-Block Metrics (HF eager vs InfiniLM) ===")
    for tag in ["l0_ffw1", "l0_attn_raw", "l0_lconv", "l0_ffw2", "layer0"]:
        a = cap[tag]
        b = torch.from_numpy(
            np.fromfile(f"{DUMP}/lm_audio_{tag}.bin", dtype=np.float32)
        ).reshape_as(a)
        diff = (a - b).abs()
        rel = diff.norm() / (a.norm() + 1e-12)
        cos = F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
        print(
            f"[L0] {tag:12s} MaxAbs={diff.max().item():.5f} | RelL2={rel.item():.6f} | CosSim={cos:.8f}"
        )


if __name__ == "__main__":
    main()
