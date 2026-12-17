#!/usr/bin/env python3
"""Unit tests for Gemma 4 config-driven geometry across E2B / E4B / 31B / 26B-A4B."""

import json
import os
import unittest


def _make_config(
    *,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    global_head_dim: int,
    sliding_window: int,
    num_kv_shared_layers: int = 0,
    use_double_wide_mlp: bool = False,
    attention_k_eq_v: bool = False,
    num_global_kv_heads: int | None = None,
    ple_dim: int = 0,
    enable_moe_block: bool = False,
    full_stride: int = 5,
):
    layer_types = [
        "full_attention" if (i + 1) % full_stride == 0 else "sliding_attention"
        for i in range(num_layers)
    ]
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "dtype": "bfloat16",
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "gemma4_text",
            "dtype": "bfloat16",
            "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_q_heads,
            "num_key_value_heads": num_kv_heads,
            "num_global_key_value_heads": num_global_kv_heads,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "hidden_size_per_layer_input": ple_dim,
            "max_position_embeddings": 131072,
            "sliding_window": sliding_window,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "attention_bias": False,
            "attention_k_eq_v": attention_k_eq_v,
            "use_double_wide_mlp": use_double_wide_mlp,
            "num_kv_shared_layers": num_kv_shared_layers,
            "enable_moe_block": enable_moe_block,
            "layer_types": layer_types,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25,
                },
            },
        },
    }


class TestGemma4Config(unittest.TestCase):
    def test_e2b_real_config_if_present(self):
        cfg_path = "/data/models/gemma-4-E2B-it/config.json"
        if not os.path.exists(cfg_path):
            self.skipTest(f"{cfg_path} not present")
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.assertEqual(raw["model_type"], "gemma4")
        tc = raw["text_config"]
        self.assertEqual(tc["num_hidden_layers"], 35)
        self.assertEqual(tc["num_kv_shared_layers"], 20)
        self.assertEqual(tc["head_dim"], 256)
        self.assertEqual(tc["global_head_dim"], 512)
        self.assertEqual(tc["hidden_size_per_layer_input"], 256)
        self.assertTrue(tc["use_double_wide_mlp"])

    def test_config_validation_all_four_sizes(self):
        variants = {
            "E2B": _make_config(
                num_layers=35,
                hidden_size=1536,
                intermediate_size=6144,
                num_q_heads=8,
                num_kv_heads=1,
                head_dim=256,
                global_head_dim=512,
                sliding_window=512,
                num_kv_shared_layers=20,
                use_double_wide_mlp=True,
                ple_dim=256,
                full_stride=5,
            ),
            "E4B": _make_config(
                num_layers=42,
                hidden_size=2560,
                intermediate_size=10240,
                num_q_heads=8,
                num_kv_heads=2,
                head_dim=256,
                global_head_dim=512,
                sliding_window=512,
                num_kv_shared_layers=18,
                use_double_wide_mlp=False,
                ple_dim=256,
                full_stride=6,
            ),
            "31B": _make_config(
                num_layers=60,
                hidden_size=5376,
                intermediate_size=21504,
                num_q_heads=32,
                num_kv_heads=16,
                head_dim=256,
                global_head_dim=512,
                sliding_window=1024,
                attention_k_eq_v=True,
                num_global_kv_heads=4,
                ple_dim=0,
                full_stride=6,
            ),
            "26B-A4B": _make_config(
                num_layers=30,
                hidden_size=2816,
                intermediate_size=2112,
                num_q_heads=16,
                num_kv_heads=8,
                head_dim=256,
                global_head_dim=512,
                sliding_window=1024,
                attention_k_eq_v=True,
                num_global_kv_heads=2,
                ple_dim=0,
                enable_moe_block=True,
                full_stride=6,
            ),
        }
        for name, cfg in variants.items():
            with self.subTest(variant=name):
                tc = cfg["text_config"]
                self.assertEqual(len(tc["layer_types"]), tc["num_hidden_layers"])
                self.assertLess(tc["num_kv_shared_layers"], tc["num_hidden_layers"])
                self.assertGreater(tc["sliding_window"], 0)


if __name__ == "__main__":
    unittest.main()
