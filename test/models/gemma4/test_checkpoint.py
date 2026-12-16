#!/usr/bin/env python3
"""Checkpoint loading & state_dict completeness test for Gemma 4 on InfiniLM (MetaX)."""
import argparse
import os
import unittest

from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


MODEL_DIR = os.environ.get("GEMMA4_MODEL_DIR", "/data/models/gemma-4-E2B-it")


class TestGemma4Checkpoint(unittest.TestCase):
    def test_load_e2b_checkpoint_strict(self):
        if not os.path.isdir(MODEL_DIR):
            self.skipTest(f"Model directory not found: {MODEL_DIR}")
        device = infinicore.device("metax", 0)
        engine = InferEngine(
            MODEL_DIR,
            device=device,
            distributed_config=DistConfig(1),
        )
        # Strict text+PLE+lm_head loading (skips unused KV-shared and unattached tower keys)
        load_model_state_dict_by_file(engine, MODEL_DIR, dtype=infinicore.bfloat16)
        # Verify heterogeneous KV cache allocation (256/512 + 20 shared-layer aliases)
        engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=2048))


if __name__ == "__main__":
    unittest.main()
