#!/usr/bin/env python3
"""Idempotent Phase 3 patcher for /data/InfiniLM:
  1. 31B / 26B-A4B bidirectional vision mask (sliding_attention only, matching HF create_masks_for_vision_model)
  2. 26B-A4B native MoE (Gemma4TextRouter + Gemma4TextExperts + parallel Dense/MoE DecoderLayer)
"""
from pathlib import Path

ROOT = Path("/data/InfiniLM")
G4 = ROOT / "csrc/models/gemma4"


def patch_gemma4_config_hpp():
    p = G4 / "gemma4_config.hpp"
    s = p.read_text(encoding="utf-8")
    if "moe_intermediate_size" in s:
        print("[skip] gemma4_config.hpp already patched")
        return

    anchor = "    bool enable_moe_block = false;"
    assert anchor in s, "enable_moe_block anchor not found in gemma4_config.hpp"
    extra = """    bool enable_moe_block = false;
    size_t num_experts = 0;
    size_t top_k_experts = 0;
    size_t moe_intermediate_size = 0;"""
    s = s.replace(anchor, extra, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_config.hpp")


def patch_gemma4_config_cpp():
    p = G4 / "gemma4_config.cpp"
    s = p.read_text(encoding="utf-8")
    if "moe_intermediate_size" in s:
        print("[skip] gemma4_config.cpp already patched")
        return

    anchor = '    cfg.enable_moe_block = get_or_null<bool>(text, "enable_moe_block", false);'
    assert anchor in s, "enable_moe_block anchor not found in gemma4_config.cpp"
    extra = (
        anchor
        + '\n    cfg.num_experts = get_or_null<size_t>(text, "num_experts", 0);'
        + '\n    cfg.top_k_experts = get_or_null<size_t>(text, "top_k_experts", 0);'
        + '\n    cfg.moe_intermediate_size = get_or_null<size_t>(text, "moe_intermediate_size", 0);'
    )
    s = s.replace(anchor, extra, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_config.cpp")


def patch_gemma4_attention_hpp():
    p = G4 / "gemma4_attention.hpp"
    s = p.read_text(encoding="utf-8")
    if "sliding_vision_mask" in s:
        print("[skip] gemma4_attention.hpp already patched")
        return

    # Patch forward() declaration
    old_fwd = """    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context,
        SharedKVMap &shared_kv) const;"""
    new_fwd = """    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context,
        SharedKVMap &shared_kv,
        const infinilm::runtime::Tensor &sliding_vision_mask = {}) const;"""
    assert old_fwd in s, "forward() anchor not found in gemma4_attention.hpp"
    s = s.replace(old_fwd, new_fwd, 1)

    # Patch forward_static_native_() declaration if present in header
    old_static = """    infinilm::runtime::Tensor forward_static_native_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_rope,
        const infinilm::runtime::Tensor &k_rope,
        const infinilm::runtime::Tensor &v_normed,
        infinilm::global_state::ForwardContext &forward_context) const;"""
    new_static = """    infinilm::runtime::Tensor forward_static_native_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_rope,
        const infinilm::runtime::Tensor &k_rope,
        const infinilm::runtime::Tensor &v_normed,
        infinilm::global_state::ForwardContext &forward_context,
        const infinilm::runtime::Tensor &sliding_vision_mask = {}) const;"""
    if old_static in s:
        s = s.replace(old_static, new_static, 1)

    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_attention.hpp")


def patch_gemma4_attention_cpp():
    p = G4 / "gemma4_attention.cpp"
    s = p.read_text(encoding="utf-8")
    if "sliding_vision_mask" in s:
        print("[skip] gemma4_attention.cpp already patched")
        return

    # 1. Update forward_static_native_ signature
    old_sig = """infinilm::runtime::Tensor Gemma4TextAttention::forward_static_native_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q_rope,
    const infinilm::runtime::Tensor &k_rope,
    const infinilm::runtime::Tensor &v_normed,
    infinilm::global_state::ForwardContext &forward_context) const {"""
    new_sig = """infinilm::runtime::Tensor Gemma4TextAttention::forward_static_native_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q_rope,
    const infinilm::runtime::Tensor &k_rope,
    const infinilm::runtime::Tensor &v_normed,
    infinilm::global_state::ForwardContext &forward_context,
    const infinilm::runtime::Tensor &sliding_vision_mask) const {"""
    assert old_sig in s, "forward_static_native_ signature not found in gemma4_attention.cpp"
    s = s.replace(old_sig, new_sig, 1)

    # 2. Apply sliding_vision_mask on sliding layers during prefill (HF create_masks_for_vision_model:
    #    full_attention = causal only; sliding_attention = AND(sliding_window, OR(causal, blockwise)))
    old_mask_block = """    if (seq_len > 1) {
        const int64_t rows = static_cast<int64_t>(seq_len);"""
    new_mask_block = """    if (seq_len > 1 && is_sliding_ && sliding_vision_mask) {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, policy, infini::ops::Add::DefaultConfig(dev_type),
            scores_3d, sliding_vision_mask, 1.0, scores_3d);
    } else if (seq_len > 1) {
        const int64_t rows = static_cast<int64_t>(seq_len);"""
    assert old_mask_block in s, "prefill mask block anchor not found in gemma4_attention.cpp"
    s = s.replace(old_mask_block, new_mask_block, 1)

    # 3. Update forward() signature and call site
    old_fwd = """infinilm::runtime::Tensor Gemma4TextAttention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context,
    SharedKVMap &shared_kv) const {"""
    new_fwd = """infinilm::runtime::Tensor Gemma4TextAttention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context,
    SharedKVMap &shared_kv,
    const infinilm::runtime::Tensor &sliding_vision_mask) const {"""
    assert old_fwd in s, "forward() definition not found in gemma4_attention.cpp"
    s = s.replace(old_fwd, new_fwd, 1)

    old_call = "attn_out = forward_static_native_(runtime, q_reshaped, k_reshaped, v_reshaped, forward_context);"
    new_call = "attn_out = forward_static_native_(runtime, q_reshaped, k_reshaped, v_reshaped, forward_context, sliding_vision_mask);"
    assert old_call in s, "forward_static_native_ call site not found in gemma4_attention.cpp"
    s = s.replace(old_call, new_call, 1)

    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_attention.cpp")


def patch_gemma4_text_hpp():
    p = G4 / "gemma4_text.hpp"
    s = p.read_text(encoding="utf-8")
    if "gemma4_moe.hpp" in s:
        print("[skip] gemma4_text.hpp already patched")
        return

    s = s.replace('#include "gemma4_config.hpp"\n', '#include "gemma4_config.hpp"\n#include "gemma4_moe.hpp"\n', 1)

    old_layer_fwd = """    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &per_layer_input,
        infinilm::global_state::ForwardContext &forward_context,
        SharedKVMap &shared_kv) const;"""
    new_layer_fwd = """    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &per_layer_input,
        infinilm::global_state::ForwardContext &forward_context,
        SharedKVMap &shared_kv,
        const infinilm::runtime::Tensor &sliding_vision_mask = {}) const;"""
    assert old_layer_fwd in s, "DecoderLayer::forward not found in gemma4_text.hpp"
    s = s.replace(old_layer_fwd, new_layer_fwd, 1)

    old_layer_members = "    infinilm::weights::Weight layer_scalar_;"
    new_layer_members = """    // Optional MoE branch (26B-A4B)
    bool enable_moe_block_ = false;
    std::shared_ptr<Gemma4TextRouter> router_;
    std::shared_ptr<Gemma4TextExperts> experts_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_1_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_2_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_2_;

    infinilm::weights::Weight layer_scalar_;"""
    assert old_layer_members in s, "layer_scalar_ anchor not found in gemma4_text.hpp"
    s = s.replace(old_layer_members, new_layer_members, 1)

    old_ffe = """    infinilm::runtime::Tensor forward_from_embeddings(
        const infinilm::InfinilmModel::Input &input,
        const infinilm::runtime::Tensor &inputs_embeds,
        const infinilm::runtime::Tensor &per_layer_inputs,
        infinilm::global_state::ForwardContext &forward_context) const;"""
    new_ffe = """    infinilm::runtime::Tensor forward_from_embeddings(
        const infinilm::InfinilmModel::Input &input,
        const infinilm::runtime::Tensor &inputs_embeds,
        const infinilm::runtime::Tensor &per_layer_inputs,
        infinilm::global_state::ForwardContext &forward_context,
        const infinilm::runtime::Tensor &sliding_vision_mask = {}) const;"""
    assert old_ffe in s, "forward_from_embeddings not found in gemma4_text.hpp"
    s = s.replace(old_ffe, new_ffe, 1)

    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_text.hpp")


def patch_gemma4_text_cpp():
    p = G4 / "gemma4_text.cpp"
    s = p.read_text(encoding="utf-8")
    if "enable_moe_block_" in s:
        print("[skip] gemma4_text.cpp already patched")
        return

    # 1. Init enable_moe_block_ and bind MoE children in Gemma4TextDecoderLayer ctor
    old_init = ": hidden_size_per_layer_input_(cfg.hidden_size_per_layer_input) {"
    new_init = ": hidden_size_per_layer_input_(cfg.hidden_size_per_layer_input),\n      enable_moe_block_(cfg.enable_moe_block) {"
    assert old_init in s, "DecoderLayer ctor init not found in gemma4_text.cpp"
    s = s.replace(old_init, new_init, 1)

    old_scalar_bind = '    layer_scalar_ = infinilm::weights::Weight(runtime, {1}, dtype);'
    moe_bind = """    if (enable_moe_block_) {
        router_ = this->bind_child(
            "router",
            std::make_shared<Gemma4TextRouter>(runtime, cfg));
        experts_ = this->bind_child(
            "experts",
            std::make_shared<Gemma4TextExperts>(runtime, cfg));
        post_feedforward_layernorm_1_ = this->bind_child(
            "post_feedforward_layernorm_1",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));
        pre_feedforward_layernorm_2_ = this->bind_child(
            "pre_feedforward_layernorm_2",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));
        post_feedforward_layernorm_2_ = this->bind_child(
            "post_feedforward_layernorm_2",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));
    }

"""
    assert old_scalar_bind in s, "layer_scalar_ bind anchor not found in gemma4_text.cpp"
    s = s.replace(old_scalar_bind, moe_bind + old_scalar_bind, 1)

    # 2. Update Gemma4TextDecoderLayer::forward signature + attention call + MoE parallel branch
    old_lfwd = """infinilm::runtime::Tensor Gemma4TextDecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &per_layer_input,
    infinilm::global_state::ForwardContext &forward_context,
    SharedKVMap &shared_kv) const {"""
    new_lfwd = """infinilm::runtime::Tensor Gemma4TextDecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &per_layer_input,
    infinilm::global_state::ForwardContext &forward_context,
    SharedKVMap &shared_kv,
    const infinilm::runtime::Tensor &sliding_vision_mask) const {"""
    assert old_lfwd in s, "DecoderLayer::forward def not found in gemma4_text.cpp"
    s = s.replace(old_lfwd, new_lfwd, 1)

    old_attn_call = "h = self_attn_->forward(positions, h, forward_context, shared_kv);"
    new_attn_call = "h = self_attn_->forward(positions, h, forward_context, shared_kv, sliding_vision_mask);"
    assert old_attn_call in s, "self_attn_->forward call not found in gemma4_text.cpp"
    s = s.replace(old_attn_call, new_attn_call, 1)

    old_ffw = """    // 2. Feed-forward block
    residual = out;
    h = pre_feedforward_layernorm_->forward(runtime, out);
    h = mlp_->forward(runtime, h);
    h = post_feedforward_layernorm_->forward(runtime, h);
    out = ops::op_add(runtime, residual, h);"""
    new_ffw = """    // 2. Feed-forward block (Dense MLP, plus parallel MoE branch when enabled)
    residual = out;
    h = pre_feedforward_layernorm_->forward(runtime, out);
    h = mlp_->forward(runtime, h);
    if (enable_moe_block_) {
        auto h1 = post_feedforward_layernorm_1_->forward(runtime, h);
        const auto res_shape = residual->shape();
        const size_t hidden_dim = res_shape.back();
        const size_t total_tokens = residual->numel() / hidden_dim;
        auto res_flat = (residual->is_contiguous() ? residual : residual->contiguous(runtime))
                            ->view({total_tokens, hidden_dim});
        auto [topk_w, topk_i, expert_scale] = router_->forward(runtime, res_flat);
        auto h2_in = pre_feedforward_layernorm_2_->forward(runtime, res_flat);
        auto h2 = experts_->forward(runtime, h2_in, topk_i, topk_w, expert_scale);
        h2 = h2->view(res_shape);
        h2 = post_feedforward_layernorm_2_->forward(runtime, h2);
        h = ops::op_add(runtime, h1, h2);
    }
    h = post_feedforward_layernorm_->forward(runtime, h);
    out = ops::op_add(runtime, residual, h);"""
    assert old_ffw in s, "feed-forward block anchor not found in gemma4_text.cpp"
    s = s.replace(old_ffw, new_ffw, 1)

    # 3. Pass sliding_vision_mask through forward_from_embeddings -> layers_[i]->forward
    old_ffe = """infinilm::runtime::Tensor Gemma4TextModel::forward_from_embeddings(
    const infinilm::InfinilmModel::Input &input,
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &per_layer_inputs,
    infinilm::global_state::ForwardContext &forward_context) const {"""
    new_ffe = """infinilm::runtime::Tensor Gemma4TextModel::forward_from_embeddings(
    const infinilm::InfinilmModel::Input &input,
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &per_layer_inputs,
    infinilm::global_state::ForwardContext &forward_context,
    const infinilm::runtime::Tensor &sliding_vision_mask) const {"""
    assert old_ffe in s, "forward_from_embeddings def not found in gemma4_text.cpp"
    s = s.replace(old_ffe, new_ffe, 1)

    old_loop_call = "hidden_states = layers_[i]->forward(positions, hidden_states, layer_ple, forward_context, shared_kv);"
    new_loop_call = "hidden_states = layers_[i]->forward(positions, hidden_states, layer_ple, forward_context, shared_kv, sliding_vision_mask);"
    # Replace inside forward_from_embeddings (the last occurrence, or all occurrences where sliding_vision_mask is in scope)
    idx_ffe = s.find("Gemma4TextModel::forward_from_embeddings(")
    assert idx_ffe != -1
    head, tail = s[:idx_ffe], s[idx_ffe:]
    assert old_loop_call in tail, "layers_[i]->forward not found inside forward_from_embeddings"
    tail = tail.replace(old_loop_call, new_loop_call, 1)
    s = head + tail

    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_text.cpp")


def patch_gemma4_for_conditional_generation_cpp():
    p = G4 / "gemma4_for_conditional_generation.cpp"
    s = p.read_text(encoding="utf-8")

    # 1. Remove old enable_moe_block unsupported guard if present
    lines = s.splitlines(keepends=True)
    new_lines = []
    skip = 0
    removed_guard = False
    for i, line in enumerate(lines):
        if skip > 0:
            skip -= 1
            continue
        if "if (cfg_.enable_moe_block)" in line or "if (cfg.enable_moe_block)" in line:
            # Skip the 3-4 line throw block
            j = i
            while j < len(lines) and "}" not in lines[j]:
                j += 1
            skip = j - i
            removed_guard = True
            continue
        new_lines.append(line)
    if removed_guard:
        s = "".join(new_lines)
        print("[ok] removed old enable_moe_block throw guard in gemma4_for_conditional_generation.cpp")

    # 2. Build sliding_vision_mask when use_bidirectional_attention == "vision" and has_images
    if "sliding_vision_mask" not in s:
        if "#include <limits>" not in s:
            s = s.replace("#include <algorithm>\n", "#include <algorithm>\n#include <cmath>\n#include <limits>\n", 1)

        old_ret = "    return language_model_->forward_from_embeddings(input, inputs_embeds, per_layer_inputs, forward_context);"
        assert old_ret in s, "forward_from_embeddings call not found in gemma4_for_conditional_generation.cpp"

        mask_code = """    // 4. Optional bidirectional vision mask for sliding_attention layers (31B / 26B-A4B):
    //    HF create_masks_for_vision_model:
    //      full_attention    -> causal only (no bidirectional)
    //      sliding_attention -> AND(sliding_window, OR(causal, blockwise))
    infinilm::runtime::Tensor sliding_vision_mask;
    if (has_images && cfg_.use_bidirectional_attention == "vision" && seq_len > 1 && !image_spans.empty()) {
        size_t cache_pos = 0;
        const auto &meta = forward_context.attention_metadata();
        if (meta.static_prefill_host) {
            cache_pos = meta.static_prefill_host->cache_position;
        }
        const size_t total_seq_len = cache_pos + seq_len;
        std::vector<int32_t> block_ids(total_seq_len, -1);
        for (size_t b = 0; b < image_spans.size(); ++b) {
            const size_t st = cache_pos + image_spans[b].first;
            const size_t ed = std::min(total_seq_len, cache_pos + image_spans[b].second);
            for (size_t p = st; p < ed; ++p) {
                block_ids[p] = static_cast<int32_t>(b);
            }
        }
        const int64_t win = cfg_.sliding_window;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const size_t mask_elems = seq_len * total_seq_len;
        auto mask_dev = infinilm::runtime::Tensor::empty(runtime, {seq_len, total_seq_len}, cfg_.dtype);
        auto fill_mask = [&](auto *buf, auto cast_fn) {
            for (size_t q = 0; q < seq_len; ++q) {
                const int64_t q_pos = static_cast<int64_t>(cache_pos + q);
                const int32_t q_blk = block_ids[static_cast<size_t>(q_pos)];
                for (size_t k = 0; k < total_seq_len; ++k) {
                    const int64_t k_pos = static_cast<int64_t>(k);
                    const bool causal = (k_pos <= q_pos);
                    const bool same_blk = (q_blk >= 0 && block_ids[k] == q_blk);
                    const bool in_win = (std::abs(q_pos - k_pos) < win);
                    const bool allow = in_win && (causal || same_blk);
                    buf[q * total_seq_len + k] = cast_fn(allow ? 0.0f : neg_inf);
                }
            }
        };
        if (cfg_.dtype == infinilm::runtime::DataType::kBFloat16) {
            std::vector<bf16_t> buf(mask_elems);
            fill_mask(buf.data(), [](float v) { return ::utils::cast<bf16_t, float>(v); });
            auto src = infinilm::runtime::Tensor::from_blob(buf.data(), {seq_len, total_seq_len}, cfg_.dtype, cpu);
            mask_dev->copy_from(runtime, src);
        } else if (cfg_.dtype == infinilm::runtime::DataType::kFloat16) {
            std::vector<fp16_t> buf(mask_elems);
            fill_mask(buf.data(), [](float v) { return ::utils::cast<fp16_t, float>(v); });
            auto src = infinilm::runtime::Tensor::from_blob(buf.data(), {seq_len, total_seq_len}, cfg_.dtype, cpu);
            mask_dev->copy_from(runtime, src);
        } else {
            std::vector<float> buf(mask_elems);
            fill_mask(buf.data(), [](float v) { return v; });
            auto src = infinilm::runtime::Tensor::from_blob(buf.data(), {seq_len, total_seq_len}, cfg_.dtype, cpu);
            mask_dev->copy_from(runtime, src);
        }
        runtime.syncStream();
        sliding_vision_mask = std::move(mask_dev);
    }

    return language_model_->forward_from_embeddings(
        input, inputs_embeds, per_layer_inputs, forward_context, sliding_vision_mask);"""
        s = s.replace(old_ret, mask_code, 1)
        print("[ok] patched sliding_vision_mask in gemma4_for_conditional_generation.cpp")
    else:
        print("[skip] sliding_vision_mask already present in gemma4_for_conditional_generation.cpp")

    p.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    patch_gemma4_config_hpp()
    patch_gemma4_config_cpp()
    patch_gemma4_attention_hpp()
    patch_gemma4_attention_cpp()
    patch_gemma4_text_hpp()
    patch_gemma4_text_cpp()
    patch_gemma4_for_conditional_generation_cpp()
    print("[done] Phase 3 patches applied cleanly.")
