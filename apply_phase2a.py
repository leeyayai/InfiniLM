#!/usr/bin/env python3
"""Idempotent Phase 2A (Vision) patcher for /data/InfiniLM/csrc/models/gemma4/."""
from pathlib import Path

ROOT = Path("/data/InfiniLM/csrc/models/gemma4")


def patch_gemma4_config_hpp():
    p = ROOT / "gemma4_config.hpp"
    s = p.read_text(encoding="utf-8")
    if "struct Gemma4VisionParsedConfig" in s:
        print("[skip] gemma4_config.hpp already patched")
        return

    anchor = "    bool enable_moe_block = false;\n    size_t num_kv_shared_layers = 0;"
    assert anchor in s, "anchor not found in gemma4_config.hpp"
    s = s.replace(
        anchor,
        anchor
        + "\n    int64_t pad_token_id = 0;"
        + "\n    int64_t image_token_id = 258880;"
        + "\n    int64_t audio_token_id = 258881;"
        + "\n    int64_t video_token_id = 258884;"
        + "\n    std::string use_bidirectional_attention;",
        1,
    )

    vision_struct = """
struct Gemma4VisionParsedConfig {
    bool enabled = false;
    size_t hidden_size = 768;
    size_t intermediate_size = 3072;
    size_t num_hidden_layers = 16;
    size_t num_attention_heads = 12;
    size_t num_key_value_heads = 12;
    size_t head_dim = 64;
    size_t patch_size = 16;
    size_t pooling_kernel_size = 3;
    size_t position_embedding_size = 10240;
    double rms_norm_eps = 1e-6;
    double rope_theta = 100.0;
    bool standardize = false;
    bool use_clipped_linears = false;
    infinilm::runtime::DataType dtype = infinilm::runtime::DataType::kBFloat16;
};

Gemma4VisionParsedConfig parse_gemma4_vision_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &config);
"""
    anchor2 = "Gemma4TextParsedConfig parse_gemma4_text_config("
    assert anchor2 in s, "parse_gemma4_text_config anchor not found"
    s = s.replace(anchor2, vision_struct + "\n" + anchor2, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_config.hpp")


def patch_gemma4_config_cpp():
    p = ROOT / "gemma4_config.cpp"
    s = p.read_text(encoding="utf-8")
    if "parse_gemma4_vision_config" in s:
        print("[skip] gemma4_config.cpp already patched")
        return

    anchor = "    cfg.num_kv_shared_layers = get_or_null<size_t>(text, \"num_kv_shared_layers\", 0);"
    assert anchor in s, "anchor not found in gemma4_config.cpp"
    s = s.replace(
        anchor,
        anchor
        + '\n    cfg.pad_token_id = get_or_null<int64_t>(text, "pad_token_id", 0);'
        + '\n    cfg.image_token_id = get_or_null<int64_t>(root, "image_token_id", 258880);'
        + '\n    cfg.audio_token_id = get_or_null<int64_t>(root, "audio_token_id", 258881);'
        + '\n    cfg.video_token_id = get_or_null<int64_t>(root, "video_token_id", 258884);'
        + '\n    cfg.use_bidirectional_attention = get_or_null<std::string>(text, "use_bidirectional_attention", "");',
        1,
    )

    vision_fn = """
Gemma4VisionParsedConfig parse_gemma4_vision_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    Gemma4VisionParsedConfig cfg;
    if (!config) {
        return cfg;
    }
    const auto &root = config->get_config_json();
    if (!root.contains("vision_config") || !root.at("vision_config").is_object()) {
        return cfg;
    }
    const auto &vc = root.at("vision_config");
    cfg.enabled = true;
    cfg.hidden_size = get_or_null<size_t>(vc, "hidden_size", 768);
    cfg.intermediate_size = get_or_null<size_t>(vc, "intermediate_size", 3072);
    cfg.num_hidden_layers = get_or_null<size_t>(vc, "num_hidden_layers", 16);
    cfg.num_attention_heads = get_or_null<size_t>(vc, "num_attention_heads", 12);
    cfg.num_key_value_heads = get_or_null<size_t>(vc, "num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim = get_or_null<size_t>(vc, "head_dim", cfg.hidden_size / cfg.num_attention_heads);
    cfg.patch_size = get_or_null<size_t>(vc, "patch_size", 16);
    cfg.pooling_kernel_size = get_or_null<size_t>(vc, "pooling_kernel_size", 3);
    cfg.position_embedding_size = get_or_null<size_t>(vc, "position_embedding_size", 10240);
    cfg.rms_norm_eps = get_or_null<double>(vc, "rms_norm_eps", 1e-6);
    cfg.standardize = get_or_null<bool>(vc, "standardize", false);
    cfg.use_clipped_linears = get_or_null<bool>(vc, "use_clipped_linears", false);
    if (vc.contains("rope_parameters") && vc.at("rope_parameters").is_object()) {
        cfg.rope_theta = get_or_null<double>(vc.at("rope_parameters"), "rope_theta", 100.0);
    } else {
        cfg.rope_theta = get_or_null<double>(vc, "rope_theta", 100.0);
    }
    cfg.dtype = config->get_dtype();
    return cfg;
}
"""
    anchor2 = "std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_text_model_config("
    assert anchor2 in s, "create_gemma4_text_model_config anchor not found"
    s = s.replace(anchor2, vision_fn + "\n" + anchor2, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_config.cpp")


def patch_gemma4_ops_hpp():
    p = ROOT / "gemma4_ops.hpp"
    s = p.read_text(encoding="utf-8")
    if "op_clamp(" in s:
        print("[skip] gemma4_ops.hpp already patched")
        return

    extra_includes = "#include <cstdint>\n#include <cstring>\n"
    if "#include <cstring>" not in s:
        s = s.replace("#include <stdexcept>\n", "#include <stdexcept>\n" + extra_includes, 1)

    extra_ops = """
inline infinilm::runtime::Tensor op_relu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Relu>(
        runtime, infini::ops::Relu::DefaultConfig(runtime.device().type()), x, out);
    return out;
}

// Pure-GPU clamp using native Add + ReLU:
//   max(x, lo) = relu(x - lo) + lo
//   min(y, hi) = y - relu(y - hi)
inline infinilm::runtime::Tensor op_clamp(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &lo_1d,
    const infinilm::runtime::Tensor &hi_1d) {
    auto y = x;
    if (lo_1d) {
        auto d = op_add(runtime, y, lo_1d, -1.0);
        auto r = op_relu(runtime, d);
        y = op_add(runtime, r, lo_1d, 1.0);
    }
    if (hi_1d) {
        auto d = op_add(runtime, y, hi_1d, -1.0);
        auto r = op_relu(runtime, d);
        y = op_add(runtime, y, r, -1.0);
    }
    return y;
}

// Reads a single scalar weight tensor (1 element, 0-D or 1-D) to host float
// for control-plane finiteness checks (e.g. ClippableLinear bounds).
inline float read_scalar_float(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &t) {
    if (!t || t->numel() != 1) {
        throw std::invalid_argument("read_scalar_float requires a 1-element tensor");
    }
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    const auto copy_bytes = [&](void *dst, size_t nbytes) {
        if (t->device() == cpu) {
            std::memcpy(dst, t->data(), nbytes);
        } else {
            runtime.memcpyD2H(dst, t->data(), nbytes);
            runtime.syncStream();
        }
    };
    if (t->dtype() == infinilm::runtime::DataType::kFloat32) {
        float val = 0.0f;
        copy_bytes(&val, sizeof(float));
        return val;
    }
    if (t->dtype() == infinilm::runtime::DataType::kBFloat16) {
        uint16_t bits = 0;
        copy_bytes(&bits, sizeof(uint16_t));
        uint32_t u32 = static_cast<uint32_t>(bits) << 16;
        float val = 0.0f;
        std::memcpy(&val, &u32, sizeof(float));
        return val;
    }
    if (t->dtype() == infinilm::runtime::DataType::kFloat16) {
        fp16_t raw{};
        copy_bytes(&raw, sizeof(fp16_t));
        return ::utils::cast<float, fp16_t>(raw);
    }
    throw std::invalid_argument("read_scalar_float unsupported dtype");
}
"""
    anchor = "} // namespace infinilm::models::gemma4::ops"
    assert anchor in s, "closing namespace not found in gemma4_ops.hpp"
    s = s.replace(anchor, extra_ops + "\n" + anchor, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_ops.hpp")


def patch_gemma4_text_hpp():
    p = ROOT / "gemma4_text.hpp"
    s = p.read_text(encoding="utf-8")
    if "forward_from_embeddings" in s:
        print("[skip] gemma4_text.hpp already patched")
        return

    anchor = """    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const;"""
    assert anchor in s, "Gemma4TextModel::forward declaration not found"
    extra = """

    infinilm::runtime::Tensor embed_tokens_raw(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_ids) const;

    infinilm::runtime::Tensor embed_tokens_scaled(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_ids) const;

    infinilm::runtime::Tensor compute_per_layer_inputs(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &llm_input_ids,
        const infinilm::runtime::Tensor &llm_inputs_embeds) const;

    infinilm::runtime::Tensor forward_from_embeddings(
        const infinilm::InfinilmModel::Input &input,
        const infinilm::runtime::Tensor &inputs_embeds,
        const infinilm::runtime::Tensor &per_layer_inputs,
        infinilm::global_state::ForwardContext &forward_context) const;"""
    s = s.replace(anchor, anchor + extra, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_text.hpp")


def patch_gemma4_text_cpp():
    p = ROOT / "gemma4_text.cpp"
    s = p.read_text(encoding="utf-8")
    if "Gemma4TextModel::forward_from_embeddings" in s:
        print("[skip] gemma4_text.cpp already patched")
        return

    extra = """
infinilm::runtime::Tensor Gemma4TextModel::embed_tokens_raw(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids) const {
    return embed_tokens_->forward(runtime, input_ids);
}

infinilm::runtime::Tensor Gemma4TextModel::embed_tokens_scaled(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids) const {
    auto hidden_states = embed_tokens_->forward(runtime, input_ids);
    return ops::op_mul(runtime, hidden_states, embed_scale_);
}

infinilm::runtime::Tensor Gemma4TextModel::compute_per_layer_inputs(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &llm_input_ids,
    const infinilm::runtime::Tensor &llm_inputs_embeds) const {
    if (cfg_.hidden_size_per_layer_input == 0) {
        return {};
    }
    const auto hs_shape = llm_inputs_embeds->shape();
    const size_t batch_size = hs_shape[0];
    const size_t seq_len = hs_shape[1];

    auto ple_tok = embed_tokens_per_layer_->forward(runtime, llm_input_ids);
    ple_tok = ops::op_mul(runtime, ple_tok, ple_embed_scale_);
    ple_tok = ple_tok->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

    auto hs_mut = llm_inputs_embeds;
    auto ple_proj = per_layer_model_projection_->forward(runtime, hs_mut);
    ple_proj = ops::op_mul(runtime, ple_proj, ple_proj_scale_);
    // MetaX RmsNorm supports 2D/3D tensors only: flatten batch*seq to 3D then restore.
    ple_proj = ple_proj->view({batch_size * seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});
    ple_proj = per_layer_projection_norm_->forward(runtime, ple_proj);
    ple_proj = ple_proj->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

    return ops::op_mul(runtime, ops::op_add(runtime, ple_proj, ple_tok), ple_combine_scale_);
}

infinilm::runtime::Tensor Gemma4TextModel::forward_from_embeddings(
    const infinilm::InfinilmModel::Input &input,
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &per_layer_inputs,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.position_ids.has_value()) {
        throw std::invalid_argument("Gemma4TextModel::forward_from_embeddings requires position_ids");
    }
    const auto &positions = input.position_ids.value();
    auto hidden_states = inputs_embeds;
    const auto hs_shape = hidden_states->shape();
    const size_t batch_size = hs_shape[0];
    const size_t seq_len = hs_shape[1];

    SharedKVMap shared_kv;
    for (size_t i = 0; i < layers_.size(); ++i) {
        infinilm::runtime::Tensor layer_ple;
        if (cfg_.hidden_size_per_layer_input > 0) {
            layer_ple = per_layer_inputs->narrow({{2, i, 1}})->contiguous(runtime)->view(
                {batch_size, seq_len, cfg_.hidden_size_per_layer_input});
        }
        hidden_states = layers_[i]->forward(positions, hidden_states, layer_ple, forward_context, shared_kv);
    }
    return norm_->forward(runtime, hidden_states);
}
"""
    anchor = "} // namespace infinilm::models::gemma4"
    assert anchor in s, "closing namespace not found in gemma4_text.cpp"
    s = s.replace(anchor, extra + "\n" + anchor, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_text.cpp")


def patch_gemma4_for_conditional_generation_hpp():
    p = ROOT / "gemma4_for_conditional_generation.hpp"
    s = p.read_text(encoding="utf-8")
    if "vision_tower_" in s:
        print("[skip] gemma4_for_conditional_generation.hpp already patched")
        return

    if '#include "gemma4_vision.hpp"' not in s:
        s = s.replace('#include "gemma4_text.hpp"\n', '#include "gemma4_text.hpp"\n#include "gemma4_vision.hpp"\n', 1)

    anchor = "    std::shared_ptr<Gemma4TextModel> language_model_;"
    assert anchor in s, "language_model_ anchor not found"
    s = s.replace(
        anchor,
        "    Gemma4TextParsedConfig cfg_;\n"
        + anchor
        + "\n    std::shared_ptr<Gemma4VisionModel> vision_tower_;"
        + "\n    std::shared_ptr<Gemma4MultimodalEmbedder> embed_vision_;",
        1,
    )
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_for_conditional_generation.hpp")


def patch_gemma4_for_conditional_generation_cpp():
    p = ROOT / "gemma4_for_conditional_generation.cpp"
    s = p.read_text(encoding="utf-8")
    if "vision_tower_" in s:
        print("[skip] gemma4_for_conditional_generation.cpp already patched")
        return

    if "#include <cstring>" not in s:
        s = s.replace("#include <stdexcept>\n", "#include <cstring>\n#include <stdexcept>\n#include <vector>\n", 1)

    old_ctor_and_fwd = """Gemma4Model::Gemma4Model(
    infinilm::runtime::Runtime &runtime,
    const Gemma4TextParsedConfig &cfg,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend) {
    language_model_ = this->bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(runtime, cfg, model_config, rank_info, attention_backend));
}

infinilm::runtime::Tensor Gemma4Model::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    return language_model_->forward(input, forward_context);
}"""

    new_ctor_and_fwd = """Gemma4Model::Gemma4Model(
    infinilm::runtime::Runtime &runtime,
    const Gemma4TextParsedConfig &cfg,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend)
    : cfg_(cfg) {
    language_model_ = this->bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(runtime, cfg, model_config, rank_info, attention_backend));

    const auto vision_cfg = parse_gemma4_vision_config(model_config);
    if (vision_cfg.enabled) {
        vision_tower_ = this->bind_child(
            "vision_tower",
            std::make_shared<Gemma4VisionModel>(runtime, vision_cfg));
        embed_vision_ = this->bind_child(
            "embed_vision",
            std::make_shared<Gemma4MultimodalEmbedder>(
                runtime, vision_cfg.hidden_size, cfg.hidden_size, vision_cfg.rms_norm_eps, vision_cfg.dtype));
    }
}

infinilm::runtime::Tensor Gemma4Model::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    const bool has_images = input.pixel_values.has_value() && !input.pixel_values->empty();
    if (!has_images) {
        return language_model_->forward(input, forward_context);
    }

    if (!vision_tower_ || !embed_vision_) {
        throw std::runtime_error("Gemma4Model received pixel_values but vision_tower is not configured");
    }
    if (!input.input_ids.has_value()) {
        throw std::invalid_argument("Gemma4Model::forward requires input_ids");
    }
    if (!input.tgt_sizes.has_value() || input.tgt_sizes->size() != input.pixel_values->size()) {
        throw std::invalid_argument(
            "Gemma4Model::forward requires tgt_sizes (image_position_ids) matching pixel_values count");
    }

    auto &runtime = forward_context.require_runtime();
    const auto &input_ids = input.input_ids.value();
    if (input_ids->ndim() != 2 || input_ids->size(0) != 1) {
        throw std::invalid_argument("Gemma4Model multimodal prefill currently expects input_ids [1, seq_len]");
    }
    const size_t seq_len = input_ids->size(1);

    // Control-plane scan of input_ids to locate multimodal placeholders.
    auto ids_contig = input_ids->is_contiguous() ? input_ids : input_ids->contiguous(runtime);
    std::vector<int64_t> ids_host(seq_len);
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    if (ids_contig->device() == cpu) {
        std::memcpy(ids_host.data(), ids_contig->data(), ids_contig->nbytes());
    } else {
        runtime.memcpyD2H(ids_host.data(), ids_contig->data(), ids_contig->nbytes());
        runtime.syncStream();
    }

    std::vector<int64_t> llm_ids_host = ids_host;
    std::vector<std::pair<size_t, size_t>> image_spans;
    std::vector<std::pair<size_t, size_t>> mm_spans;
    size_t total_image_slots = 0;

    auto is_mm_token = [&](int64_t id) {
        return id == cfg_.image_token_id || id == cfg_.video_token_id || id == cfg_.audio_token_id;
    };

    for (size_t i = 0; i < seq_len;) {
        if (is_mm_token(ids_host[i])) {
            const size_t start = i;
            while (i < seq_len && is_mm_token(ids_host[i])) {
                llm_ids_host[i] = cfg_.pad_token_id;
                ++i;
            }
            mm_spans.emplace_back(start, i);
        } else {
            ++i;
        }
    }
    for (size_t i = 0; i < seq_len;) {
        if (ids_host[i] == cfg_.image_token_id) {
            const size_t start = i;
            while (i < seq_len && ids_host[i] == cfg_.image_token_id) {
                ++i;
            }
            image_spans.emplace_back(start, i);
            total_image_slots += (i - start);
        } else {
            ++i;
        }
    }

    // Upload llm_input_ids (with multimodal tokens replaced by pad_token_id).
    auto llm_ids_dev = infinilm::runtime::Tensor::empty(runtime, {1, seq_len}, infinilm::runtime::DataType::kInt64);
    auto llm_ids_src = infinilm::runtime::Tensor::from_blob(
        llm_ids_host.data(), {1, seq_len}, infinilm::runtime::DataType::kInt64, cpu);
    llm_ids_dev->copy_from(runtime, llm_ids_src);
    runtime.syncStream();

    // 1. Text token embeddings (scaled by sqrt(hidden_size)).
    auto inputs_embeds = language_model_->embed_tokens_scaled(runtime, llm_ids_dev);

    // 2. Optional PLE precomputation: HF replaces multimodal positions with unscaled pad_embedding.
    infinilm::runtime::Tensor per_layer_inputs;
    if (cfg_.hidden_size_per_layer_input > 0) {
        auto ple_embeds = infinilm::runtime::Tensor::empty(runtime, inputs_embeds->shape(), inputs_embeds->dtype());
        ple_embeds->copy_from(runtime, inputs_embeds);
        auto ple_2d = ple_embeds->squeeze(0);
        for (const auto &[start, end] : mm_spans) {
            const size_t len = end - start;
            std::vector<int64_t> pad_ids(len, cfg_.pad_token_id);
            auto pad_ids_dev = infinilm::runtime::Tensor::empty(runtime, {len}, infinilm::runtime::DataType::kInt64);
            auto pad_ids_src = infinilm::runtime::Tensor::from_blob(
                pad_ids.data(), {len}, infinilm::runtime::DataType::kInt64, cpu);
            pad_ids_dev->copy_from(runtime, pad_ids_src);
            runtime.syncStream();
            auto pad_emb = language_model_->embed_tokens_raw(runtime, pad_ids_dev); // [len, H] unscaled
            ple_2d->narrow({{0, start, len}})->copy_from(runtime, pad_emb);
        }
        per_layer_inputs = language_model_->compute_per_layer_inputs(runtime, llm_ids_dev, ple_embeds);
    }

    // 3. Encode each image via vision_tower + embed_vision and scatter on GPU.
    std::vector<infinilm::runtime::Tensor> image_feats;
    image_feats.reserve(input.pixel_values->size());
    size_t total_feat_tokens = 0;
    for (size_t idx = 0; idx < input.pixel_values->size(); ++idx) {
        auto vis = vision_tower_->forward(runtime, (*input.pixel_values)[idx], (*input.tgt_sizes)[idx]);
        auto proj = embed_vision_->forward(runtime, vis); // [M_i, text_hidden_size]
        total_feat_tokens += proj->size(0);
        image_feats.push_back(std::move(proj));
    }

    if (total_feat_tokens != total_image_slots) {
        throw std::invalid_argument(
            "Gemma4Model: image feature token count (" + std::to_string(total_feat_tokens)
            + ") does not match image_token_id slots (" + std::to_string(total_image_slots) + ")");
    }

    auto embeds_2d = inputs_embeds->squeeze(0); // [seq_len, H]
    size_t feat_idx = 0;
    size_t feat_off = 0;
    for (const auto &[start, end] : image_spans) {
        size_t pos = start;
        while (pos < end) {
            const size_t avail = image_feats[feat_idx]->size(0) - feat_off;
            const size_t need = end - pos;
            const size_t take = std::min(avail, need);
            auto src_slice = image_feats[feat_idx]->narrow({{0, feat_off, take}});
            embeds_2d->narrow({{0, pos, take}})->copy_from(runtime, src_slice);
            pos += take;
            feat_off += take;
            if (feat_off == image_feats[feat_idx]->size(0)) {
                ++feat_idx;
                feat_off = 0;
            }
        }
    }

    return language_model_->forward_from_embeddings(input, inputs_embeds, per_layer_inputs, forward_context);
}"""

    assert old_ctor_and_fwd in s, "Gemma4Model ctor/forward anchor not found"
    s = s.replace(old_ctor_and_fwd, new_ctor_and_fwd, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_for_conditional_generation.cpp")


def main():
    patch_gemma4_config_hpp()
    patch_gemma4_config_cpp()
    patch_gemma4_ops_hpp()
    patch_gemma4_text_hpp()
    patch_gemma4_text_cpp()
    patch_gemma4_for_conditional_generation_hpp()
    patch_gemma4_for_conditional_generation_cpp()
    print("\nAll Phase 2A patches applied cleanly!")


if __name__ == "__main__":
    main()
