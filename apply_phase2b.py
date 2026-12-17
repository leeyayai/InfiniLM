#!/usr/bin/env python3
"""Idempotent Phase 2B (Audio) patcher for /data/InfiniLM."""
from pathlib import Path

ROOT = Path("/data/InfiniLM")
G4 = ROOT / "csrc/models/gemma4"


def patch_gemma4_config_hpp():
    p = G4 / "gemma4_config.hpp"
    s = p.read_text(encoding="utf-8")
    if "struct Gemma4AudioParsedConfig" in s:
        print("[skip] gemma4_config.hpp already patched")
        return

    audio_struct = """
struct Gemma4AudioParsedConfig {
    bool enabled = false;
    size_t hidden_size = 1024;
    size_t num_hidden_layers = 12;
    size_t num_attention_heads = 8;
    size_t output_proj_dims = 1536;
    std::vector<size_t> subsampling_conv_channels = {128, 32};
    size_t conv_kernel_size = 5;
    size_t attention_chunk_size = 12;
    size_t attention_context_left = 13;
    size_t attention_context_right = 0;
    double attention_logit_cap = 50.0;
    double attention_invalid_logits_value = -1e9;
    double residual_weight = 0.5;
    double gradient_clipping = 1e10;
    double rms_norm_eps = 1e-6;
    bool use_clipped_linears = true;
    infinilm::runtime::DataType dtype = infinilm::runtime::DataType::kBFloat16;
};

Gemma4AudioParsedConfig parse_gemma4_audio_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &config);
"""
    anchor = "Gemma4TextParsedConfig parse_gemma4_text_config("
    assert anchor in s, "parse_gemma4_text_config anchor not found in gemma4_config.hpp"
    s = s.replace(anchor, audio_struct + "\n" + anchor, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_config.hpp")


def patch_gemma4_config_cpp():
    p = G4 / "gemma4_config.cpp"
    s = p.read_text(encoding="utf-8")
    if "parse_gemma4_audio_config" in s:
        print("[skip] gemma4_config.cpp already patched")
        return

    audio_fn = """
Gemma4AudioParsedConfig parse_gemma4_audio_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    Gemma4AudioParsedConfig cfg;
    if (!config) {
        return cfg;
    }
    const auto &root = config->get_config_json();
    if (!root.contains("audio_config") || !root.at("audio_config").is_object()) {
        return cfg;
    }
    const auto &ac = root.at("audio_config");
    cfg.enabled = true;
    cfg.hidden_size = get_or_null<size_t>(ac, "hidden_size", 1024);
    cfg.num_hidden_layers = get_or_null<size_t>(ac, "num_hidden_layers", 12);
    cfg.num_attention_heads = get_or_null<size_t>(ac, "num_attention_heads", 8);
    cfg.output_proj_dims = get_or_null<size_t>(ac, "output_proj_dims", 1536);
    if (ac.contains("subsampling_conv_channels") && ac.at("subsampling_conv_channels").is_array()
        && ac.at("subsampling_conv_channels").size() >= 2) {
        cfg.subsampling_conv_channels = {
            ac.at("subsampling_conv_channels")[0].get<size_t>(),
            ac.at("subsampling_conv_channels")[1].get<size_t>()
        };
    }
    cfg.conv_kernel_size = get_or_null<size_t>(ac, "conv_kernel_size", 5);
    cfg.attention_chunk_size = get_or_null<size_t>(ac, "attention_chunk_size", 12);
    cfg.attention_context_left = get_or_null<size_t>(ac, "attention_context_left", 13);
    cfg.attention_context_right = get_or_null<size_t>(ac, "attention_context_right", 0);
    cfg.attention_logit_cap = get_or_null<double>(ac, "attention_logit_cap", 50.0);
    cfg.attention_invalid_logits_value = get_or_null<double>(ac, "attention_invalid_logits_value", -1e9);
    cfg.residual_weight = get_or_null<double>(ac, "residual_weight", 0.5);
    cfg.gradient_clipping = get_or_null<double>(ac, "gradient_clipping", 1e10);
    cfg.rms_norm_eps = get_or_null<double>(ac, "rms_norm_eps", 1e-6);
    cfg.use_clipped_linears = get_or_null<bool>(ac, "use_clipped_linears", true);
    cfg.dtype = config->get_dtype();
    return cfg;
}
"""
    anchor = "std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_text_model_config("
    assert anchor in s, "create_gemma4_text_model_config anchor not found in gemma4_config.cpp"
    s = s.replace(anchor, audio_fn + "\n" + anchor, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_config.cpp")


def patch_gemma4_ops_hpp():
    p = G4 / "gemma4_ops.hpp"
    s = p.read_text(encoding="utf-8")
    if "op_conv2d(" in s:
        print("[skip] gemma4_ops.hpp already patched")
        return

    extra = """
inline infinilm::runtime::Tensor op_silu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) {
    auto x_c = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_c->shape(), x_c->dtype());
    infinilm::execution::submit<infini::ops::Silu>(
        runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()), x_c, out);
    return out;
}

inline infinilm::runtime::Tensor op_sigmoid(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) {
    auto x_c = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_c->shape(), x_c->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), x_c, out);
    return out;
}

inline infinilm::runtime::Tensor op_zeros(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype) {
    auto out = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()), 0.0, out);
    return out;
}

inline infinilm::runtime::Tensor op_clamp_scalar(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    double lo,
    double hi) {
    auto x_c = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_c->shape(), x_c->dtype());
    infinilm::execution::submit<infini::ops::Clamp>(
        runtime, infini::ops::Clamp::DefaultConfig(runtime.device().type()),
        x_c, std::optional<double>(lo), std::optional<double>(hi), out);
    return out;
}

inline infinilm::runtime::Tensor op_layer_norm_no_bias(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &weight,
    float eps) {
    auto x_c = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_c->shape(), x_c->dtype());
    infinilm::execution::submit<infini::ops::LayerNorm>(
        runtime, infini::ops::LayerNorm::DefaultConfig(runtime.device().type()),
        x_c, weight, std::optional<infinilm::runtime::Tensor>(std::nullopt), eps, out);
    return out;
}

inline infinilm::runtime::Tensor op_conv2d(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight,
    const std::vector<int64_t> &stride,
    const std::vector<int64_t> &padding,
    const std::vector<int64_t> &dilation,
    int64_t groups) {
    auto in_c = input->is_contiguous() ? input : input->contiguous(runtime);
    const size_t N = in_c->size(0);
    const size_t H_in = in_c->size(2);
    const size_t W_in = in_c->size(3);
    const size_t C_out = weight->size(0);
    const size_t kH = weight->size(2);
    const size_t kW = weight->size(3);
    const size_t H_out = (H_in + 2 * static_cast<size_t>(padding[0]) - static_cast<size_t>(dilation[0]) * (kH - 1) - 1)
                         / static_cast<size_t>(stride[0]) + 1;
    const size_t W_out = (W_in + 2 * static_cast<size_t>(padding[1]) - static_cast<size_t>(dilation[1]) * (kW - 1) - 1)
                         / static_cast<size_t>(stride[1]) + 1;
    auto out = infinilm::runtime::Tensor::empty(runtime, {N, C_out, H_out, W_out}, in_c->dtype());
    infinilm::execution::submit<infini::ops::Conv2d>(
        runtime, infini::ops::Conv2d::DefaultConfig(runtime.device().type()),
        in_c, weight, std::optional<infinilm::runtime::Tensor>(std::nullopt),
        stride, padding, dilation, groups, out);
    return out;
}

inline infinilm::runtime::Tensor op_conv1d(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight,
    const std::vector<int64_t> &stride,
    const std::vector<int64_t> &padding,
    const std::vector<int64_t> &dilation,
    int64_t groups) {
    auto in_c = input->is_contiguous() ? input : input->contiguous(runtime);
    const size_t N = in_c->size(0);
    const size_t L_in = in_c->size(2);
    const size_t C_out = weight->size(0);
    const size_t kL = weight->size(2);
    const size_t L_out = (L_in + 2 * static_cast<size_t>(padding[0]) - static_cast<size_t>(dilation[0]) * (kL - 1) - 1)
                         / static_cast<size_t>(stride[0]) + 1;
    auto out = infinilm::runtime::Tensor::empty(runtime, {N, C_out, L_out}, in_c->dtype());
    infinilm::execution::submit<infini::ops::Conv1d>(
        runtime, infini::ops::Conv1d::DefaultConfig(runtime.device().type()),
        in_c, weight, std::optional<infinilm::runtime::Tensor>(std::nullopt),
        stride, padding, dilation, groups, out);
    return out;
}
"""
    if "op_cat(" not in s:
        extra = """
inline infinilm::runtime::Tensor op_cat(
    infinilm::runtime::Runtime &runtime,
    const std::vector<infinilm::runtime::Tensor> &tensors,
    int64_t dim) {
    if (tensors.empty()) {
        throw std::invalid_argument("op_cat requires non-empty tensor list");
    }
    auto out_shape = tensors[0]->shape();
    const size_t d = dim < 0 ? static_cast<size_t>(static_cast<int64_t>(out_shape.size()) + dim) : static_cast<size_t>(dim);
    size_t sum_d = 0;
    std::vector<infinilm::runtime::Tensor> contig;
    contig.reserve(tensors.size());
    for (const auto &t : tensors) {
        auto c = t->is_contiguous() ? t : t->contiguous(runtime);
        sum_d += c->size(d);
        contig.push_back(std::move(c));
    }
    out_shape[d] = sum_d;
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, tensors[0]->dtype());
    infinilm::execution::submit<infini::ops::Cat>(
        runtime, infini::ops::Cat::DefaultConfig(runtime.device().type()), contig, dim, out);
    return out;
}
""" + extra

    anchor = "} // namespace infinilm::models::gemma4::ops"
    assert anchor in s, "closing namespace not found in gemma4_ops.hpp"
    s = s.replace(anchor, extra + "\n" + anchor, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_ops.hpp")


def patch_gemma4_for_conditional_generation_hpp():
    p = G4 / "gemma4_for_conditional_generation.hpp"
    s = p.read_text(encoding="utf-8")
    if "audio_tower_" in s:
        print("[skip] gemma4_for_conditional_generation.hpp already patched")
        return

    if '#include "gemma4_audio.hpp"' not in s:
        s = s.replace('#include "gemma4_vision.hpp"\n', '#include "gemma4_vision.hpp"\n#include "gemma4_audio.hpp"\n', 1)

    anchor = "    std::shared_ptr<Gemma4MultimodalEmbedder> embed_vision_;"
    assert anchor in s, "embed_vision_ anchor not found"
    s = s.replace(
        anchor,
        anchor
        + "\n    std::shared_ptr<Gemma4AudioModel> audio_tower_;"
        + "\n    std::shared_ptr<Gemma4MultimodalEmbedder> embed_audio_;",
        1,
    )
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_for_conditional_generation.hpp")


def patch_gemma4_for_conditional_generation_cpp():
    p = G4 / "gemma4_for_conditional_generation.cpp"
    s = p.read_text(encoding="utf-8")
    if "audio_tower_" in s:
        print("[skip] gemma4_for_conditional_generation.cpp already patched")
        return

    # 1. Bind audio_tower_ and embed_audio_ in constructor
    ctor_anchor = """        embed_vision_ = this->bind_child(
            "embed_vision",
            std::make_shared<Gemma4MultimodalEmbedder>(
                runtime, vision_cfg.hidden_size, cfg.hidden_size, vision_cfg.rms_norm_eps, vision_cfg.dtype));
    }"""
    assert ctor_anchor in s, "ctor embed_vision_ anchor not found"
    ctor_extra = """
    const auto audio_cfg = parse_gemma4_audio_config(model_config);
    if (audio_cfg.enabled) {
        audio_tower_ = this->bind_child(
            "audio_tower",
            std::make_shared<Gemma4AudioModel>(runtime, audio_cfg));
        embed_audio_ = this->bind_child(
            "embed_audio",
            std::make_shared<Gemma4MultimodalEmbedder>(
                runtime, audio_cfg.output_proj_dims, cfg.hidden_size, audio_cfg.rms_norm_eps, audio_cfg.dtype));
    }"""
    s = s.replace(ctor_anchor, ctor_anchor + ctor_extra, 1)

    # 2. Update forward() entry condition to support images, audio, or both
    entry_old = """    const bool has_images = input.pixel_values.has_value() && !input.pixel_values->empty();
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
    }"""
    entry_new = """    const bool has_images = input.pixel_values.has_value() && !input.pixel_values->empty();
    const bool has_audio = input.input_features.has_value() && !input.input_features->empty();
    if (!has_images && !has_audio) {
        return language_model_->forward(input, forward_context);
    }
    if (!input.input_ids.has_value()) {
        throw std::invalid_argument("Gemma4Model::forward requires input_ids");
    }
    if (has_images) {
        if (!vision_tower_ || !embed_vision_) {
            throw std::runtime_error("Gemma4Model received pixel_values but vision_tower is not configured");
        }
        if (!input.tgt_sizes.has_value() || input.tgt_sizes->size() != input.pixel_values->size()) {
            throw std::invalid_argument(
                "Gemma4Model::forward requires tgt_sizes (image_position_ids) matching pixel_values count");
        }
    }
    if (has_audio) {
        if (!audio_tower_ || !embed_audio_) {
            throw std::runtime_error("Gemma4Model received input_features but audio_tower is not configured");
        }
    }"""
    assert entry_old in s, "forward entry anchor not found"
    s = s.replace(entry_old, entry_new, 1)

    # 3. Also collect audio_spans
    span_anchor = """    std::vector<std::pair<size_t, size_t>> image_spans;
    std::vector<std::pair<size_t, size_t>> mm_spans;
    size_t total_image_slots = 0;"""
    span_new = """    std::vector<std::pair<size_t, size_t>> image_spans;
    std::vector<std::pair<size_t, size_t>> audio_spans;
    std::vector<std::pair<size_t, size_t>> mm_spans;
    size_t total_image_slots = 0;
    size_t total_audio_slots = 0;"""
    assert span_anchor in s, "span_anchor not found"
    s = s.replace(span_anchor, span_new, 1)

    span_loop_anchor = """            image_spans.emplace_back(start, i);
            total_image_slots += (i - start);
        } else {
            ++i;
        }
    }"""
    span_loop_new = span_loop_anchor + """
    for (size_t i = 0; i < seq_len;) {
        if (ids_host[i] == cfg_.audio_token_id) {
            const size_t start = i;
            while (i < seq_len && ids_host[i] == cfg_.audio_token_id) {
                ++i;
            }
            audio_spans.emplace_back(start, i);
            total_audio_slots += (i - start);
        } else {
            ++i;
        }
    }"""
    assert span_loop_anchor in s, "span_loop_anchor not found"
    s = s.replace(span_loop_anchor, span_loop_new, 1)

    # 4. Guard image encode/scatter with if (has_images) and add if (has_audio)
    img_block_old = """    // 2. Encode each image via vision_tower + embed_vision and scatter on GPU.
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
    }"""

    img_block_new = """    auto embeds_2d = inputs_embeds->squeeze(0); // [seq_len, H]

    // 2a. Encode each image via vision_tower + embed_vision and scatter on GPU.
    if (has_images) {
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
    }

    // 2b. Encode each audio clip via audio_tower + embed_audio and scatter on GPU.
    if (has_audio) {
        std::vector<infinilm::runtime::Tensor> audio_feats;
        audio_feats.reserve(input.input_features->size());
        size_t total_audio_feat_tokens = 0;
        for (size_t idx = 0; idx < input.input_features->size(); ++idx) {
            infinilm::runtime::Tensor mask_i;
            if (input.input_features_mask.has_value() && idx < input.input_features_mask->size()) {
                mask_i = (*input.input_features_mask)[idx];
            }
            auto aud = audio_tower_->forward(runtime, (*input.input_features)[idx], mask_i);
            auto proj = embed_audio_->forward(runtime, aud); // [A_i, text_hidden_size]
            total_audio_feat_tokens += proj->size(0);
            audio_feats.push_back(std::move(proj));
        }

        if (total_audio_feat_tokens != total_audio_slots) {
            throw std::invalid_argument(
                "Gemma4Model: audio feature token count (" + std::to_string(total_audio_feat_tokens)
                + ") does not match audio_token_id slots (" + std::to_string(total_audio_slots) + ")");
        }

        size_t feat_idx = 0;
        size_t feat_off = 0;
        for (const auto &[start, end] : audio_spans) {
            size_t pos = start;
            while (pos < end) {
                const size_t avail = audio_feats[feat_idx]->size(0) - feat_off;
                const size_t need = end - pos;
                const size_t take = std::min(avail, need);
                auto src_slice = audio_feats[feat_idx]->narrow({{0, feat_off, take}});
                embeds_2d->narrow({{0, pos, take}})->copy_from(runtime, src_slice);
                pos += take;
                feat_off += take;
                if (feat_off == audio_feats[feat_idx]->size(0)) {
                    ++feat_idx;
                    feat_off = 0;
                }
            }
        }
    }"""

    assert img_block_old in s, "image encode/scatter block not found"
    s = s.replace(img_block_old, img_block_new, 1)
    p.write_text(s, encoding="utf-8")
    print("[ok] patched gemma4_for_conditional_generation.cpp")


def patch_engine_plumbing():
    # 1. csrc/models/infinilm_model.hpp
    p = ROOT / "csrc/models/infinilm_model.hpp"
    s = p.read_text(encoding="utf-8")
    if "input_features_mask" not in s:
        a = "        std::optional<std::vector<size_t>> visual_token_ranges;"
        assert a in s, "infinilm_model.hpp anchor not found"
        s = s.replace(
            a,
            a
            + "\n        /// Audio features for multimodal models (Transformers-aligned).\n"
            + "        std::optional<std::vector<infinilm::runtime::Tensor>> input_features;\n"
            + "        /// Audio feature valid masks (non-zero = valid, zero = padding).\n"
            + "        std::optional<std::vector<infinilm::runtime::Tensor>> input_features_mask;",
            1,
        )
        p.write_text(s, encoding="utf-8")
        print("[ok] patched csrc/models/infinilm_model.hpp")
    else:
        print("[skip] csrc/models/infinilm_model.hpp already patched")

    # 2. csrc/engine/rank_worker.hpp
    p = ROOT / "csrc/engine/rank_worker.hpp"
    s = p.read_text(encoding="utf-8")
    if "input_features_mask" not in s:
        a = "        std::optional<std::vector<size_t>> visual_token_ranges;"
        assert a in s, "rank_worker.hpp anchor not found"
        s = s.replace(
            a,
            a
            + "\n        /// Audio features for multimodal models.\n"
            + "        std::optional<std::vector<infinilm::runtime::Tensor>> input_features;\n"
            + "        /// Audio feature valid masks.\n"
            + "        std::optional<std::vector<infinilm::runtime::Tensor>> input_features_mask;",
            1,
        )
        p.write_text(s, encoding="utf-8")
        print("[ok] patched csrc/engine/rank_worker.hpp")
    else:
        print("[skip] csrc/engine/rank_worker.hpp already patched")

    # 3. csrc/engine/infer_engine.cpp
    p = ROOT / "csrc/engine/infer_engine.cpp"
    s = p.read_text(encoding="utf-8")
    if "input_features_mask" not in s:
        a = "        visual_token_ranges,"
        assert a in s, "infer_engine.cpp anchor not found"
        s = s.replace(
            a,
            a + "\n        to_device_vec(input_features),\n        to_device_vec(input_features_mask),",
            1,
        )
        p.write_text(s, encoding="utf-8")
        print("[ok] patched csrc/engine/infer_engine.cpp")
    else:
        print("[skip] csrc/engine/infer_engine.cpp already patched")

    # 4. csrc/pybind11/engine/engine.hpp
    p = ROOT / "csrc/pybind11/engine/engine.hpp"
    s = p.read_text(encoding="utf-8")
    if "input_features_mask" not in s:
        a1 = "                         std::optional<std::vector<size_t>> visual_token_ranges,"
        assert a1 in s, "engine.hpp param anchor not found"
        s = s.replace(
            a1,
            a1
            + "\n                         std::optional<std::vector<infinilm::runtime::Tensor>> input_features,"
            + "\n                         std::optional<std::vector<infinilm::runtime::Tensor>> input_features_mask,",
            1,
        )
        a2 = "                    std::move(visual_token_ranges),"
        assert a2 in s, "engine.hpp init anchor not found"
        s = s.replace(
            a2,
            a2 + "\n                    std::move(input_features),\n                    std::move(input_features_mask),",
            1,
        )
        a3 = '            py::arg("visual_token_ranges") = std::nullopt,'
        assert a3 in s, "engine.hpp py::arg anchor not found"
        s = s.replace(
            a3,
            a3
            + '\n            py::arg("input_features") = std::nullopt,'
            + '\n            py::arg("input_features_mask") = std::nullopt,',
            1,
        )
        a4 = '        .def_readwrite("visual_token_ranges", &InferEngine::Input::visual_token_ranges)'
        assert a4 in s, "engine.hpp def_readwrite anchor not found"
        s = s.replace(
            a4,
            a4
            + '\n        .def_readwrite("input_features", &InferEngine::Input::input_features)'
            + '\n        .def_readwrite("input_features_mask", &InferEngine::Input::input_features_mask)',
            1,
        )
        p.write_text(s, encoding="utf-8")
        print("[ok] patched csrc/pybind11/engine/engine.hpp")
    else:
        print("[skip] csrc/pybind11/engine/engine.hpp already patched")

    # 5. python/infinilm/infer_engine.py
    p = ROOT / "python/infinilm/infer_engine.py"
    s = p.read_text(encoding="utf-8")
    if "input_features_mask" not in s:
        replacements = [
            (
                "        image_grid_thw=None,\n",
                "        image_grid_thw=None,\n        input_features=None,\n        input_features_mask=None,\n",
            ),
            (
                "        image_grid_thw = convert_tensor_list(image_grid_thw)\n",
                "        image_grid_thw = convert_tensor_list(image_grid_thw)\n"
                "        input_features = convert_tensor_list(input_features)\n"
                "        input_features_mask = convert_tensor_list(input_features_mask)\n",
            ),
            (
                "            image_grid_thw = convert_tensor_list(image_grid_thw)\n",
                "            image_grid_thw = convert_tensor_list(image_grid_thw)\n"
                "            input_features = convert_tensor_list(input_features)\n"
                "            input_features_mask = convert_tensor_list(input_features_mask)\n",
            ),
            (
                "            image_grid_thw=image_grid_thw,\n",
                "            image_grid_thw=image_grid_thw,\n"
                "            input_features=input_features,\n"
                "            input_features_mask=input_features_mask,\n",
            ),
            (
                "                        image_grid_thw=image_grid_thw,\n",
                "                        image_grid_thw=image_grid_thw,\n"
                "                        input_features=input_features,\n"
                "                        input_features_mask=input_features_mask,\n",
            ),
            (
                "                    image_grid_thw=image_grid_thw,\n",
                "                    image_grid_thw=image_grid_thw,\n"
                "                    input_features=input_features,\n"
                "                    input_features_mask=input_features_mask,\n",
            ),
            (
                "                pixel_values=pixel_values if iter == 0 else None,\n",
                "                pixel_values=pixel_values if iter == 0 else None,\n"
                "                input_features=input_features if iter == 0 else None,\n"
                "                input_features_mask=input_features_mask if iter == 0 else None,\n",
            ),
        ]
        for old, new in replacements:
            if old in s:
                s = s.replace(old, new)
        p.write_text(s, encoding="utf-8")
        print("[ok] patched python/infinilm/infer_engine.py")
    else:
        print("[skip] python/infinilm/infer_engine.py already patched")


def main():
    patch_gemma4_config_hpp()
    patch_gemma4_config_cpp()
    patch_gemma4_ops_hpp()
    patch_gemma4_for_conditional_generation_hpp()
    patch_gemma4_for_conditional_generation_cpp()
    patch_engine_plumbing()
    print("\nAll Phase 2B Audio patches applied cleanly!")


if __name__ == "__main__":
    main()
