#include "gemma4_for_conditional_generation.hpp"
#include "../../cache/kv_cache.hpp"
#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include "gemma4_ops.hpp"

#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4 {

Gemma4Model::Gemma4Model(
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
    const auto audio_cfg = parse_gemma4_audio_config(model_config);
    if (audio_cfg.enabled) {
        audio_tower_ = this->bind_child(
            "audio_tower",
            std::make_shared<Gemma4AudioModel>(runtime, audio_cfg));
        embed_audio_ = this->bind_child(
            "embed_audio",
            std::make_shared<Gemma4MultimodalEmbedder>(
                runtime, audio_cfg.output_proj_dims, cfg.hidden_size, audio_cfg.rms_norm_eps, audio_cfg.dtype));
    }
}

infinilm::runtime::Tensor Gemma4Model::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    const bool has_images = input.pixel_values.has_value() && !input.pixel_values->empty();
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
    std::vector<std::pair<size_t, size_t>> audio_spans;
    std::vector<std::pair<size_t, size_t>> mm_spans;
    size_t total_image_slots = 0;
    size_t total_audio_slots = 0;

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
    }

    // Upload llm_input_ids (with multimodal tokens replaced by pad_token_id).
    auto llm_ids_dev = infinilm::runtime::Tensor::empty(runtime, {1, seq_len}, infinilm::runtime::DataType::kInt64);
    auto llm_ids_src = infinilm::runtime::Tensor::from_blob(
        llm_ids_host.data(), {1, seq_len}, infinilm::runtime::DataType::kInt64, cpu);
    llm_ids_dev->copy_from(runtime, llm_ids_src);
    runtime.syncStream();

    // 1. Text token embeddings (scaled by sqrt(hidden_size)).
    auto inputs_embeds = language_model_->embed_tokens_scaled(runtime, llm_ids_dev);

    auto embeds_2d = inputs_embeds->squeeze(0); // [seq_len, H]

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
    }

    // 3. Optional PLE precomputation: HF computes embed_tokens_per_layer(llm_input_ids)
    // and projects the post-scatter inputs_embeds via per_layer_model_projection.
    infinilm::runtime::Tensor per_layer_inputs;
    if (cfg_.hidden_size_per_layer_input > 0) {
        per_layer_inputs = language_model_->compute_per_layer_inputs(runtime, llm_ids_dev, inputs_embeds);
    }
    // 4. Optional bidirectional vision mask for sliding_attention layers (31B / 26B-A4B):
    //    HF create_masks_for_vision_model:
    //      full_attention    -> causal only (no bidirectional)
    //      sliding_attention -> AND(sliding_window, OR(causal, blockwise))
    infinilm::runtime::Tensor sliding_vision_mask;
    if (has_images && cfg_.use_bidirectional_attention == "vision" && seq_len > 1 && !image_spans.empty()) {
        size_t cache_pos = 0;
        const auto &meta = forward_context.attn_metadata;
        if (meta.static_prefill_host) {
            cache_pos = meta.static_prefill_host->past;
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
        input, inputs_embeds, per_layer_inputs, forward_context, sliding_vision_mask);
}

Gemma4ForConditionalGeneration::Gemma4ForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig & /*ep_config*/) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        model_config_ = model_config;
        cfg_ = parse_gemma4_text_config(model_config_);

        const auto dtype = cfg_.dtype;
        model_ = this->bind_child(
            "model",
            std::make_shared<Gemma4Model>(runtime, cfg_, model_config_, rank_info, attention_backend));
        if (!cfg_.tie_word_embeddings) {
            lm_head_ = this->bind_child(
                "lm_head",
                std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                    runtime, cfg_.hidden_size, cfg_.vocab_size, false, dtype));
        }

        if (cfg_.final_logit_softcapping > 0.0) {
            const float cap = static_cast<float>(cfg_.final_logit_softcapping);
            two_over_cap_ = ops::make_filled_device_tensor(runtime, {1}, 2.0f / cap, dtype);
            two_times_cap_ = ops::make_filled_device_tensor(runtime, {1}, 2.0f * cap, dtype);
            neg_cap_ = ops::make_filled_device_tensor(runtime, {1}, -cap, dtype);
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::InfinilmModel::Output Gemma4ForConditionalGeneration::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = model_->forward(input, forward_context);
    auto hs_mut = hidden_states;
    infinilm::runtime::Tensor logits;
    if (lm_head_) {
        logits = lm_head_->forward(runtime, hs_mut);
    } else {
        auto w = model_->embed_weight(); // [vocab_size, hidden_size]
        auto w_t = w->permute({1, 0});   // zero-copy [hidden_size, vocab_size]
        const size_t b = hs_mut->shape()[0];
        const size_t s_len = hs_mut->shape()[1];
        const size_t h = hs_mut->shape()[2];
        const size_t v = w->shape()[0];
        auto hs_2d = hs_mut->is_contiguous() ? hs_mut->view({b * s_len, h})
                                             : hs_mut->contiguous(runtime)->view({b * s_len, h});
        auto out_2d = infinilm::runtime::Tensor::empty(runtime, {b * s_len, v}, hs_2d->dtype());
        const auto dev_type = runtime.device().type();
        const auto selected = infini::ops::Gemm::DefaultConfig(dev_type);
        infini::ops::GemmConfig gemm_cfg{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
        gemm_cfg.set_implementation_index(selected.implementation_index());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime,
            infinilm::execution::RecordingPolicy::DeviceOnly,
            gemm_cfg,
            hs_2d,
            w_t,
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<float>{1.0f},
            std::optional<float>{0.0f},
            std::optional<int>{},
            std::optional<int>{},
            out_2d);
        logits = out_2d->view({b, s_len, v});
    }
    if (cfg_.final_logit_softcapping > 0.0) {
        logits = ops::op_logit_softcap(runtime, logits, two_over_cap_, two_times_cap_, neg_cap_);
    }
    return {logits, {}};
}

void Gemma4ForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    infinilm::global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (nullptr == cache_config) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank);
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    cache_config_ = cache_config->unique_copy();

    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec.resize(cfg_.num_hidden_layers);

    const auto *static_cfg = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
    const auto *paged_cfg = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
    if (!static_cfg && !paged_cfg) {
        throw std::invalid_argument("Gemma4ForConditionalGeneration::reset_cache unsupported CacheConfig type");
    }

    for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cfg_.kv_sharing_modes[i] == "reuse") {
            const size_t src_idx = static_cast<size_t>(cfg_.kv_source_layers[i]);
            if (src_idx >= i || !kv_cache_vec[src_idx]) {
                throw std::logic_error("Gemma4 KV sharing source layer must be allocated before reuse layer");
            }
            kv_cache_vec[i] = kv_cache_vec[src_idx];
            continue;
        }
        const size_t head_dim = cfg_.layer_head_dim(i);
        const size_t num_kv_heads = cfg_.layer_num_kv_heads(i);
        if (static_cfg) {
            kv_cache_vec[i] = cache::StaticKVCache::create_layer_kv_cache(
                runtime, rank, head_dim, head_dim, num_kv_heads, num_kv_heads,
                cfg_.max_position_embeddings, cfg_.dtype, *static_cfg);
        } else {
            kv_cache_vec[i] = cache::PagedKVCache::create_layer_kv_cache(
                runtime, rank, head_dim, head_dim, num_kv_heads, num_kv_heads,
                cfg_.dtype, *paged_cfg);
        }
    }
}

} // namespace infinilm::models::gemma4

namespace {
const bool g_gemma4_text_config = [] {
    infinilm::models::register_model_config(
        "gemma4_text", infinilm::models::gemma4::create_gemma4_text_model_config);
    return true;
}();

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4,
    infinilm::models::gemma4::Gemma4ForConditionalGeneration,
    infinilm::models::gemma4::create_gemma4_model_config);
} // namespace
