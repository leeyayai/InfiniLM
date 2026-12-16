#include "gemma4_for_conditional_generation.hpp"
#include "../../cache/kv_cache.hpp"
#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include "gemma4_ops.hpp"

#include <exception>
#include <stdexcept>

namespace infinilm::models::gemma4 {

Gemma4Model::Gemma4Model(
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
        if (cfg_.enable_moe_block) {
            throw std::runtime_error("Gemma4 MoE block is not yet enabled in Phase 1 (planned in Phase 3)");
        }

        const auto dtype = cfg_.dtype;
        model_ = this->bind_child(
            "model",
            std::make_shared<Gemma4Model>(runtime, cfg_, model_config_, rank_info, attention_backend));
        lm_head_ = this->bind_child(
            "lm_head",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, cfg_.hidden_size, cfg_.vocab_size, false, dtype));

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
    auto logits = lm_head_->forward(runtime, hs_mut);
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
