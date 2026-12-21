#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_audio.hpp"
#include "gemma4_config.hpp"
#include "gemma4_text.hpp"
#include "gemma4_vision.hpp"

#include <memory>

namespace infinilm::models::gemma4 {

class Gemma4Model : public infinilm::weights::ModelWeights {
public:
    Gemma4Model(
        infinilm::runtime::Runtime &runtime,
        const Gemma4TextParsedConfig &cfg,
        const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_weight() const { return language_model_->embed_weight(); }

private:
    Gemma4TextParsedConfig cfg_;
    std::shared_ptr<Gemma4TextModel> language_model_;
    std::shared_ptr<Gemma4VisionModel> vision_tower_;
    std::shared_ptr<Gemma4MultimodalEmbedder> embed_vision_;
    std::shared_ptr<Gemma4AudioModel> audio_tower_;
    std::shared_ptr<Gemma4MultimodalEmbedder> embed_audio_;
};

class Gemma4ForConditionalGeneration : public infinilm::InfinilmModel {
public:
    Gemma4ForConditionalGeneration(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    infinilm::InfinilmModel::Output forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const override;

    bool supports_kv_only_prepare() const override { return true; }

    void reset_cache(
        const cache::CacheConfig *cache_config,
        infinilm::global_state::ForwardContext &forward_context,
        backends::AttentionBackend attention_backend,
        const engine::distributed::RankInfo &rank) override;

private:
    Gemma4TextParsedConfig cfg_;
    std::shared_ptr<Gemma4Model> model_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;

    // Precomputed GPU scalars for final_logit_softcapping > 0
    infinilm::runtime::Tensor two_over_cap_;
    infinilm::runtime::Tensor two_times_cap_;
    infinilm::runtime::Tensor neg_cap_;
};

} // namespace infinilm::models::gemma4
