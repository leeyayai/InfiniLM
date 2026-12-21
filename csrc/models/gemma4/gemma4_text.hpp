#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"
#include "gemma4_moe.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

class Gemma4TextMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4TextMLP(
        infinilm::runtime::Runtime &runtime,
        const Gemma4TextParsedConfig &cfg,
        const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
        size_t layer_idx,
        const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> gate_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;
};

class Gemma4TextDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4TextDecoderLayer(
        infinilm::runtime::Runtime &runtime,
        const Gemma4TextParsedConfig &cfg,
        const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
        size_t layer_idx,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        std::shared_ptr<infinilm::layers::RoPE> rotary_emb);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &per_layer_input,
        infinilm::global_state::ForwardContext &forward_context,
        SharedKVMap &shared_kv,
        const infinilm::runtime::Tensor &sliding_vision_mask = {}) const;

private:
    size_t hidden_size_per_layer_input_;
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<Gemma4TextAttention> self_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<Gemma4TextMLP> mlp_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;

    // Optional Per-Layer Embeddings (PLE) branch (E2B / E4B)
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_input_gate_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_per_layer_input_norm_;

    // Optional MoE branch (26B-A4B)
    bool enable_moe_block_ = false;
    std::shared_ptr<Gemma4TextRouter> router_;
    std::shared_ptr<Gemma4TextExperts> experts_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_1_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_2_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_2_;

    infinilm::weights::Weight layer_scalar_;
};

class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(
        infinilm::runtime::Runtime &runtime,
        const Gemma4TextParsedConfig &cfg,
        const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const;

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
        infinilm::global_state::ForwardContext &forward_context,
        const infinilm::runtime::Tensor &sliding_vision_mask = {}) const;

    infinilm::runtime::Tensor embed_weight() const { return embed_tokens_->weight(); }

private:
    Gemma4TextParsedConfig cfg_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    infinilm::runtime::Tensor embed_scale_;

    // Optional PLE modules
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_per_layer_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> per_layer_projection_norm_;
    infinilm::runtime::Tensor ple_embed_scale_;
    infinilm::runtime::Tensor ple_proj_scale_;
    infinilm::runtime::Tensor ple_combine_scale_;

    std::shared_ptr<infinilm::layers::RoPE> sliding_rope_;
    std::shared_ptr<infinilm::layers::RoPE> full_rope_;
    std::vector<std::shared_ptr<Gemma4TextDecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
};

} // namespace infinilm::models::gemma4
