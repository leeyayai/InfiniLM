#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"

#include <memory>
#include <unordered_map>
#include <utility>

namespace infinilm::models::gemma4 {

using SharedKVMap = std::unordered_map<size_t, std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>>;

class ProportionalRopeScalingConfig final : public infinilm::layers::RopeScalingConfig {
public:
    ProportionalRopeScalingConfig(size_t head_dim, double partial_rotary_factor, double factor = 1.0)
        : rope_angles_(static_cast<size_t>(partial_rotary_factor * static_cast<double>(head_dim) / 2.0)),
          inv_factor_(static_cast<float>(1.0 / factor)) {}

    float get_freq_scale(size_t /*pos*/, size_t dim_idx, float /*base_inv_freq*/) const override {
        return dim_idx < rope_angles_ ? inv_factor_ : 0.0f;
    }

private:
    size_t rope_angles_;
    float inv_factor_;
};

class Gemma4TextAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4TextAttention(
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
        infinilm::global_state::ForwardContext &forward_context,
        SharedKVMap &shared_kv,
        const infinilm::runtime::Tensor &sliding_vision_mask = {}) const;

    size_t layer_idx() const { return layer_idx_; }
    size_t head_dim() const { return head_dim_; }
    size_t num_heads() const { return num_attention_heads_; }
    size_t num_kv_heads() const { return num_key_value_heads_; }

private:
    infinilm::runtime::Tensor forward_static_native_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_rope,
        const infinilm::runtime::Tensor &k_rope,
        const infinilm::runtime::Tensor &v_normed,
        infinilm::global_state::ForwardContext &forward_context,
        const infinilm::runtime::Tensor &sliding_vision_mask = {}) const;

    size_t layer_idx_;
    size_t hidden_size_;
    size_t head_dim_;
    size_t num_attention_heads_;
    size_t num_key_value_heads_;
    int64_t sliding_window_;
    double rms_norm_eps_;
    bool is_sliding_;
    bool is_kv_shared_;
    bool is_kv_store_;
    bool use_k_eq_v_;
    int kv_source_layer_;
    backends::AttentionBackend attention_backend_;

    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_ones_;

    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    infinilm::weights::Weight kv_cache_k_scale_;
    infinilm::weights::Weight kv_cache_v_scale_;
};

} // namespace infinilm::models::gemma4
