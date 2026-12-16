#include "gemma4_text.hpp"
#include "gemma4_ops.hpp"

#include <cmath>
#include <exception>
#include <stdexcept>

namespace infinilm::models::gemma4 {

Gemma4TextMLP::Gemma4TextMLP(
    infinilm::runtime::Runtime &runtime,
    const Gemma4TextParsedConfig &cfg,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info) {
    const size_t hidden_size = cfg.hidden_size;
    const size_t inter_size = cfg.layer_intermediate_size(layer_idx);
    const auto dtype = cfg.dtype;
    auto quant = model_config->get_quantization_method();

    gate_proj_ = this->bind_child(
        "gate_proj",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, hidden_size, inter_size, quant, false,
            dtype, rank_info.tp_rank, rank_info.tp_size));
    up_proj_ = this->bind_child(
        "up_proj",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, hidden_size, inter_size, quant, false,
            dtype, rank_info.tp_rank, rank_info.tp_size));
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, inter_size, hidden_size, quant, false,
            dtype, rank_info.tp_rank, rank_info.tp_size, rank_info.comm));
}

infinilm::runtime::Tensor Gemma4TextMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
    auto gate = gate_proj_->forward(runtime, x);
    auto up = up_proj_->forward(runtime, x);
    auto gate_act = ops::op_gelu_tanh(runtime, gate);
    auto inter = ops::op_mul(runtime, gate_act, up);
    return down_proj_->forward(runtime, inter);
}

Gemma4TextDecoderLayer::Gemma4TextDecoderLayer(
    infinilm::runtime::Runtime &runtime,
    const Gemma4TextParsedConfig &cfg,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb)
    : hidden_size_per_layer_input_(cfg.hidden_size_per_layer_input) {
    const auto dtype = cfg.dtype;

    input_layernorm_ = this->bind_child(
        "input_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));
    self_attn_ = this->bind_child(
        "self_attn",
        std::make_shared<Gemma4TextAttention>(
            runtime, cfg, model_config, layer_idx, rank_info, attention_backend, std::move(rotary_emb)));
    post_attention_layernorm_ = this->bind_child(
        "post_attention_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));
    pre_feedforward_layernorm_ = this->bind_child(
        "pre_feedforward_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));
    mlp_ = this->bind_child(
        "mlp",
        std::make_shared<Gemma4TextMLP>(runtime, cfg, model_config, layer_idx, rank_info));
    post_feedforward_layernorm_ = this->bind_child(
        "post_feedforward_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));

    if (hidden_size_per_layer_input_ > 0) {
        per_layer_input_gate_ = this->bind_child(
            "per_layer_input_gate",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, cfg.hidden_size, hidden_size_per_layer_input_, false, dtype));
        per_layer_projection_ = this->bind_child(
            "per_layer_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size_per_layer_input_, cfg.hidden_size, false, dtype));
        post_per_layer_input_norm_ = this->bind_child(
            "post_per_layer_input_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));
    }

    layer_scalar_ = infinilm::weights::Weight(runtime, {1}, dtype);
    this->bind_weight("layer_scalar", layer_scalar_);
}

infinilm::runtime::Tensor Gemma4TextDecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &per_layer_input,
    infinilm::global_state::ForwardContext &forward_context,
    SharedKVMap &shared_kv) const {
    auto &runtime = forward_context.require_runtime();

    // 1. Attention block
    auto residual = hidden_states;
    auto h = input_layernorm_->forward(runtime, hidden_states);
    h = self_attn_->forward(positions, h, forward_context, shared_kv);
    h = post_attention_layernorm_->forward(runtime, h);
    auto out = ops::op_add(runtime, residual, h);

    // 2. Feed-forward block
    residual = out;
    h = pre_feedforward_layernorm_->forward(runtime, out);
    h = mlp_->forward(runtime, h);
    h = post_feedforward_layernorm_->forward(runtime, h);
    out = ops::op_add(runtime, residual, h);

    // 3. Optional Per-Layer Embeddings (PLE) gated residual
    if (hidden_size_per_layer_input_ > 0) {
        residual = out;
        auto out_mut = out;
        h = per_layer_input_gate_->forward(runtime, out_mut);
        h = ops::op_gelu_tanh(runtime, h);
        h = ops::op_mul(runtime, h, per_layer_input);
        h = per_layer_projection_->forward(runtime, h);
        h = post_per_layer_input_norm_->forward(runtime, h);
        out = ops::op_add(runtime, residual, h);
    }

    // 4. Per-layer scalar
    out = ops::op_mul(runtime, out, layer_scalar_.tensor());
    return out;
}

Gemma4TextModel::Gemma4TextModel(
    infinilm::runtime::Runtime &runtime,
    const Gemma4TextParsedConfig &cfg,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend)
    : cfg_(cfg) {
    const auto dtype = cfg_.dtype;
    const auto device = runtime.device();

    embed_tokens_ = this->bind_child(
        "embed_tokens",
        std::make_shared<infinilm::layers::Embedding>(runtime, cfg_.vocab_size, cfg_.hidden_size, std::nullopt, dtype));
    embed_scale_ = ops::make_filled_device_tensor(
        runtime, {1}, static_cast<float>(std::sqrt(static_cast<double>(cfg_.hidden_size))), dtype);

    if (cfg_.hidden_size_per_layer_input > 0) {
        const size_t packed_ple_dim = cfg_.num_hidden_layers * cfg_.hidden_size_per_layer_input;
        embed_tokens_per_layer_ = this->bind_child(
            "embed_tokens_per_layer",
            std::make_shared<infinilm::layers::Embedding>(
                runtime, cfg_.vocab_size_per_layer_input, packed_ple_dim, std::nullopt, dtype));
        per_layer_model_projection_ = this->bind_child(
            "per_layer_model_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, cfg_.hidden_size, packed_ple_dim, false, dtype));
        per_layer_projection_norm_ = this->bind_child(
            "per_layer_projection_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, cfg_.hidden_size_per_layer_input, cfg_.rms_norm_eps, dtype));

        ple_embed_scale_ = ops::make_filled_device_tensor(
            runtime, {1}, static_cast<float>(std::sqrt(static_cast<double>(cfg_.hidden_size_per_layer_input))), dtype);
        ple_proj_scale_ = ops::make_filled_device_tensor(
            runtime, {1}, static_cast<float>(1.0 / std::sqrt(static_cast<double>(cfg_.hidden_size))), dtype);
        ple_combine_scale_ = ops::make_filled_device_tensor(
            runtime, {1}, static_cast<float>(1.0 / std::sqrt(2.0)), dtype);
    }

    // Build at most 2 shared RoPE tables (sliding + full) across all layers.
    std::shared_ptr<infinilm::layers::RopeScalingConfig> sliding_scaling = nullptr;
    if (cfg_.sliding_rope.rope_type == "proportional") {
        sliding_scaling = std::make_shared<ProportionalRopeScalingConfig>(
            cfg_.head_dim, cfg_.sliding_rope.partial_rotary_factor, cfg_.sliding_rope.factor);
    }
    sliding_rope_ = std::make_shared<infinilm::layers::RoPE>(
        runtime, cfg_.head_dim, cfg_.head_dim, cfg_.max_position_embeddings,
        cfg_.sliding_rope.rope_theta, infinilm::layers::RoPE::Algo::GPT_NEOX,
        dtype, device, sliding_scaling);

    std::shared_ptr<infinilm::layers::RopeScalingConfig> full_scaling = nullptr;
    if (cfg_.full_rope.rope_type == "proportional") {
        full_scaling = std::make_shared<ProportionalRopeScalingConfig>(
            cfg_.global_head_dim, cfg_.full_rope.partial_rotary_factor, cfg_.full_rope.factor);
    }
    full_rope_ = std::make_shared<infinilm::layers::RoPE>(
        runtime, cfg_.global_head_dim, cfg_.global_head_dim, cfg_.max_position_embeddings,
        cfg_.full_rope.rope_theta, infinilm::layers::RoPE::Algo::GPT_NEOX,
        dtype, device, full_scaling);

    layers_.reserve(cfg_.num_hidden_layers);
    for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto rope = cfg_.is_sliding(i) ? sliding_rope_ : full_rope_;
        auto layer = this->bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4TextDecoderLayer>(
                runtime, cfg_, model_config, i, rank_info, attention_backend, std::move(rope)));
        layers_.push_back(std::move(layer));
    }

    norm_ = this->bind_child(
        "norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg_.hidden_size, cfg_.rms_norm_eps, dtype));
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("Gemma4TextModel::forward requires input_ids and position_ids");
    }
    const auto &input_ids = input.input_ids.value();
    const auto &positions = input.position_ids.value();

    // 1. Scaled word embeddings
    auto hidden_states = embed_tokens_->forward(runtime, input_ids);
    hidden_states = ops::op_mul(runtime, hidden_states, embed_scale_);

    const auto hs_shape = hidden_states->shape();
    const size_t batch_size = hs_shape[0];
    const size_t seq_len = hs_shape[1];

    // 2. Optional PLE precomputation: [batch, seq_len, num_layers, ple_dim]
    infinilm::runtime::Tensor per_layer_inputs;
    if (cfg_.hidden_size_per_layer_input > 0) {
        auto ple_tok = embed_tokens_per_layer_->forward(runtime, input_ids);
        ple_tok = ops::op_mul(runtime, ple_tok, ple_embed_scale_);
        ple_tok = ple_tok->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

        auto hs_mut = hidden_states;
        auto ple_proj = per_layer_model_projection_->forward(runtime, hs_mut);
        ple_proj = ops::op_mul(runtime, ple_proj, ple_proj_scale_);
        ple_proj = ple_proj->view({batch_size * seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});
        ple_proj = per_layer_projection_norm_->forward(runtime, ple_proj);
        ple_proj = ple_proj->view({batch_size, seq_len, cfg_.num_hidden_layers, cfg_.hidden_size_per_layer_input});

        per_layer_inputs = ops::op_mul(runtime, ops::op_add(runtime, ple_proj, ple_tok), ple_combine_scale_);
    }

    // 3. Decoder layers with per-forward KV sharing
    SharedKVMap shared_kv;
    for (size_t i = 0; i < layers_.size(); ++i) {
        infinilm::runtime::Tensor layer_ple;
        if (cfg_.hidden_size_per_layer_input > 0) {
            layer_ple = per_layer_inputs->narrow({{2, i, 1}})->contiguous(runtime)->view(
                {batch_size, seq_len, cfg_.hidden_size_per_layer_input});
        }
        try {
            hidden_states = layers_[i]->forward(positions, hidden_states, layer_ple, forward_context, shared_kv);
        } catch (const std::exception &e) {
            throw std::runtime_error("layer=" + std::to_string(i) + ": " + e.what());
        }
    }

    // 4. Final RMSNorm
    return norm_->forward(runtime, hidden_states);
}

} // namespace infinilm::models::gemma4
