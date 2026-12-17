#include "gemma4_attention.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "gemma4_ops.hpp"

#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>

namespace infinilm::models::gemma4 {

namespace {

size_t read_seq_len(
    infinilm::runtime::Runtime &runtime,
    const std::optional<size_t> &snapshot,
    const std::optional<infinilm::runtime::Tensor> &lengths) {
    if (snapshot.has_value()) {
        return snapshot.value();
    }
    if (!lengths.has_value() || !lengths.value()) {
        throw std::invalid_argument("Gemma4TextAttention requires sequence length metadata");
    }
    const auto &t = lengths.value();
    int32_t val = 0;
    if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(&val, t->data(), sizeof(val));
    } else {
        runtime.memcpyD2H(&val, t->data(), sizeof(val));
    }
    if (val < 0) {
        throw std::invalid_argument("Gemma4TextAttention negative sequence length");
    }
    return static_cast<size_t>(val);
}

} // namespace

Gemma4TextAttention::Gemma4TextAttention(
    infinilm::runtime::Runtime &runtime,
    const Gemma4TextParsedConfig &cfg,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb)
    : layer_idx_(layer_idx),
      hidden_size_(cfg.hidden_size),
      head_dim_(cfg.layer_head_dim(layer_idx)),
      sliding_window_(cfg.sliding_window),
      rms_norm_eps_(cfg.rms_norm_eps),
      is_sliding_(cfg.is_sliding(layer_idx)),
      is_kv_shared_(cfg.kv_sharing_modes.at(layer_idx) == "reuse"),
      is_kv_store_(cfg.kv_sharing_modes.at(layer_idx) == "store"),
      use_k_eq_v_(cfg.layer_use_k_eq_v(layer_idx)),
      kv_source_layer_(cfg.kv_source_layers.at(layer_idx)),
      attention_backend_(attention_backend),
      rotary_emb_(std::move(rotary_emb)) {
    runtime.assertOwnerThread();
    if (!rotary_emb_) {
        throw std::invalid_argument("Gemma4TextAttention requires non-null rotary_emb");
    }

    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    const size_t total_q_heads = cfg.num_attention_heads;
    const size_t total_kv_heads = cfg.layer_num_kv_heads(layer_idx);
    if (total_q_heads % tp_size != 0 || (total_kv_heads >= tp_size ? total_kv_heads % tp_size != 0 : tp_size % total_kv_heads != 0)) {
        throw std::invalid_argument("Gemma4TextAttention invalid TP head geometry");
    }
    num_attention_heads_ = total_q_heads / tp_size;
    num_key_value_heads_ = total_kv_heads < tp_size ? 1 : total_kv_heads / tp_size;

    const auto dtype = cfg.dtype;
    auto quant = model_config->get_quantization_method();
    const int tp_rank = rank_info.tp_rank;
    const int tp_sz = rank_info.tp_size;

    try {
        q_proj_ = this->bind_child(
            "q_proj",
            std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                runtime, hidden_size_, total_q_heads * head_dim_, quant, cfg.attention_bias,
                dtype, tp_rank, tp_sz, static_cast<int>(total_q_heads)));
        q_norm_ = this->bind_child(
            "q_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));

        if (!is_kv_shared_) {
            k_proj_ = this->bind_child(
                "k_proj",
                std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                    runtime, hidden_size_, total_kv_heads * head_dim_, quant, cfg.attention_bias,
                    dtype, tp_rank, tp_sz, static_cast<int>(total_kv_heads)));
            k_norm_ = this->bind_child(
                "k_norm",
                std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
            if (!use_k_eq_v_) {
                v_proj_ = this->bind_child(
                    "v_proj",
                    std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                        runtime, hidden_size_, total_kv_heads * head_dim_, quant, cfg.attention_bias,
                        dtype, tp_rank, tp_sz, static_cast<int>(total_kv_heads)));
            }
            v_norm_ones_ = ops::make_filled_device_tensor(runtime, {head_dim_}, 1.0f, dtype);
        }

        o_proj_ = this->bind_child(
            "o_proj",
            std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                runtime, total_q_heads * head_dim_, hidden_size_, quant, false,
                dtype, tp_rank, tp_sz, rank_info.comm));

        constexpr float kGemma4Scaling = 1.0f;
        const std::vector<int64_t> window_size = is_sliding_
                                                   ? std::vector<int64_t>{cfg.sliding_window - 1, 0}
                                                   : std::vector<int64_t>{-1, -1};
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, head_dim_, kGemma4Scaling, num_key_value_heads_,
            layer_idx_, kv_cache_k_scale_, kv_cache_v_scale_, attention_backend_,
            model_config->get_kv_quant_scheme(), window_size);
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4TextAttention::forward_static_native_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q_rope,
    const infinilm::runtime::Tensor &k_rope,
    const infinilm::runtime::Tensor &v_normed,
    infinilm::global_state::ForwardContext &forward_context,
    const infinilm::runtime::Tensor &sliding_vision_mask) const {
    const auto &meta = forward_context.attn_metadata;
    auto &kv_cache = forward_context.kv_cache_vec.at(layer_idx_);

    const size_t batch_size = q_rope->size(0);
    const size_t seq_len = q_rope->size(1);
    const size_t cache_pos = read_seq_len(runtime, meta.first_past_sequence_length, meta.past_sequence_lengths);
    const size_t total_seq_len = read_seq_len(runtime, meta.first_total_sequence_length, meta.total_sequence_lengths);

    // 5D static KV cache layout: [2, max_batch, num_kv_heads, max_seq_len, head_dim]
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    if (meta.static_prefill_host && batch_size == 1 && k_cache_layer->size(0) > 1) {
        k_cache_layer = k_cache_layer->narrow({{0, meta.static_prefill_host->physical_row, 1}});
        v_cache_layer = v_cache_layer->narrow({{0, meta.static_prefill_host->physical_row, 1}});
    }

    // Update KV cache only on non-shared layers (reuse layers alias their store layer's KV cache).
    if (!is_kv_shared_) {
        auto k_permuted = k_rope->permute({0, 2, 1, 3});
        auto v_permuted = v_normed->permute({0, 2, 1, 3});
        auto k_dst = k_cache_layer->narrow({{2, cache_pos, seq_len}});
        auto v_dst = v_cache_layer->narrow({{2, cache_pos, seq_len}});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()), k_permuted, false, k_dst);
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()), v_permuted, false, v_dst);
    }

    // Window slice: for decode (seq_len == 1) on sliding layers, directly narrow to last sliding_window tokens.
    size_t win_start = 0;
    if (is_sliding_ && seq_len == 1 && total_seq_len > static_cast<size_t>(sliding_window_)) {
        win_start = total_seq_len - static_cast<size_t>(sliding_window_);
    }
    const size_t win_len = total_seq_len - win_start;

    auto k_win = k_cache_layer->narrow({{2, win_start, win_len}})->contiguous(runtime);
    auto v_win = v_cache_layer->narrow({{2, win_start, win_len}})->contiguous(runtime);

    const size_t ngroup = num_attention_heads_ / num_key_value_heads_;
    auto Q = q_rope->permute({0, 2, 1, 3})->contiguous(runtime)->view({batch_size * num_key_value_heads_, ngroup * seq_len, head_dim_});
    auto K = k_win->view({batch_size * num_key_value_heads_, win_len, head_dim_});
    auto V = v_win->view({batch_size * num_key_value_heads_, win_len, head_dim_});
    auto K_t = K->permute({0, 2, 1});

    const auto dev_type = runtime.device().type();
    const auto selected = infini::ops::Gemm::DefaultConfig(dev_type);
    infini::ops::GemmConfig gemm_cfg{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_cfg.set_implementation_index(selected.implementation_index());

    // 1. Q @ K^T with Gemma 4 scaling = 1.0f
    auto scores = infinilm::runtime::Tensor::empty(
        runtime, {batch_size * num_key_value_heads_, ngroup * seq_len, win_len}, Q->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_cfg, Q, K_t,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0f},
        std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, scores);

    // 2. Exact causal (+ sliding window) mask + Softmax on GPU
    auto scores_3d = scores->view({batch_size * num_attention_heads_, seq_len, win_len});
    constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    if (seq_len > 1 && is_sliding_ && sliding_vision_mask) {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, policy, infini::ops::Add::DefaultConfig(dev_type),
            scores_3d, sliding_vision_mask, 1.0, scores_3d);
    } else if (seq_len > 1) {
        const int64_t rows = static_cast<int64_t>(seq_len);
        const int64_t cols = static_cast<int64_t>(win_len);
        auto mask = infinilm::runtime::Tensor::empty(runtime, {seq_len, win_len}, scores_3d->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, policy, infini::ops::Fill::DefaultConfig(dev_type),
            mask, -std::numeric_limits<double>::infinity(), mask);
        infinilm::execution::submit<infini::ops::Triu>(
            runtime, policy, infini::ops::Triu::DefaultConfig(dev_type),
            mask, cols - rows + 1, mask);
        infinilm::execution::submit<infini::ops::Tril>(
            runtime, policy, infini::ops::Tril::DefaultConfig(dev_type),
            scores_3d, cols - rows, scores_3d);
        infinilm::execution::submit<infini::ops::Add>(
            runtime, policy, infini::ops::Add::DefaultConfig(dev_type),
            scores_3d, mask, 1.0, scores_3d);

        // Lower sliding window mask when sequence exceeds sliding_window
        if (is_sliding_ && cols > sliding_window_) {
            auto win_mask = infinilm::runtime::Tensor::empty(runtime, {seq_len, win_len}, scores_3d->dtype());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, policy, infini::ops::Fill::DefaultConfig(dev_type),
                win_mask, -std::numeric_limits<double>::infinity(), win_mask);
            infinilm::execution::submit<infini::ops::Tril>(
                runtime, policy, infini::ops::Tril::DefaultConfig(dev_type),
                win_mask, cols - rows - sliding_window_, win_mask);
            infinilm::execution::submit<infini::ops::Triu>(
                runtime, policy, infini::ops::Triu::DefaultConfig(dev_type),
                scores_3d, cols - rows - sliding_window_ + 1, scores_3d);
            infinilm::execution::submit<infini::ops::Add>(
                runtime, policy, infini::ops::Add::DefaultConfig(dev_type),
                scores_3d, win_mask, 1.0, scores_3d);
        }
    }

    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, policy, infini::ops::Softmax::DefaultConfig(dev_type),
        scores_3d, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores_3d);

    // 3. Softmax(scores) @ V
    auto out = infinilm::runtime::Tensor::empty(
        runtime, {batch_size * num_key_value_heads_, ngroup * seq_len, head_dim_}, scores->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_cfg, scores, V,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0f},
        std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, out);

    return out->view({batch_size, num_attention_heads_, seq_len, head_dim_})
        ->permute({0, 2, 1, 3})
        ->contiguous(runtime)
        ->view({batch_size, seq_len, num_attention_heads_ * head_dim_});
}

infinilm::runtime::Tensor Gemma4TextAttention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context,
    SharedKVMap &shared_kv,
    const infinilm::runtime::Tensor &sliding_vision_mask) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_mut = hidden_states;
    const auto shape = hidden_states->shape();
    const size_t batch_size = shape[0];
    const size_t seq_len = shape[1];
    const bool is_static = (attention_backend_ == backends::AttentionBackend::STATIC_ATTN);

    if (!is_static) {
        ASSERT_EQ(batch_size, 1);
    }

    infinilm::runtime::Tensor pos_for_rope = positions;
    const auto pos_shape = positions->shape();
    if (is_static) {
        if (pos_shape.size() == 2) {
            ASSERT_EQ(pos_shape[0], batch_size);
            ASSERT_EQ(pos_shape[1], seq_len);
            pos_for_rope = positions->contiguous(runtime);
        } else if (pos_shape.size() == 1) {
            ASSERT_EQ(batch_size, 1);
            ASSERT_EQ(pos_shape[0], seq_len);
            pos_for_rope = positions->contiguous(runtime)->view({1, seq_len});
        } else {
            throw std::runtime_error("Gemma4TextAttention: unexpected position_ids shape (static)");
        }
    } else {
        if (pos_shape.size() == 2) {
            pos_for_rope = positions->narrow({{0, 0, 1}})->contiguous(runtime)->view({pos_shape[1]});
        } else if (pos_shape.size() == 1) {
            pos_for_rope = positions;
        } else {
            throw std::runtime_error("Gemma4TextAttention: unexpected position_ids shape (paged)");
        }
    }

    // 1. Q projection -> Q RMSNorm -> RoPE
    auto q = q_proj_->forward(runtime, hidden_mut);
    q = q_norm_->forward(runtime, q->view({batch_size * seq_len, num_attention_heads_, head_dim_}));
    infinilm::runtime::Tensor q_reshaped = is_static
                                             ? q->view({batch_size, seq_len, num_attention_heads_, head_dim_})
                                             : q->view({seq_len, num_attention_heads_, head_dim_});
    rotary_emb_->forward(runtime, q_reshaped, pos_for_rope, true);

    // 2. K, V projection/norm/RoPE or KV reuse
    infinilm::runtime::Tensor k_reshaped;
    infinilm::runtime::Tensor v_reshaped;
    if (!is_kv_shared_) {
        auto k_raw = k_proj_->forward(runtime, hidden_mut);
        auto v_raw = use_k_eq_v_ ? k_raw : v_proj_->forward(runtime, hidden_mut);

        auto k_normed = k_norm_->forward(runtime, k_raw->view({batch_size * seq_len, num_key_value_heads_, head_dim_}));
        k_reshaped = is_static
                       ? k_normed->view({batch_size, seq_len, num_key_value_heads_, head_dim_})
                       : k_normed->view({seq_len, num_key_value_heads_, head_dim_});
        rotary_emb_->forward(runtime, k_reshaped, pos_for_rope, true);

        auto v_normed = ops::op_rms_norm_unscaled(
            runtime,
            v_raw->view({batch_size * seq_len, num_key_value_heads_, head_dim_}),
            v_norm_ones_,
            static_cast<float>(rms_norm_eps_));
        v_reshaped = is_static
                       ? v_normed->view({batch_size, seq_len, num_key_value_heads_, head_dim_})
                       : v_normed->view({seq_len, num_key_value_heads_, head_dim_});

        if (is_kv_store_) {
            shared_kv[layer_idx_] = {k_reshaped, v_reshaped};
        }
    } else {
        auto it = shared_kv.find(static_cast<size_t>(kv_source_layer_));
        if (it == shared_kv.end()) {
            throw std::runtime_error("Gemma4TextAttention: missing shared KV from source layer "
                                     + std::to_string(kv_source_layer_));
        }
        k_reshaped = it->second.first;
        v_reshaped = it->second.second;
    }

    // 3. Attention + output projection
    infinilm::runtime::Tensor attn_out;
    if (is_static) {
        attn_out = forward_static_native_(runtime, q_reshaped, k_reshaped, v_reshaped, forward_context, sliding_vision_mask);
    } else {
        attn_out = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);
    }
    return o_proj_->forward(runtime, attn_out);
}

} // namespace infinilm::models::gemma4
