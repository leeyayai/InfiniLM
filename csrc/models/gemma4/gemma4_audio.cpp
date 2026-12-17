#include "gemma4_audio.hpp"
#include "gemma4_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

namespace {

inline double effective_gradient_clipping(double cfg_clip, infinilm::runtime::DataType dtype) {
    double dtype_max = 3.4028234e38;
    if (dtype == infinilm::runtime::DataType::kFloat16) {
        dtype_max = 65504.0;
    } else if (dtype == infinilm::runtime::DataType::kBFloat16) {
        dtype_max = 3.38953139e38;
    }
    return std::min(cfg_clip, dtype_max);
}

inline infinilm::runtime::Tensor upload_float_vec(
    infinilm::runtime::Runtime &runtime,
    const std::vector<float> &vals,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype) {
    auto dst = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    if (dtype == infinilm::runtime::DataType::kFloat32) {
        auto src = infinilm::runtime::Tensor::from_blob(
            const_cast<float *>(vals.data()), shape, dtype, cpu);
        dst->copy_from(runtime, src);
    } else if (dtype == infinilm::runtime::DataType::kBFloat16) {
        std::vector<bf16_t> buf(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            buf[i] = ::utils::cast<bf16_t, float>(vals[i]);
        }
        auto src = infinilm::runtime::Tensor::from_blob(buf.data(), shape, dtype, cpu);
        dst->copy_from(runtime, src);
    } else if (dtype == infinilm::runtime::DataType::kFloat16) {
        std::vector<fp16_t> buf(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            buf[i] = ::utils::cast<fp16_t, float>(vals[i]);
        }
        auto src = infinilm::runtime::Tensor::from_blob(buf.data(), shape, dtype, cpu);
        dst->copy_from(runtime, src);
    } else {
        throw std::invalid_argument("Gemma4Audio upload_float_vec unsupported dtype");
    }
    runtime.syncStream();
    return dst;
}

inline std::vector<uint8_t> read_mask_to_host(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &mask,
    size_t seq_len) {
    if (!mask) {
        return std::vector<uint8_t>(seq_len, 1);
    }
    auto m = mask->is_contiguous() ? mask : mask->contiguous(runtime);
    const size_t n = m->numel();
    if (n != seq_len) {
        throw std::invalid_argument(
            "Gemma4AudioModel: input_features_mask numel (" + std::to_string(n)
            + ") != input_features time steps (" + std::to_string(seq_len) + ")");
    }
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    auto copy_bytes = [&](void *dst, size_t bytes) {
        if (m->device() == cpu) {
            std::memcpy(dst, m->data(), bytes);
        } else {
            runtime.memcpyD2H(dst, m->data(), bytes);
            runtime.syncStream();
        }
    };
    std::vector<uint8_t> out(n, 0);
    const auto dt = m->dtype();
    if (dt == infinilm::runtime::DataType::kBool || dt == infinilm::runtime::DataType::kUInt8) {
        std::vector<uint8_t> raw(n);
        copy_bytes(raw.data(), n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = raw[i] ? 1 : 0;
        }
    } else if (dt == infinilm::runtime::DataType::kInt64) {
        std::vector<int64_t> raw(n);
        copy_bytes(raw.data(), n * sizeof(int64_t));
        for (size_t i = 0; i < n; ++i) {
            out[i] = raw[i] != 0 ? 1 : 0;
        }
    } else if (dt == infinilm::runtime::DataType::kInt32) {
        std::vector<int32_t> raw(n);
        copy_bytes(raw.data(), n * sizeof(int32_t));
        for (size_t i = 0; i < n; ++i) {
            out[i] = raw[i] != 0 ? 1 : 0;
        }
    } else if (dt == infinilm::runtime::DataType::kFloat32) {
        std::vector<float> raw(n);
        copy_bytes(raw.data(), n * sizeof(float));
        for (size_t i = 0; i < n; ++i) {
            out[i] = raw[i] != 0.0f ? 1 : 0;
        }
    } else {
        throw std::invalid_argument("Gemma4AudioModel: unsupported input_features_mask dtype");
    }
    return out;
}

inline void maybe_dump_audio_f32(
    infinilm::runtime::Runtime &runtime,
    const char *tag,
    const infinilm::runtime::Tensor &t) {
    const char *dir = std::getenv("GEMMA4_AUDIO_DUMP_DIR");
    if (!dir || !*dir || !t) {
        return;
    }
    auto c = t->is_contiguous() ? t : t->contiguous(runtime);
    const size_t n = c->numel();
    std::vector<float> out(n, 0.0f);
    if (c->dtype() == infinilm::runtime::DataType::kBFloat16) {
        std::vector<uint16_t> raw(n);
        runtime.memcpyD2H(raw.data(), c->data(), n * sizeof(uint16_t));
        runtime.syncStream();
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(raw[i]) << 16;
            std::memcpy(&out[i], &u, sizeof(float));
        }
    } else if (c->dtype() == infinilm::runtime::DataType::kFloat32) {
        runtime.memcpyD2H(out.data(), c->data(), n * sizeof(float));
        runtime.syncStream();
    } else if (c->dtype() == infinilm::runtime::DataType::kFloat16) {
        std::vector<fp16_t> raw(n);
        runtime.memcpyD2H(raw.data(), c->data(), n * sizeof(fp16_t));
        runtime.syncStream();
        for (size_t i = 0; i < n; ++i) {
            out[i] = ::utils::cast<float, fp16_t>(raw[i]);
        }
    }
    std::ofstream ofs(std::string(dir) + "/lm_audio_" + tag + ".bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(out.data()), n * sizeof(float));
}

} // namespace

// ---------------------------------------------------------------------------
// Gemma4WeightHolder
// ---------------------------------------------------------------------------
Gemma4WeightHolder::Gemma4WeightHolder(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype) {
    weight_ = infinilm::weights::Weight(runtime, shape, dtype);
    this->bind_weight("weight", weight_);
}

// ---------------------------------------------------------------------------
// Gemma4AudioSubSampleConvProjectionLayer
// ---------------------------------------------------------------------------
Gemma4AudioSubSampleConvProjectionLayer::Gemma4AudioSubSampleConvProjectionLayer(
    infinilm::runtime::Runtime &runtime,
    size_t in_channels,
    size_t out_channels,
    double norm_eps,
    infinilm::runtime::DataType dtype)
    : out_channels_(out_channels), norm_eps_(norm_eps), dtype_(dtype) {
    conv_ = this->bind_child(
        "conv",
        std::make_shared<Gemma4WeightHolder>(runtime, infinilm::runtime::Shape{out_channels, in_channels, 3, 3}, dtype));
    norm_ = this->bind_child(
        "norm",
        std::make_shared<Gemma4WeightHolder>(runtime, infinilm::runtime::Shape{out_channels}, dtype));
}

infinilm::runtime::Tensor Gemma4AudioSubSampleConvProjectionLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    std::vector<uint8_t> &mask_host) const {
    auto x = hidden_states;
    const size_t T = x->size(2);
    const size_t F = x->size(3);

    bool has_padding = false;
    for (uint8_t v : mask_host) {
        if (v == 0) {
            has_padding = true;
            break;
        }
    }
    if (has_padding) {
        std::vector<float> m_vals(T, 0.0f);
        for (size_t t = 0; t < T; ++t) {
            m_vals[t] = mask_host[t] ? 1.0f : 0.0f;
        }
        auto m_dev = upload_float_vec(runtime, m_vals, {1, 1, T, 1}, dtype_);
        x = ops::op_mul(runtime, x, m_dev);
    }

    auto conv_out = ops::op_conv2d(
        runtime, x, conv_->weight(), /*stride=*/{2, 2}, /*padding=*/{1, 1}, /*dilation=*/{1, 1}, /*groups=*/1);
    const size_t T_out = conv_out->size(2);
    const size_t F_out = conv_out->size(3);

    // [1, C_out, T_out, F_out] -> [T_out * F_out, C_out] -> LayerNorm -> ReLU -> [1, C_out, T_out, F_out]
    auto nhwc = conv_out->permute({0, 2, 3, 1})->contiguous(runtime);
    auto flat = nhwc->view({T_out * F_out, out_channels_});
    auto normed = ops::op_layer_norm_no_bias(runtime, flat, norm_->weight(), static_cast<float>(norm_eps_));
    auto act = ops::op_relu(runtime, normed);
    auto out = act->view({1, T_out, F_out, out_channels_})->permute({0, 3, 1, 2})->contiguous(runtime);

    // Downsample mask by stride 2 (mask[:, ::2])
    std::vector<uint8_t> next_mask;
    next_mask.reserve(T_out);
    for (size_t t = 0; t < T; t += 2) {
        next_mask.push_back(mask_host[t]);
    }
    mask_host = std::move(next_mask);
    (void)F;
    return out;
}

// ---------------------------------------------------------------------------
// Gemma4AudioSubSampleConvProjection
// ---------------------------------------------------------------------------
Gemma4AudioSubSampleConvProjection::Gemma4AudioSubSampleConvProjection(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioParsedConfig &cfg) {
    const size_t c0 = cfg.subsampling_conv_channels[0];
    const size_t c1 = cfg.subsampling_conv_channels[1];
    layer0_ = this->bind_child(
        "layer0",
        std::make_shared<Gemma4AudioSubSampleConvProjectionLayer>(runtime, 1, c0, cfg.rms_norm_eps, cfg.dtype));
    layer1_ = this->bind_child(
        "layer1",
        std::make_shared<Gemma4AudioSubSampleConvProjectionLayer>(runtime, c0, c1, cfg.rms_norm_eps, cfg.dtype));
    const size_t proj_in_dim = (c0 / 4) * c1;
    input_proj_linear_ = this->bind_child(
        "input_proj_linear",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, proj_in_dim, cfg.hidden_size, /*bias=*/false, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioSubSampleConvProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_features,
    std::vector<uint8_t> &mask_host) const {
    auto x = input_features->is_contiguous() ? input_features : input_features->contiguous(runtime);
    const size_t T = x->size(0);
    const size_t F = x->size(1);
    x = x->view({1, 1, T, F});
    x = layer0_->forward(runtime, x, mask_host);
    x = layer1_->forward(runtime, x, mask_host);

    const size_t C_out = x->size(1);
    const size_t T_out = x->size(2);
    const size_t F_out = x->size(3);
    // [1, C, T_out, F_out] -> permute(0, 2, 3, 1) -> [T_out, F_out * C]
    auto flat = x->permute({0, 2, 3, 1})->contiguous(runtime)->view({T_out, F_out * C_out});
    return input_proj_linear_->forward(runtime, flat);
}

// ---------------------------------------------------------------------------
// Gemma4AudioFeedForward
// ---------------------------------------------------------------------------
Gemma4AudioFeedForward::Gemma4AudioFeedForward(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioParsedConfig &cfg)
    : gradient_clipping_(effective_gradient_clipping(cfg.gradient_clipping, cfg.dtype)) {
    residual_scale_ = ops::make_filled_device_tensor(
        runtime, {1}, static_cast<float>(cfg.residual_weight), cfg.dtype);
    pre_layer_norm_ = this->bind_child(
        "pre_layer_norm",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    post_layer_norm_ = this->bind_child(
        "post_layer_norm",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    ffw_layer_1_ = this->bind_child(
        "ffw_layer_1",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size, cfg.hidden_size * 4, cfg.use_clipped_linears, cfg.dtype));
    ffw_layer_2_ = this->bind_child(
        "ffw_layer_2",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size * 4, cfg.hidden_size, cfg.use_clipped_linears, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioFeedForward::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto x = ops::op_clamp_scalar(runtime, hidden_states, -gradient_clipping_, gradient_clipping_);
    x = pre_layer_norm_->forward(runtime, x);
    x = ffw_layer_1_->forward(runtime, x);
    x = ops::op_silu(runtime, x);
    x = ffw_layer_2_->forward(runtime, x);
    x = ops::op_clamp_scalar(runtime, x, -gradient_clipping_, gradient_clipping_);
    x = post_layer_norm_->forward(runtime, x);
    x = ops::op_mul(runtime, x, residual_scale_);
    return ops::op_add(runtime, hidden_states, x);
}

// ---------------------------------------------------------------------------
// Gemma4AudioLightConv1d
// ---------------------------------------------------------------------------
Gemma4AudioLightConv1d::Gemma4AudioLightConv1d(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioParsedConfig &cfg)
    : hidden_size_(cfg.hidden_size),
      kernel_size_(cfg.conv_kernel_size),
      gradient_clipping_(effective_gradient_clipping(cfg.gradient_clipping, cfg.dtype)),
      dtype_(cfg.dtype) {
    pre_layer_norm_ = this->bind_child(
        "pre_layer_norm",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    conv_norm_ = this->bind_child(
        "conv_norm",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    linear_start_ = this->bind_child(
        "linear_start",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size, cfg.hidden_size * 2, cfg.use_clipped_linears, cfg.dtype));
    linear_end_ = this->bind_child(
        "linear_end",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size, cfg.hidden_size, cfg.use_clipped_linears, cfg.dtype));
    depthwise_conv1d_ = this->bind_child(
        "depthwise_conv1d",
        std::make_shared<Gemma4WeightHolder>(
            runtime, infinilm::runtime::Shape{cfg.hidden_size, 1, cfg.conv_kernel_size}, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioLightConv1d::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    const size_t T = hidden_states->size(0);
    auto x = pre_layer_norm_->forward(runtime, hidden_states);
    x = linear_start_->forward(runtime, x); // [T, 2*H]

    // GLU(dim=-1): a * sigmoid(b)
    auto a = x->narrow({{1, 0, hidden_size_}})->contiguous(runtime);
    auto b = x->narrow({{1, hidden_size_, hidden_size_}})->contiguous(runtime);
    x = ops::op_mul(runtime, a, ops::op_sigmoid(runtime, b)); // [T, H]

    // Causal depthwise Conv1d: [T, H] -> [1, H, T] -> left_pad(k-1) -> Conv1d(groups=H) -> [T, H]
    auto x_ncl = x->permute({1, 0})->contiguous(runtime)->view({1, hidden_size_, T});
    const size_t left_pad = kernel_size_ - 1;
    infinilm::runtime::Tensor conv_in = x_ncl;
    if (left_pad > 0) {
        auto pad_zeros = ops::op_zeros(runtime, {1, hidden_size_, left_pad}, dtype_);
        conv_in = ops::op_cat(runtime, {pad_zeros, x_ncl}, /*dim=*/2);
    }
    auto conv_out = ops::op_conv1d(
        runtime, conv_in, depthwise_conv1d_->weight(),
        /*stride=*/{1}, /*padding=*/{0}, /*dilation=*/{1},
        /*groups=*/static_cast<int64_t>(hidden_size_));
    x = conv_out->view({hidden_size_, T})->permute({1, 0})->contiguous(runtime);

    x = ops::op_clamp_scalar(runtime, x, -gradient_clipping_, gradient_clipping_);
    x = conv_norm_->forward(runtime, x);
    x = ops::op_silu(runtime, x);
    x = linear_end_->forward(runtime, x);
    return ops::op_add(runtime, hidden_states, x);
}

// ---------------------------------------------------------------------------
// Gemma4AudioAttention
// ---------------------------------------------------------------------------
Gemma4AudioAttention::Gemma4AudioAttention(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioParsedConfig &cfg)
    : hidden_size_(cfg.hidden_size),
      num_heads_(cfg.num_attention_heads),
      head_dim_(cfg.hidden_size / cfg.num_attention_heads),
      chunk_size_(cfg.attention_chunk_size),
      max_past_horizon_(cfg.attention_context_left - 1),
      max_future_horizon_(cfg.attention_context_right),
      context_size_(cfg.attention_chunk_size + (cfg.attention_context_left - 1) + cfg.attention_context_right),
      softcap_(cfg.attention_logit_cap),
      q_scale_(std::pow(static_cast<double>(head_dim_), -0.5) / std::log(2.0)),
      dtype_(cfg.dtype) {
    const double k_scale = std::log(1.0 + std::exp(1.0)) / std::log(2.0);
    k_scale_tensor_ = ops::make_filled_device_tensor(runtime, {1}, static_cast<float>(k_scale), dtype_);
    cap_inv_tensor_ = ops::make_filled_device_tensor(
        runtime, {1}, static_cast<float>(2.0 / softcap_), dtype_);
    cap_2x_tensor_ = ops::make_filled_device_tensor(
        runtime, {1}, static_cast<float>(2.0 * softcap_), dtype_);
    cap_neg_tensor_ = ops::make_filled_device_tensor(
        runtime, {1}, static_cast<float>(-softcap_), dtype_);

    q_proj_ = this->bind_child(
        "q_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, num_heads_ * head_dim_, cfg.use_clipped_linears, dtype_));
    k_proj_ = this->bind_child(
        "k_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, num_heads_ * head_dim_, cfg.use_clipped_linears, dtype_));
    v_proj_ = this->bind_child(
        "v_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, num_heads_ * head_dim_, cfg.use_clipped_linears, dtype_));
    post_ = this->bind_child(
        "post",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, hidden_size_, hidden_size_, cfg.use_clipped_linears, dtype_));
    relative_k_proj_ = this->bind_child(
        "relative_k_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size_, num_heads_ * head_dim_, /*bias=*/false, dtype_));
    per_dim_scale_ = infinilm::weights::Weight(runtime, {head_dim_}, dtype_);
    this->bind_weight("per_dim_scale", per_dim_scale_);
}

void Gemma4AudioAttention::ensure_q_dim_scale_cached(infinilm::runtime::Runtime &runtime) const {
    if (q_dim_scale_cached_) {
        return;
    }
    infinilm::runtime::Tensor t = per_dim_scale_;
    auto c = t->is_contiguous() ? t : t->contiguous(runtime);
    std::vector<float> vals(head_dim_, 0.0f);
    if (c->dtype() == infinilm::runtime::DataType::kBFloat16) {
        std::vector<uint16_t> raw(head_dim_);
        runtime.memcpyD2H(raw.data(), c->data(), head_dim_ * sizeof(uint16_t));
        runtime.syncStream();
        for (size_t i = 0; i < head_dim_; ++i) {
            uint32_t u = static_cast<uint32_t>(raw[i]) << 16;
            std::memcpy(&vals[i], &u, sizeof(float));
        }
    } else if (c->dtype() == infinilm::runtime::DataType::kFloat32) {
        runtime.memcpyD2H(vals.data(), c->data(), head_dim_ * sizeof(float));
        runtime.syncStream();
    } else if (c->dtype() == infinilm::runtime::DataType::kFloat16) {
        std::vector<fp16_t> raw(head_dim_);
        runtime.memcpyD2H(raw.data(), c->data(), head_dim_ * sizeof(fp16_t));
        runtime.syncStream();
        for (size_t i = 0; i < head_dim_; ++i) {
            vals[i] = ::utils::cast<float, fp16_t>(raw[i]);
        }
    }
    for (size_t i = 0; i < head_dim_; ++i) {
        const double v = static_cast<double>(vals[i]);
        const double sp = (v > 20.0) ? v : std::log1p(std::exp(v));
        vals[i] = static_cast<float>(q_scale_ * sp);
    }
    q_dim_scale_2d_ = upload_float_vec(runtime, vals, {1, head_dim_}, dtype_);
    q_dim_scale_cached_ = true;
}

infinilm::runtime::Tensor Gemma4AudioAttention::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &pos_embed,
    const std::vector<infinilm::runtime::Tensor> &block_masks) const {
    ensure_q_dim_scale_cached(runtime);

    const size_t T = hidden_states->size(0);
    const size_t num_blocks = (T + chunk_size_ - 1) / chunk_size_;
    const size_t padded_T = num_blocks * chunk_size_;
    const size_t q_pad = padded_T - T;

    // 1. Q, K, V projections + per-dim / constant scaling
    auto q = q_proj_->forward(runtime, hidden_states); // [T, H]
    q = ops::op_mul(runtime, q->view({T * num_heads_, head_dim_}), q_dim_scale_2d_)
            ->view({T, num_heads_, head_dim_});

    auto k = ops::op_mul(runtime, k_proj_->forward(runtime, hidden_states), k_scale_tensor_)
                 ->view({T, num_heads_, head_dim_});
    auto v = v_proj_->forward(runtime, hidden_states)->view({T, num_heads_, head_dim_});

    // Pad Q on the right to num_blocks * chunk_size
    if (q_pad > 0) {
        auto z = ops::op_zeros(runtime, {q_pad, num_heads_, head_dim_}, dtype_);
        q = ops::op_cat(runtime, {q, z}, /*dim=*/0);
    }
    // Pad K and V on left by max_past_horizon, on right by max_future_horizon + chunk_size - 1
    const size_t kv_right_pad = max_future_horizon_ + chunk_size_ - 1;
    std::vector<infinilm::runtime::Tensor> k_parts;
    std::vector<infinilm::runtime::Tensor> v_parts;
    if (max_past_horizon_ > 0) {
        auto z_left = ops::op_zeros(runtime, {max_past_horizon_, num_heads_, head_dim_}, dtype_);
        k_parts.push_back(z_left);
        v_parts.push_back(z_left);
    }
    k_parts.push_back(k);
    v_parts.push_back(v);
    if (kv_right_pad > 0) {
        auto z_right = ops::op_zeros(runtime, {kv_right_pad, num_heads_, head_dim_}, dtype_);
        k_parts.push_back(z_right);
        v_parts.push_back(z_right);
    }
    auto k_padded = ops::op_cat(runtime, k_parts, /*dim=*/0);
    auto v_padded = ops::op_cat(runtime, v_parts, /*dim=*/0);

    // 2. Relative K projection: [pos_len, H] -> [num_heads, head_dim, pos_len]
    const size_t pos_len = pos_embed->size(0);
    auto pos_embed_mut = pos_embed;
    auto rel_k = relative_k_proj_->forward(runtime, pos_embed_mut)
                     ->view({pos_len, num_heads_, head_dim_})
                     ->permute({1, 2, 0})
                     ->contiguous(runtime);
    const size_t rel_pad = context_size_ + 1 - pos_len;
    infinilm::runtime::Tensor rel_pad_zeros;
    if (rel_pad > 0) {
        rel_pad_zeros = ops::op_zeros(runtime, {num_heads_, chunk_size_, rel_pad}, dtype_);
    }

    // 3. Block-wise local relative attention on GPU
    std::vector<infinilm::runtime::Tensor> block_outs;
    block_outs.reserve(num_blocks);

    for (size_t b = 0; b < num_blocks; ++b) {
        const size_t start = b * chunk_size_;
        auto q_b = q->narrow({{0, start, chunk_size_}})
                       ->permute({1, 0, 2})
                       ->contiguous(runtime); // [num_heads, chunk_size, head_dim]
        auto k_b = k_padded->narrow({{0, start, context_size_}})
                       ->permute({1, 2, 0})
                       ->contiguous(runtime); // [num_heads, head_dim, context_size]
        auto v_b = v_padded->narrow({{0, start, context_size_}})
                       ->permute({1, 0, 2})
                       ->contiguous(runtime); // [num_heads, context_size, head_dim]

        // matrix_ac: [num_heads, chunk_size, context_size]
        auto ac = infinilm::runtime::Tensor::empty(runtime, {num_heads_, chunk_size_, context_size_}, dtype_);
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime,
            infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(runtime.device().type()),
            q_b, k_b,
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<float>{1.0f},
            std::optional<float>{0.0f},
            std::optional<int>{},
            std::optional<int>{},
            ac);

        // matrix_bd: [num_heads, chunk_size, pos_len] -> _rel_shift -> [num_heads, chunk_size, context_size]
        auto bd_raw = infinilm::runtime::Tensor::empty(runtime, {num_heads_, chunk_size_, pos_len}, dtype_);
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime,
            infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(runtime.device().type()),
            q_b, rel_k,
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<float>{1.0f},
            std::optional<float>{0.0f},
            std::optional<int>{},
            std::optional<int>{},
            bd_raw);
        auto bd_padded = (rel_pad > 0)
                           ? ops::op_cat(runtime, {bd_raw, rel_pad_zeros}, /*dim=*/2)
                           : bd_raw;
        auto bd = bd_padded->view({num_heads_, chunk_size_ * (context_size_ + 1)})
                      ->narrow({{1, 0, chunk_size_ * context_size_}})
                      ->contiguous(runtime)
                      ->view({num_heads_, chunk_size_, context_size_});

        auto logits = ops::op_add(runtime, ac, bd);
        if (softcap_ > 0.0) {
            logits = ops::op_logit_softcap(runtime, logits, cap_inv_tensor_, cap_2x_tensor_, cap_neg_tensor_);
        }
        // Apply additive block mask [1, chunk_size, context_size]
        logits = ops::op_add(runtime, logits, block_masks[b]);

        auto probs = infinilm::runtime::Tensor::empty(runtime, logits->shape(), dtype_);
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, infini::ops::Softmax::DefaultConfig(runtime.device().type()),
            logits, std::int64_t{-1}, std::optional<infini::ops::DataType>{}, probs);

        auto ctx_b = infinilm::runtime::Tensor::empty(runtime, {num_heads_, chunk_size_, head_dim_}, dtype_);
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime,
            infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(runtime.device().type()),
            probs, v_b,
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<float>{1.0f},
            std::optional<float>{0.0f},
            std::optional<int>{},
            std::optional<int>{},
            ctx_b);

        auto out_b = ctx_b->permute({1, 0, 2})->contiguous(runtime)->view({chunk_size_, hidden_size_});
        block_outs.push_back(std::move(out_b));
    }

    auto attn_out = (block_outs.size() == 1) ? block_outs[0] : ops::op_cat(runtime, block_outs, /*dim=*/0);
    if (q_pad > 0) {
        attn_out = attn_out->narrow({{0, 0, T}})->contiguous(runtime);
    }
    return post_->forward(runtime, attn_out);
}

// ---------------------------------------------------------------------------
// Gemma4AudioLayer
// ---------------------------------------------------------------------------
Gemma4AudioLayer::Gemma4AudioLayer(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioParsedConfig &cfg)
    : gradient_clipping_(effective_gradient_clipping(cfg.gradient_clipping, cfg.dtype)) {
    feed_forward1_ = this->bind_child(
        "feed_forward1", std::make_shared<Gemma4AudioFeedForward>(runtime, cfg));
    feed_forward2_ = this->bind_child(
        "feed_forward2", std::make_shared<Gemma4AudioFeedForward>(runtime, cfg));
    self_attn_ = this->bind_child(
        "self_attn", std::make_shared<Gemma4AudioAttention>(runtime, cfg));
    lconv1d_ = this->bind_child(
        "lconv1d", std::make_shared<Gemma4AudioLightConv1d>(runtime, cfg));
    norm_pre_attn_ = this->bind_child(
        "norm_pre_attn",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    norm_post_attn_ = this->bind_child(
        "norm_post_attn",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    norm_out_ = this->bind_child(
        "norm_out",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &pos_embed,
    const std::vector<infinilm::runtime::Tensor> &block_masks) const {
    static thread_local int call_idx = 0;
    const bool dump_l0 = (std::getenv("GEMMA4_AUDIO_L0_DUMP") != nullptr) && (call_idx % 12 == 0);
    ++call_idx;

    auto x = feed_forward1_->forward(runtime, hidden_states);
    if (dump_l0) {
        maybe_dump_audio_f32(runtime, "l0_ffw1", x);
    }
    auto residual = x;

    x = ops::op_clamp_scalar(runtime, x, -gradient_clipping_, gradient_clipping_);
    x = norm_pre_attn_->forward(runtime, x);
    x = self_attn_->forward(runtime, x, pos_embed, block_masks);
    if (dump_l0) {
        maybe_dump_audio_f32(runtime, "l0_attn_raw", x);
    }
    x = ops::op_clamp_scalar(runtime, x, -gradient_clipping_, gradient_clipping_);
    x = norm_post_attn_->forward(runtime, x);
    x = ops::op_add(runtime, residual, x);
    if (dump_l0) {
        maybe_dump_audio_f32(runtime, "l0_after_attn", x);
    }

    x = lconv1d_->forward(runtime, x);
    if (dump_l0) {
        maybe_dump_audio_f32(runtime, "l0_lconv", x);
    }
    x = feed_forward2_->forward(runtime, x);
    if (dump_l0) {
        maybe_dump_audio_f32(runtime, "l0_ffw2", x);
    }
    x = ops::op_clamp_scalar(runtime, x, -gradient_clipping_, gradient_clipping_);
    return norm_out_->forward(runtime, x);
}

// ---------------------------------------------------------------------------
// Gemma4AudioModel
// ---------------------------------------------------------------------------
Gemma4AudioModel::Gemma4AudioModel(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioParsedConfig &cfg)
    : cfg_(cfg) {
    // Precompute sinusoidal relative positional encodings: [context_size/2 + 1, hidden_size]
    const size_t context_size = cfg.attention_chunk_size + (cfg.attention_context_left - 1) + cfg.attention_context_right;
    const size_t pos_len = context_size / 2 + 1;
    const size_t half = cfg.hidden_size / 2;
    const double log_inc = std::log(10000.0) / static_cast<double>(std::max<size_t>(half - 1, 1));
    std::vector<double> inv_ts(half);
    for (size_t i = 0; i < half; ++i) {
        inv_ts[i] = std::exp(-static_cast<double>(i) * log_inc);
    }
    std::vector<float> pos_vals(pos_len * cfg.hidden_size, 0.0f);
    for (size_t p = 0; p < pos_len; ++p) {
        const double pos_id = static_cast<double>(context_size / 2 - p);
        for (size_t i = 0; i < half; ++i) {
            const double angle = pos_id * inv_ts[i];
            pos_vals[p * cfg.hidden_size + i] = static_cast<float>(std::sin(angle));
            pos_vals[p * cfg.hidden_size + half + i] = static_cast<float>(std::cos(angle));
        }
    }
    rel_pos_embed_ = upload_float_vec(runtime, pos_vals, {pos_len, cfg.hidden_size}, cfg.dtype);

    subsample_conv_projection_ = this->bind_child(
        "subsample_conv_projection",
        std::make_shared<Gemma4AudioSubSampleConvProjection>(runtime, cfg));

    layers_.reserve(cfg.num_hidden_layers);
    for (size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        layers_.push_back(this->bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4AudioLayer>(runtime, cfg)));
    }

    output_proj_ = this->bind_child(
        "output_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, cfg.hidden_size, cfg.output_proj_dims, /*bias=*/true, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4AudioModel::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_features,
    const infinilm::runtime::Tensor &input_features_mask) const {
    auto feat = input_features->is_contiguous() ? input_features : input_features->contiguous(runtime);
    if (feat->ndim() == 3 && feat->size(0) == 1) {
        feat = feat->squeeze(0);
    }
    if (feat->ndim() != 2) {
        throw std::invalid_argument("Gemma4AudioModel expects input_features [T, mel_bins] or [1, T, mel_bins]");
    }
    const size_t T_in = feat->size(0);
    std::vector<uint8_t> mask_host = read_mask_to_host(runtime, input_features_mask, T_in);

    // 1. Subsampling Conv2d projection
    auto hidden_states = subsample_conv_projection_->forward(runtime, feat, mask_host);
    maybe_dump_audio_f32(runtime, "subsample", hidden_states);

    const size_t T = hidden_states->size(0);
    const size_t chunk_size = cfg_.attention_chunk_size;
    const int64_t max_past = static_cast<int64_t>(cfg_.attention_context_left) - 1;
    const int64_t max_future = static_cast<int64_t>(cfg_.attention_context_right);
    const size_t context_size = chunk_size + static_cast<size_t>(max_past) + static_cast<size_t>(max_future);
    const size_t num_blocks = (T + chunk_size - 1) / chunk_size;
    const float invalid_val = static_cast<float>(cfg_.attention_invalid_logits_value);

    // 2. Build blocked local attention masks [1, chunk_size, context_size] per block
    std::vector<infinilm::runtime::Tensor> block_masks;
    block_masks.reserve(num_blocks);
    for (size_t b = 0; b < num_blocks; ++b) {
        std::vector<float> m_vals(chunk_size * context_size, invalid_val);
        for (size_t ql = 0; ql < chunk_size; ++ql) {
            const int64_t q_idx = static_cast<int64_t>(b * chunk_size + ql);
            const bool q_valid = (q_idx >= 0 && static_cast<size_t>(q_idx) < T && mask_host[static_cast<size_t>(q_idx)] != 0);
            for (size_t kl = 0; kl < context_size; ++kl) {
                const int64_t k_idx = static_cast<int64_t>(b * chunk_size + kl) - max_past;
                const bool k_valid = (k_idx >= 0 && static_cast<size_t>(k_idx) < T && mask_host[static_cast<size_t>(k_idx)] != 0);
                const int64_t dist = q_idx - k_idx;
                const bool in_win = (dist >= 0 && dist < max_past) || (dist < 0 && -dist < max_future);
                if (q_valid && k_valid && in_win) {
                    m_vals[ql * context_size + kl] = 0.0f;
                }
            }
        }
        block_masks.push_back(upload_float_vec(runtime, m_vals, {1, chunk_size, context_size}, cfg_.dtype));
    }

    // 3. Conformer layers
    for (size_t i = 0; i < layers_.size(); ++i) {
        hidden_states = layers_[i]->forward(runtime, hidden_states, rel_pos_embed_, block_masks);
        if (i == 0) {
            maybe_dump_audio_f32(runtime, "layer0", hidden_states);
        }
    }
    maybe_dump_audio_f32(runtime, "layer_last", hidden_states);

    // 4. Output projection [T, output_proj_dims]
    hidden_states = output_proj_->forward(runtime, hidden_states);
    maybe_dump_audio_f32(runtime, "output_proj", hidden_states);

    // 5. Strip padding frames (keep mask_host[t] != 0) on GPU
    size_t valid_count = 0;
    for (size_t t = 0; t < T; ++t) {
        if (mask_host[t] != 0) {
            ++valid_count;
        }
    }
    if (valid_count == T) {
        return hidden_states;
    }
    std::vector<infinilm::runtime::Tensor> valid_spans;
    for (size_t t = 0; t < T;) {
        if (mask_host[t] != 0) {
            const size_t start = t;
            while (t < T && mask_host[t] != 0) {
                ++t;
            }
            valid_spans.push_back(hidden_states->narrow({{0, start, t - start}})->contiguous(runtime));
        } else {
            ++t;
        }
    }
    if (valid_spans.size() == 1) {
        return valid_spans[0];
    }
    return ops::op_cat(runtime, valid_spans, /*dim=*/0);
}

} // namespace infinilm::models::gemma4
