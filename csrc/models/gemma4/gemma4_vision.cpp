#include "gemma4_vision.hpp"
#include "../../execution/submit.hpp"
#include "gemma4_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
static thread_local bool g_vis_is_layer0 = false;
static thread_local bool g_vis_is_b0_qproj = false;
static void debug_vision_tensor(
    infinilm::runtime::Runtime &runtime, const char *tag, const infinilm::runtime::Tensor &t) {
    if (!std::getenv("GEMMA4_DEBUG_VISION")) {
        return;
    }
    auto c = t->is_contiguous() ? t : t->contiguous(runtime);
    const size_t n = c->numel();
    std::vector<float> vals(n);
    if (c->dtype() == infinilm::runtime::DataType::kBFloat16) {
        std::vector<uint16_t> raw(n);
        runtime.memcpyD2H(raw.data(), c->data(), n * sizeof(uint16_t));
        runtime.syncStream();
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(raw[i]) << 16;
            std::memcpy(&vals[i], &u, sizeof(float));
        }
    } else if (c->dtype() == infinilm::runtime::DataType::kFloat32) {
        runtime.memcpyD2H(vals.data(), c->data(), n * sizeof(float));
        runtime.syncStream();
    }
    double abs_sum = 0.0;
    for (float v : vals) {
        abs_sum += std::abs(static_cast<double>(v));
    }
    std::cerr << "[LM_VIS] " << tag << " shape=[";
    for (size_t i = 0; i < c->ndim(); ++i) {
        std::cerr << (i ? "," : "") << c->size(i);
    }
    std::cerr << "] absmean=" << (n ? abs_sum / n : 0.0) << " first5=[";
    for (size_t i = 0; i < std::min<size_t>(5, n); ++i) {
        std::cerr << (i ? ", " : "") << vals[i];
    }
    std::cerr << "]\n";
    if (const char *ddir = std::getenv("GEMMA4_DUMP_DIR")) {
        std::string p = std::string(ddir) + "/lm_" + tag + ".bin";
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(vals.data()), vals.size() * sizeof(float));
    }
}

namespace infinilm::models::gemma4 {

namespace {

std::vector<int64_t> copy_int64_to_host(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &t,
    const char *name) {
    if (!t || t->dtype() != infinilm::runtime::DataType::kInt64) {
        throw std::invalid_argument(std::string("Gemma4Vision: ") + name + " must be int64");
    }
    auto contig = t->is_contiguous() ? t : t->contiguous(runtime);
    std::vector<int64_t> host(contig->numel());
    if (host.empty()) {
        return host;
    }
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    if (contig->device() == cpu) {
        std::memcpy(host.data(), contig->data(), contig->nbytes());
    } else if (contig->device() == runtime.device()) {
        runtime.memcpyD2H(host.data(), contig->data(), contig->nbytes());
        runtime.syncStream();
    } else {
        throw std::invalid_argument(std::string("Gemma4Vision: ") + name + " is on unexpected device");
    }
    return host;
}

infinilm::runtime::Tensor upload_float_vec(
    infinilm::runtime::Runtime &runtime,
    const std::vector<float> &values,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype) {
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    auto dst = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    if (dtype == infinilm::runtime::DataType::kFloat32) {
        auto src = infinilm::runtime::Tensor::from_blob(
            const_cast<float *>(values.data()), shape, dtype, cpu);
        dst->copy_from(runtime, src);
    } else if (dtype == infinilm::runtime::DataType::kBFloat16) {
        std::vector<bf16_t> buf(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            buf[i] = ::utils::cast<bf16_t, float>(values[i]);
        }
        auto src = infinilm::runtime::Tensor::from_blob(buf.data(), shape, dtype, cpu);
        dst->copy_from(runtime, src);
    } else if (dtype == infinilm::runtime::DataType::kFloat16) {
        std::vector<fp16_t> buf(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            buf[i] = ::utils::cast<fp16_t, float>(values[i]);
        }
        auto src = infinilm::runtime::Tensor::from_blob(buf.data(), shape, dtype, cpu);
        dst->copy_from(runtime, src);
    } else {
        throw std::invalid_argument("Gemma4Vision: unsupported floating dtype");
    }
    runtime.syncStream();
    return dst;
}

infinilm::runtime::Tensor upload_int64_vec(
    infinilm::runtime::Runtime &runtime,
    const std::vector<int64_t> &values,
    const infinilm::runtime::Shape &shape) {
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    auto dst = infinilm::runtime::Tensor::empty(runtime, shape, infinilm::runtime::DataType::kInt64);
    auto src = infinilm::runtime::Tensor::from_blob(
        const_cast<int64_t *>(values.data()), shape, infinilm::runtime::DataType::kInt64, cpu);
    dst->copy_from(runtime, src);
    runtime.syncStream();
    return dst;
}

infinilm::runtime::Tensor run_gemm(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b,
    float alpha = 1.0f) {
    auto out_shape = a->shape();
    out_shape[a->ndim() - 1] = b->size(b->ndim() - 1);
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, a->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(runtime.device().type()),
        a, b,
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<float>{alpha},
        std::optional<float>{0.0f},
        std::optional<int>{},
        std::optional<int>{},
        out);
    return out;
}

} // namespace

// ============================================================================
// Gemma4ClippableLinear
// ============================================================================

Gemma4ClippableLinear::Gemma4ClippableLinear(
    infinilm::runtime::Runtime &runtime,
    size_t in_features,
    size_t out_features,
    bool use_clipped_linears,
    infinilm::runtime::DataType dtype)
    : use_clipped_linears_(use_clipped_linears), dtype_(dtype) {
    linear_ = this->bind_child(
        "linear",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, in_features, out_features, false, dtype));
    if (use_clipped_linears_) {
        input_min_ = infinilm::weights::Weight(runtime, {}, dtype);
        input_max_ = infinilm::weights::Weight(runtime, {}, dtype);
        output_min_ = infinilm::weights::Weight(runtime, {}, dtype);
        output_max_ = infinilm::weights::Weight(runtime, {}, dtype);
        this->bind_weight("input_min", input_min_);
        this->bind_weight("input_max", input_max_);
        this->bind_weight("output_min", output_min_);
        this->bind_weight("output_max", output_max_);
    }
}

void Gemma4ClippableLinear::ensure_bounds_cached(infinilm::runtime::Runtime &runtime) const {
    if (!use_clipped_linears_ || bounds_cached_) {
        return;
    }
    const float in_min = ops::read_scalar_float(runtime, input_min_.tensor());
    const float in_max = ops::read_scalar_float(runtime, input_max_.tensor());
    const float out_min = ops::read_scalar_float(runtime, output_min_.tensor());
    const float out_max = ops::read_scalar_float(runtime, output_max_.tensor());

    if (std::isfinite(in_min)) {
        input_min_1d_ = ops::make_filled_device_tensor(runtime, {1}, in_min, dtype_);
    }
    if (std::isfinite(in_max)) {
        input_max_1d_ = ops::make_filled_device_tensor(runtime, {1}, in_max, dtype_);
    }
    if (std::isfinite(out_min)) {
        output_min_1d_ = ops::make_filled_device_tensor(runtime, {1}, out_min, dtype_);
    }
    if (std::isfinite(out_max)) {
        output_max_1d_ = ops::make_filled_device_tensor(runtime, {1}, out_max, dtype_);
    }
    bounds_cached_ = true;
}

infinilm::runtime::Tensor Gemma4ClippableLinear::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
    if (use_clipped_linears_) {
        ensure_bounds_cached(runtime);
        x = ops::op_clamp(runtime, x, input_min_1d_, input_max_1d_);
        if (g_vis_is_b0_qproj) {
            debug_vision_tensor(runtime, "q_in_clamp", x);
        }
    }
    auto y = linear_->forward(runtime, x);
    if (g_vis_is_b0_qproj) {
        debug_vision_tensor(runtime, "q_out_raw", y);
    }
    if (use_clipped_linears_) {
        y = ops::op_clamp(runtime, y, output_min_1d_, output_max_1d_);
    }
    return y;
}

// ============================================================================
// Gemma4VisionPatchEmbedder
// ============================================================================

Gemma4VisionPatchEmbedder::Gemma4VisionPatchEmbedder(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionParsedConfig &cfg)
    : cfg_(cfg) {
    const size_t patch_pixels = 3 * cfg_.patch_size * cfg_.patch_size;
    input_proj_ = this->bind_child(
        "input_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, patch_pixels, cfg_.hidden_size, false, cfg_.dtype));
    position_embedding_table_ = infinilm::weights::Weight(
        runtime, {2, cfg_.position_embedding_size, cfg_.hidden_size}, cfg_.dtype);
    this->bind_weight("position_embedding_table", position_embedding_table_);

    neg_half_ = ops::make_filled_device_tensor(runtime, {1}, -0.5f, cfg_.dtype);
    two_ = ops::make_filled_device_tensor(runtime, {1}, 2.0f, cfg_.dtype);
}

infinilm::runtime::Tensor Gemma4VisionPatchEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixel_values,
    const infinilm::runtime::Tensor &clamped_pos_x,
    const infinilm::runtime::Tensor &clamped_pos_y,
    const infinilm::runtime::Tensor &valid_mask) const {
    // 2 * (pixel_values - 0.5)
    auto pv_scaled = ops::op_mul(runtime, ops::op_add(runtime, pixel_values, neg_half_, 1.0), two_);
    auto hidden_states = input_proj_->forward(runtime, pv_scaled);

    // 2-D patch position embeddings: table[0][x] + table[1][y]
    const size_t num_patches = clamped_pos_x->size(0);
    auto table_x = position_embedding_table_.tensor()->narrow({{0, 0, 1}})->squeeze(0);
    auto table_y = position_embedding_table_.tensor()->narrow({{0, 1, 1}})->squeeze(0);

    auto x_emb = infinilm::runtime::Tensor::empty(runtime, {num_patches, cfg_.hidden_size}, cfg_.dtype);
    auto y_emb = infinilm::runtime::Tensor::empty(runtime, {num_patches, cfg_.hidden_size}, cfg_.dtype);
    const auto emb_cfg = infini::ops::Embedding::DefaultConfig(runtime.device().type());
    infinilm::execution::submit<infini::ops::Embedding>(runtime, emb_cfg, clamped_pos_x, table_x, x_emb);
    infinilm::execution::submit<infini::ops::Embedding>(runtime, emb_cfg, clamped_pos_y, table_y, y_emb);

    auto pos_emb = ops::op_add(runtime, x_emb, y_emb, 1.0);
    if (valid_mask) {
        pos_emb = ops::op_mul(runtime, pos_emb, valid_mask);
    }
    return ops::op_add(runtime, hidden_states, pos_emb, 1.0);
}

// ============================================================================
// Gemma4VisionMLP
// ============================================================================

Gemma4VisionMLP::Gemma4VisionMLP(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionParsedConfig &cfg) {
    gate_proj_ = this->bind_child(
        "gate_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size, cfg.intermediate_size, cfg.use_clipped_linears, cfg.dtype));
    up_proj_ = this->bind_child(
        "up_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.hidden_size, cfg.intermediate_size, cfg.use_clipped_linears, cfg.dtype));
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg.intermediate_size, cfg.hidden_size, cfg.use_clipped_linears, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4VisionMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto gate = ops::op_gelu_tanh(runtime, gate_proj_->forward(runtime, hidden_states));
    auto up = up_proj_->forward(runtime, hidden_states);
    auto gated = ops::op_mul(runtime, gate, up);
    return down_proj_->forward(runtime, gated);
}

// ============================================================================
// Gemma4VisionAttention
// ============================================================================

Gemma4VisionAttention::Gemma4VisionAttention(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionParsedConfig &cfg,
    std::shared_ptr<infinilm::layers::RoPE> rope_2d)
    : cfg_(cfg), rope_2d_(std::move(rope_2d)) {
    const size_t q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const size_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;

    q_proj_ = this->bind_child(
        "q_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg_.hidden_size, q_dim, cfg_.use_clipped_linears, cfg_.dtype));
    k_proj_ = this->bind_child(
        "k_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg_.hidden_size, kv_dim, cfg_.use_clipped_linears, cfg_.dtype));
    v_proj_ = this->bind_child(
        "v_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, cfg_.hidden_size, kv_dim, cfg_.use_clipped_linears, cfg_.dtype));
    o_proj_ = this->bind_child(
        "o_proj",
        std::make_shared<Gemma4ClippableLinear>(
            runtime, q_dim, cfg_.hidden_size, cfg_.use_clipped_linears, cfg_.dtype));

    q_norm_ = this->bind_child(
        "q_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg_.head_dim, cfg_.rms_norm_eps, cfg_.dtype));
    k_norm_ = this->bind_child(
        "k_norm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg_.head_dim, cfg_.rms_norm_eps, cfg_.dtype));
    v_norm_ones_ = ops::make_filled_device_tensor(runtime, {cfg_.head_dim}, 1.0f, cfg_.dtype);
}

infinilm::runtime::Tensor Gemma4VisionAttention::apply_2d_rope(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &pos_x,
    const infinilm::runtime::Tensor &pos_y) const {
    // x: [L, num_heads, head_dim]
    const size_t L = x->size(0);
    const size_t H = x->size(1);
    const size_t D = x->size(2);
    const size_t half = D / 2;

    auto x_first = x->narrow({{2, 0, half}})->contiguous(runtime);
    auto x_second = x->narrow({{2, half, half}})->contiguous(runtime);

    auto y_first = rope_2d_->forward(runtime, x_first, pos_x, false);
    auto y_second = rope_2d_->forward(runtime, x_second, pos_y, false);

    auto out = infinilm::runtime::Tensor::empty(runtime, {L, H, D}, x->dtype());
    std::vector<infinilm::runtime::Tensor> parts = {y_first, y_second};
    infinilm::execution::submit<infini::ops::Cat>(
        runtime, infini::ops::Cat::DefaultConfig(runtime.device().type()),
        parts, std::int64_t{2}, out);
    return out;
}

infinilm::runtime::Tensor Gemma4VisionAttention::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &clamped_pos_x,
    const infinilm::runtime::Tensor &clamped_pos_y,
    const infinilm::runtime::Tensor &attn_pad_mask) const {
    const size_t L = hidden_states->size(0);
    const size_t H = cfg_.num_attention_heads;
    const size_t H_kv = cfg_.num_key_value_heads;
    const size_t D = cfg_.head_dim;

    g_vis_is_b0_qproj = g_vis_is_layer0;
    auto q_lin = q_proj_->forward(runtime, hidden_states);
    g_vis_is_b0_qproj = false;
    if (g_vis_is_layer0) {
        debug_vision_tensor(runtime, "3_b0_q_proj", q_lin);
    }
    auto q = q_norm_->forward(runtime, q_lin->view({L, H, D}));
    q = apply_2d_rope(runtime, q, clamped_pos_x, clamped_pos_y);
    if (g_vis_is_layer0) {
        debug_vision_tensor(runtime, "4_b0_q_rope", q);
    }

    auto k_lin = k_proj_->forward(runtime, hidden_states);
    if (g_vis_is_layer0) {
        debug_vision_tensor(runtime, "3_b0_k_proj", k_lin);
    }
    auto k = k_norm_->forward(runtime, k_lin->view({L, H_kv, D}));
    k = apply_2d_rope(runtime, k, clamped_pos_x, clamped_pos_y);
    if (g_vis_is_layer0) {
        debug_vision_tensor(runtime, "4_b0_k_rope", k);
    }

    auto v_lin = v_proj_->forward(runtime, hidden_states);
    if (g_vis_is_layer0) {
        debug_vision_tensor(runtime, "3_b0_v_proj", v_lin);
    }
    auto v = v_lin->view({L, H_kv, D});
    v = ops::op_rms_norm_unscaled(runtime, v, v_norm_ones_, static_cast<float>(cfg_.rms_norm_eps));

    // [H, L, D]
    auto q_h = q->permute({1, 0, 2})->contiguous(runtime);
    auto k_h = k->permute({1, 0, 2})->contiguous(runtime);
    auto v_h = v->permute({1, 0, 2})->contiguous(runtime);

    if (H != H_kv) {
        const size_t groups = H / H_kv;
        auto k_exp = infinilm::runtime::Tensor::empty(runtime, {H, L, D}, k_h->dtype());
        auto v_exp = infinilm::runtime::Tensor::empty(runtime, {H, L, D}, v_h->dtype());
        for (size_t kv_i = 0; kv_i < H_kv; ++kv_i) {
            auto ks = k_h->narrow({{0, kv_i, 1}});
            auto vs = v_h->narrow({{0, kv_i, 1}});
            for (size_t g = 0; g < groups; ++g) {
                k_exp->narrow({{0, kv_i * groups + g, 1}})->copy_from(runtime, ks);
                v_exp->narrow({{0, kv_i * groups + g, 1}})->copy_from(runtime, vs);
            }
        }
        k_h = k_exp;
        v_h = v_exp;
    }

    // Bidirectional attention with scaling = 1.0
    auto k_t = k_h->permute({0, 2, 1});
    auto scores = run_gemm(runtime, q_h, k_t, 1.0f);
    if (attn_pad_mask) {
        scores = ops::op_add(runtime, scores, attn_pad_mask, 1.0);
    }
    infinilm::execution::submit<infini::ops::Softmax>(
        runtime,
        infini::ops::Softmax::DefaultConfig(runtime.device().type()),
        scores, std::int64_t{-1}, std::optional<infini::ops::DataType>{}, scores);

    auto attn_out = run_gemm(runtime, scores, v_h, 1.0f); // [H, L, D]
    auto out = attn_out->permute({1, 0, 2})->contiguous(runtime)->view({L, H * D});
    return o_proj_->forward(runtime, out);
}

// ============================================================================
// Gemma4VisionEncoderLayer & Gemma4VisionEncoder
// ============================================================================

Gemma4VisionEncoderLayer::Gemma4VisionEncoderLayer(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionParsedConfig &cfg,
    std::shared_ptr<infinilm::layers::RoPE> rope_2d) {
    input_layernorm_ = this->bind_child(
        "input_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    self_attn_ = this->bind_child(
        "self_attn",
        std::make_shared<Gemma4VisionAttention>(runtime, cfg, std::move(rope_2d)));
    post_attention_layernorm_ = this->bind_child(
        "post_attention_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    pre_feedforward_layernorm_ = this->bind_child(
        "pre_feedforward_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
    mlp_ = this->bind_child(
        "mlp",
        std::make_shared<Gemma4VisionMLP>(runtime, cfg));
    post_feedforward_layernorm_ = this->bind_child(
        "post_feedforward_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, cfg.dtype));
}

infinilm::runtime::Tensor Gemma4VisionEncoderLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &clamped_pos_x,
    const infinilm::runtime::Tensor &clamped_pos_y,
    const infinilm::runtime::Tensor &attn_pad_mask) const {
    auto residual = hidden_states;
    auto h = input_layernorm_->forward(runtime, hidden_states);
    if (g_vis_is_layer0) {
        debug_vision_tensor(runtime, "2_b0_norm1", h);
    }
    h = self_attn_->forward(runtime, h, clamped_pos_x, clamped_pos_y, attn_pad_mask);
    if (g_vis_is_layer0) {
        debug_vision_tensor(runtime, "5_b0_attn_out", h);
    }
    h = post_attention_layernorm_->forward(runtime, h);
    h = ops::op_add(runtime, residual, h, 1.0);

    residual = h;
    h = pre_feedforward_layernorm_->forward(runtime, h);
    h = mlp_->forward(runtime, h);
    if (g_vis_is_layer0) {
        debug_vision_tensor(runtime, "6_b0_mlp_out", h);
    }
    h = post_feedforward_layernorm_->forward(runtime, h);
    return ops::op_add(runtime, residual, h, 1.0);
}

Gemma4VisionEncoder::Gemma4VisionEncoder(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionParsedConfig &cfg) {
    const size_t spatial_dim = cfg.head_dim / 2;
    rope_2d_ = std::make_shared<infinilm::layers::RoPE>(
        runtime, spatial_dim, spatial_dim, cfg.position_embedding_size,
        cfg.rope_theta, infinilm::layers::RoPE::Algo::GPT_NEOX,
        cfg.dtype, runtime.device(), nullptr);

    layers_.reserve(cfg.num_hidden_layers);
    for (size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        layers_.push_back(this->bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4VisionEncoderLayer>(runtime, cfg, rope_2d_)));
    }
}

infinilm::runtime::Tensor Gemma4VisionEncoder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &clamped_pos_x,
    const infinilm::runtime::Tensor &clamped_pos_y,
    const infinilm::runtime::Tensor &attn_pad_mask) const {
    auto h = inputs_embeds;
    for (size_t li = 0; li < layers_.size(); ++li) {
        g_vis_is_layer0 = (li == 0);
        h = layers_[li]->forward(runtime, h, clamped_pos_x, clamped_pos_y, attn_pad_mask);
        g_vis_is_layer0 = false;
        if (li == 0) {
            debug_vision_tensor(runtime, "step3_layer0", h);
        }
        if (li + 1 == layers_.size()) {
            debug_vision_tensor(runtime, "step3_layer_last", h);
        }
    }
    return h;
}

// ============================================================================
// Gemma4VisionModel
// ============================================================================

Gemma4VisionModel::Gemma4VisionModel(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionParsedConfig &cfg)
    : cfg_(cfg) {
    patch_embedder_ = this->bind_child(
        "patch_embedder",
        std::make_shared<Gemma4VisionPatchEmbedder>(runtime, cfg_));
    encoder_ = this->bind_child(
        "encoder",
        std::make_shared<Gemma4VisionEncoder>(runtime, cfg_));
    if (cfg_.standardize) {
        std_bias_ = infinilm::weights::Weight(runtime, {cfg_.hidden_size}, cfg_.dtype);
        std_scale_ = infinilm::weights::Weight(runtime, {cfg_.hidden_size}, cfg_.dtype);
        this->bind_weight("std_bias", std_bias_);
        this->bind_weight("std_scale", std_scale_);
    }
}

infinilm::runtime::Tensor Gemma4VisionModel::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixel_values,
    const infinilm::runtime::Tensor &pixel_position_ids) const {
    if (!pixel_values || !pixel_position_ids) {
        throw std::invalid_argument("Gemma4VisionModel::forward requires pixel_values and pixel_position_ids");
    }
    auto pv = pixel_values;
    if (pv->ndim() == 3) {
        if (pv->size(0) != 1) {
            throw std::invalid_argument("Gemma4VisionModel::forward expects single image per tensor");
        }
        pv = pv->squeeze(0);
    }
    if (pv->ndim() != 2) {
        throw std::invalid_argument("Gemma4VisionModel::forward expects pixel_values [num_patches, patch_pixels]");
    }
    pv = pv->is_contiguous() ? pv : pv->contiguous(runtime);
    const size_t num_patches = pv->size(0);

    auto pos_host = copy_int64_to_host(runtime, pixel_position_ids, "pixel_position_ids");
    if (pos_host.size() != num_patches * 2) {
        throw std::invalid_argument("Gemma4VisionModel::forward pixel_position_ids length mismatch");
    }

    std::vector<int64_t> clamped_x(num_patches);
    std::vector<int64_t> clamped_y(num_patches);
    std::vector<uint8_t> is_pad(num_patches, 0);
    bool has_padding = false;
    int64_t max_x = 0;

    for (size_t i = 0; i < num_patches; ++i) {
        const int64_t x = pos_host[2 * i];
        const int64_t y = pos_host[2 * i + 1];
        if (x < 0 || y < 0) {
            is_pad[i] = 1;
            has_padding = true;
            clamped_x[i] = 0;
            clamped_y[i] = 0;
        } else {
            clamped_x[i] = x;
            clamped_y[i] = y;
            if (x > max_x) {
                max_x = x;
            }
        }
    }
    const int64_t grid_w = max_x + 1;

    auto pos_x_dev = upload_int64_vec(runtime, clamped_x, {num_patches});
    auto pos_y_dev = upload_int64_vec(runtime, clamped_y, {num_patches});

    infinilm::runtime::Tensor valid_mask_dev;
    infinilm::runtime::Tensor attn_pad_mask_dev;
    if (has_padding) {
        std::vector<float> valid_f(num_patches, 1.0f);
        std::vector<float> pad_bias(num_patches, 0.0f);
        for (size_t i = 0; i < num_patches; ++i) {
            if (is_pad[i]) {
                valid_f[i] = 0.0f;
                pad_bias[i] = -1e9f;
            }
        }
        valid_mask_dev = upload_float_vec(runtime, valid_f, {num_patches, 1}, cfg_.dtype);
        attn_pad_mask_dev = upload_float_vec(runtime, pad_bias, {1, 1, num_patches}, cfg_.dtype);
    }

    debug_vision_tensor(runtime, "step1_pv", pv);
    auto inputs_embeds = patch_embedder_->forward(runtime, pv, pos_x_dev, pos_y_dev, valid_mask_dev);
    debug_vision_tensor(runtime, "step2_patch_emb", inputs_embeds);
    auto encoded = encoder_->forward(runtime, inputs_embeds, pos_x_dev, pos_y_dev, attn_pad_mask_dev);

    // Spatial pooling + sqrt(hidden_size) scaling + strip padding in one GPU Gemm
    const size_t k = cfg_.pooling_kernel_size;
    const size_t k_sq = k * k;
    if (k == 0 || num_patches % k_sq != 0) {
        throw std::invalid_argument("Gemma4VisionModel: num_patches must be divisible by pooling_kernel_size^2");
    }
    const size_t output_length = num_patches / k_sq;
    const int64_t pooled_w = grid_w / static_cast<int64_t>(k);

    std::vector<int64_t> patch_bin(num_patches, -1);
    std::vector<uint8_t> bin_used(output_length, 0);
    for (size_t i = 0; i < num_patches; ++i) {
        if (is_pad[i]) {
            continue;
        }
        const int64_t bin = (clamped_x[i] / static_cast<int64_t>(k))
                          + pooled_w * (clamped_y[i] / static_cast<int64_t>(k));
        if (bin < 0 || static_cast<size_t>(bin) >= output_length) {
            throw std::runtime_error("Gemma4VisionModel: pooled bin index out of range");
        }
        patch_bin[i] = bin;
        bin_used[static_cast<size_t>(bin)] = 1;
    }

    std::vector<int64_t> bin_to_row(output_length, -1);
    size_t valid_rows = 0;
    for (size_t b = 0; b < output_length; ++b) {
        if (bin_used[b]) {
            bin_to_row[b] = static_cast<int64_t>(valid_rows++);
        }
    }
    if (valid_rows == 0) {
        throw std::runtime_error("Gemma4VisionModel: image has zero valid pooled tokens");
    }

    const float pool_weight = static_cast<float>(std::sqrt(static_cast<double>(cfg_.hidden_size)))
                            / static_cast<float>(k_sq);
    std::vector<float> pool_mat(valid_rows * num_patches, 0.0f);
    for (size_t i = 0; i < num_patches; ++i) {
        if (patch_bin[i] >= 0) {
            const size_t row = static_cast<size_t>(bin_to_row[static_cast<size_t>(patch_bin[i])]);
            pool_mat[row * num_patches + i] = pool_weight;
        }
    }

    auto pool_w_dev = upload_float_vec(runtime, pool_mat, {valid_rows, num_patches}, cfg_.dtype);
    auto pooled = run_gemm(runtime, pool_w_dev, encoded, 1.0f); // [valid_rows, hidden_size]

    if (cfg_.standardize) {
        auto bias = std_bias_.tensor()->view({1, cfg_.hidden_size});
        auto scale = std_scale_.tensor()->view({1, cfg_.hidden_size});
        pooled = ops::op_mul(runtime, ops::op_add(runtime, pooled, bias, -1.0), scale);
    }
    debug_vision_tensor(runtime, "step4a_pooled_768", pooled);
    return pooled;
}

// ============================================================================
// Gemma4MultimodalEmbedder
// ============================================================================

Gemma4MultimodalEmbedder::Gemma4MultimodalEmbedder(
    infinilm::runtime::Runtime &runtime,
    size_t multimodal_hidden_size,
    size_t text_hidden_size,
    double rms_norm_eps,
    infinilm::runtime::DataType dtype)
    : eps_(static_cast<float>(rms_norm_eps)) {
    ones_weight_ = ops::make_filled_device_tensor(runtime, {multimodal_hidden_size}, 1.0f, dtype);
    embedding_projection_ = this->bind_child(
        "embedding_projection",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, multimodal_hidden_size, text_hidden_size, false, dtype));
}

infinilm::runtime::Tensor Gemma4MultimodalEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs_embeds) const {
    auto normed = ops::op_rms_norm_unscaled(runtime, inputs_embeds, ones_weight_, eps_);
    auto out = embedding_projection_->forward(runtime, normed);
    debug_vision_tensor(runtime, "step4b_proj_1536", out);
    return out;
}

} // namespace infinilm::models::gemma4
