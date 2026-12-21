#include "gemma4_moe.hpp"
#include "gemma4_ops.hpp"

#include "base/topk_softmax.h"
#include "runtime/custom_types.h"
#include "runtime/utils.hpp"

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

namespace {

std::vector<float> read_device_1d_as_float(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &t) {
    auto tc = t->is_contiguous() ? t : t->contiguous(runtime);
    const size_t n = tc->numel();
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    std::vector<float> out(n, 0.0f);
    if (tc->dtype() == infinilm::runtime::DataType::kFloat32) {
        auto dst = infinilm::runtime::Tensor::from_blob(out.data(), {n}, infinilm::runtime::DataType::kFloat32, cpu);
        dst->copy_from(runtime, tc);
        runtime.syncStream();
    } else if (tc->dtype() == infinilm::runtime::DataType::kBFloat16) {
        std::vector<bf16_t> buf(n);
        auto dst = infinilm::runtime::Tensor::from_blob(buf.data(), {n}, infinilm::runtime::DataType::kBFloat16, cpu);
        dst->copy_from(runtime, tc);
        runtime.syncStream();
        for (size_t i = 0; i < n; ++i) {
            out[i] = ::utils::cast<float, bf16_t>(buf[i]);
        }
    } else if (tc->dtype() == infinilm::runtime::DataType::kFloat16) {
        std::vector<fp16_t> buf(n);
        auto dst = infinilm::runtime::Tensor::from_blob(buf.data(), {n}, infinilm::runtime::DataType::kFloat16, cpu);
        dst->copy_from(runtime, tc);
        runtime.syncStream();
        for (size_t i = 0; i < n; ++i) {
            out[i] = ::utils::cast<float, fp16_t>(buf[i]);
        }
    } else {
        throw std::invalid_argument("Gemma4 MoE: unsupported floating dtype for per_expert_scale");
    }
    return out;
}

void run_moe_gemm(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b,
    float alpha,
    float beta,
    infinilm::runtime::Tensor &out) {
    const auto dev_type = runtime.device().type();
    const auto selected = infini::ops::Gemm::DefaultConfig(dev_type);
    infini::ops::GemmConfig gemm_cfg{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_cfg.set_implementation_index(selected.implementation_index());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_cfg,
        a,
        b,
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<float>{alpha},
        std::optional<float>{beta},
        std::optional<int>{},
        std::optional<int>{},
        out);
}

} // namespace

Gemma4TextRouter::Gemma4TextRouter(
    infinilm::runtime::Runtime &runtime,
    const Gemma4TextParsedConfig &cfg)
    : hidden_size_(cfg.hidden_size),
      num_experts_(cfg.num_experts),
      top_k_(cfg.top_k_experts),
      rms_norm_eps_(cfg.rms_norm_eps),
      dtype_(cfg.dtype) {
    if (num_experts_ == 0 || top_k_ == 0 || top_k_ > num_experts_) {
        throw std::invalid_argument("Gemma4TextRouter requires valid num_experts and top_k_experts");
    }

    proj_ = this->bind_child(
        "proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size_, num_experts_, false, dtype_));

    scale_ = infinilm::weights::Weight(runtime, {hidden_size_}, dtype_);
    this->bind_weight("scale", scale_);

    per_expert_scale_ = infinilm::weights::Weight(runtime, {num_experts_}, dtype_);
    this->bind_weight("per_expert_scale", per_expert_scale_);

    ones_h_ = ops::make_filled_device_tensor(runtime, {hidden_size_}, 1.0f, dtype_);
    root_size_scale_ = ops::make_filled_device_tensor(
        runtime, {1}, static_cast<float>(1.0 / std::sqrt(static_cast<double>(hidden_size_))), dtype_);
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4TextRouter::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states_flat) const {
    const size_t num_tokens = hidden_states_flat->size(0);

    // 1. RMSNorm(with_scale=False) * scale * (hidden_size ** -0.5)
    auto h = ops::op_rms_norm_unscaled(
        runtime, hidden_states_flat, ones_h_, static_cast<float>(rms_norm_eps_));
    auto scale_2d = scale_.tensor()->view({1, hidden_size_});
    h = ops::op_mul(runtime, h, scale_2d);
    h = ops::op_mul(runtime, h, root_size_scale_);

    // 2. Expert gating logits: [num_tokens, num_experts]
    auto expert_scores = proj_->forward(runtime, h);
    auto scores_c = expert_scores->is_contiguous() ? expert_scores : expert_scores->contiguous(runtime);

    // 3. Native TopkSoftmax (fp32 softmax + top-k + renormalize=true, aligned with vLLM _moe_C::topk_softmax)
    auto topk_weights = infinilm::runtime::Tensor::empty(
        runtime, {num_tokens, top_k_}, infinilm::runtime::DataType::kFloat32);
    auto topk_indices = infinilm::runtime::Tensor::empty(
        runtime, {num_tokens, top_k_}, infinilm::runtime::DataType::kInt32);
    auto token_expert_indices = infinilm::runtime::Tensor::empty(
        runtime, {num_tokens, top_k_}, infinilm::runtime::DataType::kInt32);

    infinilm::execution::submit<infini::ops::TopkSoftmax>(
        runtime,
        infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()),
        scores_c,
        std::optional<infinilm::runtime::Tensor>{std::nullopt},
        std::optional<infinilm::runtime::Tensor>{std::nullopt},
        true, // renormalize: top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
        topk_weights,
        topk_indices,
        token_expert_indices);

    return {topk_weights, topk_indices, per_expert_scale_.tensor()};
}

Gemma4TextExperts::Gemma4TextExperts(
    infinilm::runtime::Runtime &runtime,
    const Gemma4TextParsedConfig &cfg)
    : num_experts_(cfg.num_experts),
      hidden_size_(cfg.hidden_size),
      intermediate_size_(cfg.moe_intermediate_size),
      dtype_(cfg.dtype) {
    if (num_experts_ == 0 || intermediate_size_ == 0) {
        throw std::invalid_argument("Gemma4TextExperts requires valid num_experts and moe_intermediate_size");
    }

    gate_up_proj_ = infinilm::weights::Weight(
        runtime, {num_experts_, 2 * intermediate_size_, hidden_size_}, dtype_);
    this->bind_weight("gate_up_proj", gate_up_proj_);

    down_proj_ = infinilm::weights::Weight(
        runtime, {num_experts_, hidden_size_, intermediate_size_}, dtype_);
    this->bind_weight("down_proj", down_proj_);
}

infinilm::runtime::Tensor Gemma4TextExperts::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states_flat,
    const infinilm::runtime::Tensor &topk_indices,
    const infinilm::runtime::Tensor &topk_weights,
    const infinilm::runtime::Tensor &per_expert_scale) const {
    const size_t num_tokens = hidden_states_flat->size(0);
    const size_t top_k = topk_indices->size(1);

    auto hs_c = hidden_states_flat->is_contiguous() ? hidden_states_flat : hidden_states_flat->contiguous(runtime);
    auto final_hidden = ops::op_zeros(runtime, {num_tokens, hidden_size_}, dtype_);

    // Control-plane dispatch: copy small routing indices/weights to host to group active experts.
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    std::vector<int32_t> idx_host(num_tokens * top_k);
    std::vector<float> w_host(num_tokens * top_k);
    auto idx_dst = infinilm::runtime::Tensor::from_blob(
        idx_host.data(), {num_tokens, top_k}, infinilm::runtime::DataType::kInt32, cpu);
    auto w_dst = infinilm::runtime::Tensor::from_blob(
        w_host.data(), {num_tokens, top_k}, infinilm::runtime::DataType::kFloat32, cpu);
    idx_dst->copy_from(runtime, topk_indices);
    w_dst->copy_from(runtime, topk_weights);
    runtime.syncStream();

    if (expert_scales_host_.empty()) {
        expert_scales_host_ = read_device_1d_as_float(runtime, per_expert_scale);
    }
    const std::vector<float> &expert_scales = expert_scales_host_;

    // Group (token_idx, combined_weight = topk_weight * per_expert_scale[e]) by active expert
    std::vector<std::vector<std::pair<size_t, float>>> buckets(num_experts_);
    for (size_t t = 0; t < num_tokens; ++t) {
        for (size_t k = 0; k < top_k; ++k) {
            const int32_t e = idx_host[t * top_k + k];
            if (e < 0 || static_cast<size_t>(e) >= num_experts_) {
                continue;
            }
            const float combined_w = w_host[t * top_k + k] * expert_scales[static_cast<size_t>(e)];
            buckets[static_cast<size_t>(e)].emplace_back(t, combined_w);
        }
    }

    auto gate_up_all = gate_up_proj_.tensor();
    auto down_all = down_proj_.tensor();
    const auto dev_type = runtime.device().type();

    for (size_t e = 0; e < num_experts_; ++e) {
        const auto &items = buckets[e];
        if (items.empty()) {
            continue;
        }
        const size_t m = items.size();

        // Expert weight views (zero-copy):
        //   w_gu_t: [H, 2*I]
        //   w_dn_t: [I, H]
        auto w_gu_t = gate_up_all->narrow({{0, e, 1}})->view({2 * intermediate_size_, hidden_size_})->permute({1, 0});
        auto w_dn_t = down_all->narrow({{0, e, 1}})->view({hidden_size_, intermediate_size_})->permute({1, 0});

        if (m == 1) {
            // Fast zero-copy path (100% of decode steps): fuse down_proj + weight scale + accumulate in 1 GEMM.
            const size_t tok = items[0].first;
            const float w = items[0].second;

            auto x_e = hs_c->narrow({{0, tok, 1}}); // [1, H]
            auto gate_up = infinilm::runtime::Tensor::empty(runtime, {1, 2 * intermediate_size_}, dtype_);
            run_moe_gemm(runtime, x_e, w_gu_t, 1.0f, 0.0f, gate_up);

            auto gate = gate_up->narrow({{1, 0, intermediate_size_}})->contiguous(runtime);
            auto up = gate_up->narrow({{1, intermediate_size_, intermediate_size_}})->contiguous(runtime);
            auto act = ops::op_mul(runtime, ops::op_gelu_tanh(runtime, gate), up); // [1, I]

            auto y_e = infinilm::runtime::Tensor::empty(runtime, {1, hidden_size_}, dtype_);
            run_moe_gemm(runtime, act, w_dn_t, 1.0f, 0.0f, y_e);

            auto dst_row = final_hidden->narrow({{0, tok, 1}}); // [1, H]
            infinilm::execution::submit<infini::ops::Add>(
                runtime,
                infini::ops::Add::DefaultConfig(dev_type),
                dst_row,
                y_e,
                static_cast<double>(w),
                dst_row);
        } else {
            // Batched prefill path: gather rows on GPU, batched GEMM + gelu_tanh + Mul + GEMM, scatter-add on GPU.
            auto x_e = infinilm::runtime::Tensor::empty(runtime, {m, hidden_size_}, dtype_);
            for (size_t j = 0; j < m; ++j) {
                x_e->narrow({{0, j, 1}})->copy_from(runtime, hs_c->narrow({{0, items[j].first, 1}}));
            }

            auto gate_up = infinilm::runtime::Tensor::empty(runtime, {m, 2 * intermediate_size_}, dtype_);
            run_moe_gemm(runtime, x_e, w_gu_t, 1.0f, 0.0f, gate_up);

            auto gate = gate_up->narrow({{1, 0, intermediate_size_}})->contiguous(runtime);
            auto up = gate_up->narrow({{1, intermediate_size_, intermediate_size_}})->contiguous(runtime);
            auto act = ops::op_mul(runtime, ops::op_gelu_tanh(runtime, gate), up); // [m, I]

            auto y_e = infinilm::runtime::Tensor::empty(runtime, {m, hidden_size_}, dtype_);
            run_moe_gemm(runtime, act, w_dn_t, 1.0f, 0.0f, y_e);

            for (size_t j = 0; j < m; ++j) {
                auto dst_row = final_hidden->narrow({{0, items[j].first, 1}});
                auto src_row = y_e->narrow({{0, j, 1}});
                infinilm::execution::submit<infini::ops::Add>(
                    runtime,
                    infini::ops::Add::DefaultConfig(dev_type),
                    dst_row,
                    src_row,
                    static_cast<double>(items[j].second),
                    dst_row);
            }
        }
    }

    return final_hidden;
}

} // namespace infinilm::models::gemma4
