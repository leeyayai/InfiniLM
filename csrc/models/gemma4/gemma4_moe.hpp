#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"

#include <memory>
#include <tuple>
#include <vector>

namespace infinilm::models::gemma4 {

// Gemma 4 MoE Router aligned with HF `Gemma4TextRouter` and vLLM `_moe_C::topk_softmax`.
// Formula:
//   h = RMSNorm_unscaled(x) * scale * (hidden_size ** -0.5)
//   scores = Linear(h)                                        [N, E]
//   topk_weights, topk_indices = TopkSoftmax(scores, K, renormalize=true)
//   final_weights = topk_weights * per_expert_scale[topk_indices]
class Gemma4TextRouter : public infinilm::weights::ModelWeights {
public:
    Gemma4TextRouter(
        infinilm::runtime::Runtime &runtime,
        const Gemma4TextParsedConfig &cfg);

    // Returns (topk_weights [N, K] fp32, topk_indices [N, K] int32, per_expert_scale [E] dtype)
    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
    forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states_flat) const;

private:
    size_t hidden_size_;
    size_t num_experts_;
    size_t top_k_;
    double rms_norm_eps_;
    infinilm::runtime::DataType dtype_;

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> proj_;
    infinilm::weights::Weight scale_;
    infinilm::weights::Weight per_expert_scale_;
    infinilm::runtime::Tensor ones_h_;
    infinilm::runtime::Tensor root_size_scale_;
};

// Gemma 4 MoE Experts aligned with HF `Gemma4TextExperts`.
// 3D weights:
//   gate_up_proj: [num_experts, 2 * moe_intermediate_size, hidden_size]
//   down_proj   : [num_experts, hidden_size, moe_intermediate_size]
// Activation: gelu_pytorch_tanh(gate) * up
// Execution: 100% native GPU Gemm + GelutanhInfinilm + Mul + Add (zero operator-level CPU fallback).
class Gemma4TextExperts : public infinilm::weights::ModelWeights {
public:
    Gemma4TextExperts(
        infinilm::runtime::Runtime &runtime,
        const Gemma4TextParsedConfig &cfg);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states_flat,
        const infinilm::runtime::Tensor &topk_indices,
        const infinilm::runtime::Tensor &topk_weights,
        const infinilm::runtime::Tensor &per_expert_scale) const;

private:
    size_t num_experts_;
    size_t hidden_size_;
    size_t intermediate_size_;
    infinilm::runtime::DataType dtype_;

    infinilm::weights::Weight gate_up_proj_;
    infinilm::weights::Weight down_proj_;
    mutable std::vector<float> expert_scales_host_;
};

} // namespace infinilm::models::gemma4
