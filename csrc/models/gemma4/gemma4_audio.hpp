#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include "gemma4_vision.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

// Wrapper for Conv2d / Conv1d / LayerNorm weights to match HuggingFace state_dict keys.
class Gemma4WeightHolder : public infinilm::weights::ModelWeights {
public:
    Gemma4WeightHolder(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Shape &shape,
        infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor weight() const { return weight_; }

private:
    infinilm::weights::Weight weight_;
};

class Gemma4AudioSubSampleConvProjectionLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioSubSampleConvProjectionLayer(
        infinilm::runtime::Runtime &runtime,
        size_t in_channels,
        size_t out_channels,
        double norm_eps,
        infinilm::runtime::DataType dtype);

    // hidden_states: [1, in_channels, T, F] on device
    // mask_host: [T] (1 = valid, 0 = padding); updated in-place to stride-2 downsampled mask
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        std::vector<uint8_t> &mask_host) const;

private:
    size_t out_channels_;
    double norm_eps_;
    infinilm::runtime::DataType dtype_;
    std::shared_ptr<Gemma4WeightHolder> conv_;
    std::shared_ptr<Gemma4WeightHolder> norm_;
};

class Gemma4AudioSubSampleConvProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioSubSampleConvProjection(
        infinilm::runtime::Runtime &runtime,
        const Gemma4AudioParsedConfig &cfg);

    // input_features: [T, mel_bins] on device (model dtype)
    // mask_host: [T] (1 = valid, 0 = padding); updated in-place to [T_sub]
    // returns: [T_sub, hidden_size] on device
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_features,
        std::vector<uint8_t> &mask_host) const;

private:
    std::shared_ptr<Gemma4AudioSubSampleConvProjectionLayer> layer0_;
    std::shared_ptr<Gemma4AudioSubSampleConvProjectionLayer> layer1_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_proj_linear_;
};

class Gemma4AudioFeedForward : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioFeedForward(
        infinilm::runtime::Runtime &runtime,
        const Gemma4AudioParsedConfig &cfg);

    // hidden_states: [T, hidden_size] on device
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    double gradient_clipping_;
    infinilm::runtime::Tensor residual_scale_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_layer_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_layer_norm_;
    std::shared_ptr<Gemma4ClippableLinear> ffw_layer_1_;
    std::shared_ptr<Gemma4ClippableLinear> ffw_layer_2_;
};

class Gemma4AudioLightConv1d : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioLightConv1d(
        infinilm::runtime::Runtime &runtime,
        const Gemma4AudioParsedConfig &cfg);

    // hidden_states: [T, hidden_size] on device
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    size_t hidden_size_;
    size_t kernel_size_;
    double gradient_clipping_;
    infinilm::runtime::DataType dtype_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_layer_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> conv_norm_;
    std::shared_ptr<Gemma4ClippableLinear> linear_start_;
    std::shared_ptr<Gemma4ClippableLinear> linear_end_;
    std::shared_ptr<Gemma4WeightHolder> depthwise_conv1d_;
};

class Gemma4AudioAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioAttention(
        infinilm::runtime::Runtime &runtime,
        const Gemma4AudioParsedConfig &cfg);

    // hidden_states: [T, hidden_size] on device
    // pos_embed: [context_size/2 + 1, hidden_size] on device
    // block_masks: vector of [1, chunk_size, context_size] additive masks (0 or invalid_logits_value)
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &pos_embed,
        const std::vector<infinilm::runtime::Tensor> &block_masks) const;

private:
    void ensure_q_dim_scale_cached(infinilm::runtime::Runtime &runtime) const;

    size_t hidden_size_;
    size_t num_heads_;
    size_t head_dim_;
    size_t chunk_size_;
    size_t max_past_horizon_;
    size_t max_future_horizon_;
    size_t context_size_;
    double softcap_;
    double q_scale_;
    infinilm::runtime::DataType dtype_;

    infinilm::runtime::Tensor k_scale_tensor_;
    infinilm::runtime::Tensor cap_inv_tensor_;
    infinilm::runtime::Tensor cap_2x_tensor_;
    infinilm::runtime::Tensor cap_neg_tensor_;

    std::shared_ptr<Gemma4ClippableLinear> q_proj_;
    std::shared_ptr<Gemma4ClippableLinear> k_proj_;
    std::shared_ptr<Gemma4ClippableLinear> v_proj_;
    std::shared_ptr<Gemma4ClippableLinear> post_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> relative_k_proj_;
    infinilm::weights::Weight per_dim_scale_;

    mutable bool q_dim_scale_cached_ = false;
    mutable infinilm::runtime::Tensor q_dim_scale_2d_; // [1, head_dim]
};

class Gemma4AudioLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioLayer(
        infinilm::runtime::Runtime &runtime,
        const Gemma4AudioParsedConfig &cfg);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &pos_embed,
        const std::vector<infinilm::runtime::Tensor> &block_masks) const;

private:
    double gradient_clipping_;
    std::shared_ptr<Gemma4AudioFeedForward> feed_forward1_;
    std::shared_ptr<Gemma4AudioFeedForward> feed_forward2_;
    std::shared_ptr<Gemma4AudioAttention> self_attn_;
    std::shared_ptr<Gemma4AudioLightConv1d> lconv1d_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_pre_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_post_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_out_;
};

class Gemma4AudioModel : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioModel(
        infinilm::runtime::Runtime &runtime,
        const Gemma4AudioParsedConfig &cfg);

    // input_features: [T, mel_bins] on device (model dtype)
    // input_features_mask: [T] (bool/uint8/int64/float, non-zero = valid, zero = padding), may be empty
    // returns: [valid_T_sub, output_proj_dims] on device (padding frames stripped)
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_features,
        const infinilm::runtime::Tensor &input_features_mask) const;

private:
    Gemma4AudioParsedConfig cfg_;
    infinilm::runtime::Tensor rel_pos_embed_; // [context_size/2 + 1, hidden_size]
    std::shared_ptr<Gemma4AudioSubSampleConvProjection> subsample_conv_projection_;
    std::vector<std::shared_ptr<Gemma4AudioLayer>> layers_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> output_proj_;
};

} // namespace infinilm::models::gemma4
