#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

// Gemma4ClippableLinear: clamps input and output to learned scalar bounds on GPU
// using native MetaX Add + ReLU ops (zero CPU fallback).
class Gemma4ClippableLinear : public infinilm::weights::ModelWeights {
public:
    Gemma4ClippableLinear(
        infinilm::runtime::Runtime &runtime,
        size_t in_features,
        size_t out_features,
        bool use_clipped_linears,
        infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    void ensure_bounds_cached(infinilm::runtime::Runtime &runtime) const;

    bool use_clipped_linears_;
    infinilm::runtime::DataType dtype_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> linear_;

    infinilm::weights::Weight input_min_;
    infinilm::weights::Weight input_max_;
    infinilm::weights::Weight output_min_;
    infinilm::weights::Weight output_max_;

    // Lazily cached [1] device scalars (only populated when finite).
    mutable bool bounds_cached_ = false;
    mutable infinilm::runtime::Tensor input_min_1d_;
    mutable infinilm::runtime::Tensor input_max_1d_;
    mutable infinilm::runtime::Tensor output_min_1d_;
    mutable infinilm::runtime::Tensor output_max_1d_;
};

class Gemma4VisionPatchEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionPatchEmbedder(
        infinilm::runtime::Runtime &runtime,
        const Gemma4VisionParsedConfig &cfg);

    // pixel_values: [num_patches, 3 * patch_size^2] (model dtype, on device)
    // clamped_pos_x / clamped_pos_y: [num_patches] (int64, on device, >= 0)
    // valid_mask: [num_patches, 1] (model dtype, 1.0 valid / 0.0 padding, on device; may be null if no padding)
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &pixel_values,
        const infinilm::runtime::Tensor &clamped_pos_x,
        const infinilm::runtime::Tensor &clamped_pos_y,
        const infinilm::runtime::Tensor &valid_mask) const;

private:
    Gemma4VisionParsedConfig cfg_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_proj_;
    infinilm::weights::Weight position_embedding_table_; // [2, position_embedding_size, hidden_size]
    infinilm::runtime::Tensor neg_half_;
    infinilm::runtime::Tensor two_;
};

class Gemma4VisionMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionMLP(
        infinilm::runtime::Runtime &runtime,
        const Gemma4VisionParsedConfig &cfg);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<Gemma4ClippableLinear> gate_proj_;
    std::shared_ptr<Gemma4ClippableLinear> up_proj_;
    std::shared_ptr<Gemma4ClippableLinear> down_proj_;
};

class Gemma4VisionAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionAttention(
        infinilm::runtime::Runtime &runtime,
        const Gemma4VisionParsedConfig &cfg,
        std::shared_ptr<infinilm::layers::RoPE> rope_2d);

    // hidden_states: [num_patches, hidden_size]
    // clamped_pos_x / clamped_pos_y: [num_patches] (int64, on device)
    // attn_pad_mask: optional [1, 1, num_patches] additive mask (0.0 valid, -1e9 padding)
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &clamped_pos_x,
        const infinilm::runtime::Tensor &clamped_pos_y,
        const infinilm::runtime::Tensor &attn_pad_mask) const;

private:
    infinilm::runtime::Tensor apply_2d_rope(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &x,
        const infinilm::runtime::Tensor &pos_x,
        const infinilm::runtime::Tensor &pos_y) const;

    Gemma4VisionParsedConfig cfg_;
    std::shared_ptr<infinilm::layers::RoPE> rope_2d_;
    std::shared_ptr<Gemma4ClippableLinear> q_proj_;
    std::shared_ptr<Gemma4ClippableLinear> k_proj_;
    std::shared_ptr<Gemma4ClippableLinear> v_proj_;
    std::shared_ptr<Gemma4ClippableLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_ones_;
};

class Gemma4VisionEncoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionEncoderLayer(
        infinilm::runtime::Runtime &runtime,
        const Gemma4VisionParsedConfig &cfg,
        std::shared_ptr<infinilm::layers::RoPE> rope_2d);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &clamped_pos_x,
        const infinilm::runtime::Tensor &clamped_pos_y,
        const infinilm::runtime::Tensor &attn_pad_mask) const;

private:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<Gemma4VisionAttention> self_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<Gemma4VisionMLP> mlp_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
};

class Gemma4VisionEncoder : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionEncoder(
        infinilm::runtime::Runtime &runtime,
        const Gemma4VisionParsedConfig &cfg);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &inputs_embeds,
        const infinilm::runtime::Tensor &clamped_pos_x,
        const infinilm::runtime::Tensor &clamped_pos_y,
        const infinilm::runtime::Tensor &attn_pad_mask) const;

private:
    std::shared_ptr<infinilm::layers::RoPE> rope_2d_;
    std::vector<std::shared_ptr<Gemma4VisionEncoderLayer>> layers_;
};

class Gemma4VisionModel : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionModel(
        infinilm::runtime::Runtime &runtime,
        const Gemma4VisionParsedConfig &cfg);

    // Encodes a single image:
    //   pixel_values: [num_patches, 3 * patch_size^2] (or [1, num_patches, 3 * patch_size^2])
    //   pixel_position_ids: [num_patches, 2] (or [1, num_patches, 2]) int64, (-1, -1) = padding
    // Returns valid pooled soft tokens: [num_valid_soft_tokens, vision_hidden_size] in model dtype.
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &pixel_values,
        const infinilm::runtime::Tensor &pixel_position_ids) const;

private:
    Gemma4VisionParsedConfig cfg_;
    std::shared_ptr<Gemma4VisionPatchEmbedder> patch_embedder_;
    std::shared_ptr<Gemma4VisionEncoder> encoder_;
    infinilm::weights::Weight std_bias_;
    infinilm::weights::Weight std_scale_;
};

class Gemma4MultimodalEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4MultimodalEmbedder(
        infinilm::runtime::Runtime &runtime,
        size_t multimodal_hidden_size,
        size_t text_hidden_size,
        double rms_norm_eps,
        infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &inputs_embeds) const;

private:
    float eps_;
    infinilm::runtime::Tensor ones_weight_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
};

} // namespace infinilm::models::gemma4
