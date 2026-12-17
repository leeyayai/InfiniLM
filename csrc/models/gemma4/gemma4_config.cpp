#include "gemma4_config.hpp"

#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace infinilm::models::gemma4 {

namespace {

Gemma4RopeParams parse_rope_params(const nlohmann::json &text_json, const std::string &layer_type, double default_theta) {
    Gemma4RopeParams out;
    out.rope_theta = default_theta;
    if (!text_json.contains("rope_parameters") || !text_json.at("rope_parameters").is_object()) {
        return out;
    }
    const auto &rp = text_json.at("rope_parameters");
    if (!rp.contains(layer_type) || !rp.at(layer_type).is_object()) {
        return out;
    }
    const auto &sub = rp.at(layer_type);
    if (sub.contains("rope_type") && sub.at("rope_type").is_string()) {
        out.rope_type = sub.at("rope_type").get<std::string>();
    }
    if (sub.contains("rope_theta") && sub.at("rope_theta").is_number()) {
        out.rope_theta = sub.at("rope_theta").get<double>();
    }
    if (sub.contains("partial_rotary_factor") && sub.at("partial_rotary_factor").is_number()) {
        out.partial_rotary_factor = sub.at("partial_rotary_factor").get<double>();
    }
    if (sub.contains("factor") && sub.at("factor").is_number()) {
        out.factor = sub.at("factor").get<double>();
    }
    return out;
}

template <typename T>
T get_or_null(const nlohmann::json &j, const char *key, T default_val) {
    if (!j.contains(key) || j.at(key).is_null()) {
        return default_val;
    }
    return j.at(key).get<T>();
}

} // namespace

Gemma4TextParsedConfig parse_gemma4_text_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    if (!config) {
        throw std::invalid_argument("parse_gemma4_text_config requires non-null ModelConfig");
    }
    const auto &root = config->get_config_json();
    const nlohmann::json &text = root.contains("text_config") && root.at("text_config").is_object()
                                   ? root.at("text_config")
                                   : root;

    Gemma4TextParsedConfig cfg;
    cfg.vocab_size = get_or_null<size_t>(text, "vocab_size", 262144);
    cfg.vocab_size_per_layer_input = get_or_null<size_t>(text, "vocab_size_per_layer_input", cfg.vocab_size);
    cfg.hidden_size = get_or_null<size_t>(text, "hidden_size", 1536);
    cfg.intermediate_size = get_or_null<size_t>(text, "intermediate_size", 6144);
    cfg.num_hidden_layers = get_or_null<size_t>(text, "num_hidden_layers", 35);
    cfg.num_attention_heads = get_or_null<size_t>(text, "num_attention_heads", 8);
    cfg.num_key_value_heads = get_or_null<size_t>(text, "num_key_value_heads", 1);
    cfg.num_global_key_value_heads = get_or_null<size_t>(text, "num_global_key_value_heads", cfg.num_key_value_heads);
    cfg.head_dim = get_or_null<size_t>(text, "head_dim", 256);
    cfg.global_head_dim = get_or_null<size_t>(text, "global_head_dim", cfg.head_dim);
    cfg.hidden_size_per_layer_input = get_or_null<size_t>(text, "hidden_size_per_layer_input", 0);
    cfg.max_position_embeddings = get_or_null<size_t>(text, "max_position_embeddings", 131072);
    cfg.sliding_window = get_or_null<int64_t>(text, "sliding_window", 512);
    cfg.rms_norm_eps = get_or_null<double>(text, "rms_norm_eps", 1e-6);
    cfg.final_logit_softcapping = get_or_null<double>(text, "final_logit_softcapping", 0.0);
    cfg.attention_bias = get_or_null<bool>(text, "attention_bias", false);
    cfg.attention_k_eq_v = get_or_null<bool>(text, "attention_k_eq_v", false);
    cfg.use_double_wide_mlp = get_or_null<bool>(text, "use_double_wide_mlp", false);
    cfg.tie_word_embeddings = get_or_null<bool>(
        root, "tie_word_embeddings", get_or_null<bool>(text, "tie_word_embeddings", true));
    cfg.enable_moe_block = get_or_null<bool>(text, "enable_moe_block", false);
    cfg.num_experts = get_or_null<size_t>(text, "num_experts", 0);
    cfg.top_k_experts = get_or_null<size_t>(text, "top_k_experts", 0);
    cfg.moe_intermediate_size = get_or_null<size_t>(text, "moe_intermediate_size", 0);
    cfg.num_kv_shared_layers = get_or_null<size_t>(text, "num_kv_shared_layers", 0);
    cfg.pad_token_id = get_or_null<int64_t>(text, "pad_token_id", 0);
    cfg.image_token_id = get_or_null<int64_t>(root, "image_token_id", 258880);
    cfg.audio_token_id = get_or_null<int64_t>(root, "audio_token_id", 258881);
    cfg.video_token_id = get_or_null<int64_t>(root, "video_token_id", 258884);
    cfg.use_bidirectional_attention = get_or_null<std::string>(text, "use_bidirectional_attention", "");

    if (cfg.num_hidden_layers == 0 || cfg.hidden_size == 0 || cfg.num_attention_heads == 0
        || cfg.num_key_value_heads == 0 || cfg.head_dim == 0 || cfg.global_head_dim == 0) {
        throw std::invalid_argument("Gemma4 text config requires positive model dimensions");
    }
    if (cfg.num_kv_shared_layers >= cfg.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 num_kv_shared_layers must be less than num_hidden_layers");
    }
    if (cfg.sliding_window <= 0 || cfg.sliding_window > std::numeric_limits<int>::max() - 126LL) {
        throw std::invalid_argument("Gemma4 sliding_window must be a positive bounded integer");
    }

    if (text.contains("layer_types") && text.at("layer_types").is_array()) {
        cfg.layer_types = text.at("layer_types").get<std::vector<std::string>>();
        if (cfg.layer_types.size() != cfg.num_hidden_layers) {
            throw std::invalid_argument("Gemma4 layer_types length must equal num_hidden_layers");
        }
    } else {
        cfg.layer_types.assign(cfg.num_hidden_layers, "sliding_attention");
        cfg.layer_types.back() = "full_attention";
    }
    for (const auto &lt : cfg.layer_types) {
        if (lt != "sliding_attention" && lt != "full_attention") {
            throw std::invalid_argument("Unsupported Gemma4 layer_type: " + lt);
        }
    }

    cfg.kv_sharing_modes.assign(cfg.num_hidden_layers, "none");
    cfg.kv_source_layers.assign(cfg.num_hidden_layers, -1);
    if (cfg.num_kv_shared_layers > 0) {
        const size_t first_shared = cfg.num_hidden_layers - cfg.num_kv_shared_layers;
        std::unordered_map<std::string, int> last_non_shared;
        for (size_t i = 0; i < first_shared; ++i) {
            last_non_shared[cfg.layer_types[i]] = static_cast<int>(i);
        }
        for (size_t i = first_shared; i < cfg.num_hidden_layers; ++i) {
            const auto &lt = cfg.layer_types[i];
            auto it = last_non_shared.find(lt);
            if (it == last_non_shared.end()) {
                throw std::invalid_argument("Gemma4 KV-shared layer has no preceding source layer of type " + lt);
            }
            cfg.kv_sharing_modes[i] = "reuse";
            cfg.kv_source_layers[i] = it->second;
            cfg.kv_sharing_modes[static_cast<size_t>(it->second)] = "store";
        }
    }

    cfg.sliding_rope = parse_rope_params(text, "sliding_attention", 10000.0);
    cfg.full_rope = parse_rope_params(text, "full_attention", 1000000.0);
    cfg.dtype = config->get_dtype();
    return cfg;
}


Gemma4VisionParsedConfig parse_gemma4_vision_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    Gemma4VisionParsedConfig cfg;
    if (!config) {
        return cfg;
    }
    const auto &root = config->get_config_json();
    if (!root.contains("vision_config") || !root.at("vision_config").is_object()) {
        return cfg;
    }
    const auto &vc = root.at("vision_config");
    cfg.enabled = true;
    cfg.hidden_size = get_or_null<size_t>(vc, "hidden_size", 768);
    cfg.intermediate_size = get_or_null<size_t>(vc, "intermediate_size", 3072);
    cfg.num_hidden_layers = get_or_null<size_t>(vc, "num_hidden_layers", 16);
    cfg.num_attention_heads = get_or_null<size_t>(vc, "num_attention_heads", 12);
    cfg.num_key_value_heads = get_or_null<size_t>(vc, "num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim = get_or_null<size_t>(vc, "head_dim", cfg.hidden_size / cfg.num_attention_heads);
    cfg.patch_size = get_or_null<size_t>(vc, "patch_size", 16);
    cfg.pooling_kernel_size = get_or_null<size_t>(vc, "pooling_kernel_size", 3);
    cfg.position_embedding_size = get_or_null<size_t>(vc, "position_embedding_size", 10240);
    cfg.rms_norm_eps = get_or_null<double>(vc, "rms_norm_eps", 1e-6);
    cfg.standardize = get_or_null<bool>(vc, "standardize", false);
    cfg.use_clipped_linears = get_or_null<bool>(vc, "use_clipped_linears", false);
    if (vc.contains("rope_parameters") && vc.at("rope_parameters").is_object()) {
        cfg.rope_theta = get_or_null<double>(vc.at("rope_parameters"), "rope_theta", 100.0);
    } else {
        cfg.rope_theta = get_or_null<double>(vc, "rope_theta", 100.0);
    }
    cfg.dtype = config->get_dtype();
    return cfg;
}


Gemma4AudioParsedConfig parse_gemma4_audio_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    Gemma4AudioParsedConfig cfg;
    if (!config) {
        return cfg;
    }
    const auto &root = config->get_config_json();
    if (!root.contains("audio_config") || !root.at("audio_config").is_object()) {
        return cfg;
    }
    const auto &ac = root.at("audio_config");
    cfg.enabled = true;
    cfg.hidden_size = get_or_null<size_t>(ac, "hidden_size", 1024);
    cfg.num_hidden_layers = get_or_null<size_t>(ac, "num_hidden_layers", 12);
    cfg.num_attention_heads = get_or_null<size_t>(ac, "num_attention_heads", 8);
    cfg.output_proj_dims = get_or_null<size_t>(ac, "output_proj_dims", 1536);
    if (ac.contains("subsampling_conv_channels") && ac.at("subsampling_conv_channels").is_array()
        && ac.at("subsampling_conv_channels").size() >= 2) {
        cfg.subsampling_conv_channels = {
            ac.at("subsampling_conv_channels")[0].get<size_t>(),
            ac.at("subsampling_conv_channels")[1].get<size_t>()
        };
    }
    cfg.conv_kernel_size = get_or_null<size_t>(ac, "conv_kernel_size", 5);
    cfg.attention_chunk_size = get_or_null<size_t>(ac, "attention_chunk_size", 12);
    cfg.attention_context_left = get_or_null<size_t>(ac, "attention_context_left", 13);
    cfg.attention_context_right = get_or_null<size_t>(ac, "attention_context_right", 0);
    cfg.attention_logit_cap = get_or_null<double>(ac, "attention_logit_cap", 50.0);
    cfg.attention_invalid_logits_value = get_or_null<double>(ac, "attention_invalid_logits_value", -1e9);
    cfg.residual_weight = get_or_null<double>(ac, "residual_weight", 0.5);
    cfg.gradient_clipping = get_or_null<double>(ac, "gradient_clipping", 1e10);
    cfg.rms_norm_eps = get_or_null<double>(ac, "rms_norm_eps", 1e-6);
    cfg.use_clipped_linears = get_or_null<bool>(ac, "use_clipped_linears", true);
    cfg.dtype = config->get_dtype();
    return cfg;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config || model_config->get<std::string>("model_type") != "gemma4_text") {
        throw std::invalid_argument("create_gemma4_text_model_config requires model_type == gemma4_text");
    }
    auto &text_json = model_config->get_config_json();
    if (!text_json.contains("torch_dtype")) {
        text_json["torch_dtype"] = get_or_null<std::string>(text_json, "dtype", "bfloat16");
    }
    // Validate parsed geometry eagerly.
    (void)parse_gemma4_text_config(model_config);
    return model_config;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config || model_config->get<std::string>("model_type") != "gemma4") {
        throw std::invalid_argument("create_gemma4_model_config requires model_type == gemma4");
    }
    auto &root = model_config->get_config_json();
    if (!root.contains("text_config") || !root.at("text_config").is_object()) {
        throw std::invalid_argument("Gemma4 config requires a text_config object");
    }
    auto &text_json = root.at("text_config");
    if (!text_json.contains("model_type")) {
        text_json["model_type"] = "gemma4_text";
    }
    if (!root.contains("torch_dtype")) {
        root["torch_dtype"] = get_or_null<std::string>(
            root, "dtype", get_or_null<std::string>(text_json, "dtype", "bfloat16"));
    }
    if (!text_json.contains("torch_dtype")) {
        text_json["torch_dtype"] = root["torch_dtype"];
    }
    // Validate parsed geometry eagerly.
    (void)parse_gemma4_text_config(model_config);
    return model_config;
}

} // namespace infinilm::models::gemma4
