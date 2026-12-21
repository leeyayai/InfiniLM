#pragma once

#include "../../execution/submit.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"
#include "runtime/utils.hpp"

#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>
inline std::string gemma4_shape_str(const infinilm::runtime::Tensor &t) {
    if (!t) {
        return "null";
    }
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < t->ndim(); ++i) {
        if (i) {
            oss << ",";
        }
        oss << t->size(i);
    }
    oss << "] dtype=" << static_cast<int>(t->dtype());
    return oss.str();
}

namespace infinilm::models::gemma4::ops {

inline infinilm::runtime::Tensor make_filled_device_tensor(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Shape &shape,
    float value,
    infinilm::runtime::DataType dtype) {
    size_t numel = 1;
    for (auto d : shape) {
        numel *= d;
    }
    auto dst = infinilm::runtime::Tensor::empty_parameter(runtime, shape, dtype);
    auto cpu_dev = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    if (dtype == infinilm::runtime::DataType::kFloat32) {
        std::vector<float> buf(numel, value);
        auto src = infinilm::runtime::Tensor::from_blob(buf.data(), shape, dtype, cpu_dev);
        dst->copy_from(runtime, src);
    } else if (dtype == infinilm::runtime::DataType::kBFloat16) {
        std::vector<bf16_t> buf(numel, ::utils::cast<bf16_t, float>(value));
        auto src = infinilm::runtime::Tensor::from_blob(buf.data(), shape, dtype, cpu_dev);
        dst->copy_from(runtime, src);
    } else if (dtype == infinilm::runtime::DataType::kFloat16) {
        std::vector<fp16_t> buf(numel, ::utils::cast<fp16_t, float>(value));
        auto src = infinilm::runtime::Tensor::from_blob(buf.data(), shape, dtype, cpu_dev);
        dst->copy_from(runtime, src);
    } else {
        throw std::invalid_argument("Gemma4 make_filled_device_tensor requires floating dtype");
    }
    runtime.syncStream();
    return dst;
}

inline infinilm::runtime::Tensor op_mul(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    try {
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), a, b, out);
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("op_mul failed a=") + gemma4_shape_str(a) + " b=" + gemma4_shape_str(b) + ": " + e.what());
    }
    return out;
}

inline infinilm::runtime::Tensor op_add(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b,
    double alpha = 1.0) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    try {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), a, b, alpha, out);
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("op_add failed a=") + gemma4_shape_str(a) + " b=" + gemma4_shape_str(b) + ": " + e.what());
    }
    return out;
}

inline infinilm::runtime::Tensor op_gelu_tanh(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    try {
        infinilm::execution::submit<infini::ops::GelutanhInfinilm>(
            runtime, infini::ops::GelutanhInfinilm::DefaultConfig(runtime.device().type()), x, out);
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("op_gelu_tanh failed x=") + gemma4_shape_str(x) + ": " + e.what());
    }
#pragma GCC diagnostic pop
    return out;
}

inline infinilm::runtime::Tensor op_rms_norm_unscaled(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &ones_weight,
    float eps) {
    auto x_contig = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_contig->shape(), x_contig->dtype());
    try {
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
            x_contig, ones_weight, eps, out);
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("op_rms_norm_unscaled failed x=") + gemma4_shape_str(x_contig) + " w=" + gemma4_shape_str(ones_weight) + ": " + e.what());
    }
    return out;
}

// Computes cap * tanh(logits / cap) = (2 * cap) * sigmoid((2 / cap) * logits) - cap
// using strictly native GPU ops (Mul, Sigmoid, Add) with zero CPU fallback.
inline infinilm::runtime::Tensor op_logit_softcap(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &logits,
    const infinilm::runtime::Tensor &two_over_cap,
    const infinilm::runtime::Tensor &two_times_cap,
    const infinilm::runtime::Tensor &neg_cap) {
    auto out = logits;
    auto tmp = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), out, two_over_cap, tmp);
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), tmp, out);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), out, two_times_cap, tmp);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), tmp, neg_cap, 1.0, out);
    return out;
}

inline infinilm::runtime::Tensor op_relu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Relu>(
        runtime, infini::ops::Relu::DefaultConfig(runtime.device().type()), x, out);
    return out;
}

// Pure-GPU clamp using native Add + ReLU:
//   max(x, lo) = relu(x - lo) + lo
//   min(y, hi) = y - relu(y - hi)
inline infinilm::runtime::Tensor op_clamp(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &lo_1d,
    const infinilm::runtime::Tensor &hi_1d) {
    if (!lo_1d && !hi_1d) {
        return x;
    }
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    const std::optional<infinilm::runtime::Tensor> min_opt = lo_1d ? std::optional<infinilm::runtime::Tensor>{lo_1d} : std::nullopt;
    const std::optional<infinilm::runtime::Tensor> max_opt = hi_1d ? std::optional<infinilm::runtime::Tensor>{hi_1d} : std::nullopt;
    infinilm::execution::submit<infini::ops::Clamp>(
        runtime, infini::ops::Clamp::DefaultConfig(runtime.device().type()),
        x, min_opt, max_opt, out);
    return out;
}

// Reads a single scalar weight tensor (1 element, 0-D or 1-D) to host float
// for control-plane finiteness checks (e.g. ClippableLinear bounds).
inline float read_scalar_float(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &t) {
    if (!t || t->numel() != 1) {
        throw std::invalid_argument("read_scalar_float requires a 1-element tensor");
    }
    const auto cpu = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
    const auto copy_bytes = [&](void *dst, size_t nbytes) {
        if (t->device() == cpu) {
            std::memcpy(dst, t->data(), nbytes);
        } else {
            runtime.memcpyD2H(dst, t->data(), nbytes);
            runtime.syncStream();
        }
    };
    if (t->dtype() == infinilm::runtime::DataType::kFloat32) {
        float val = 0.0f;
        copy_bytes(&val, sizeof(float));
        return val;
    }
    if (t->dtype() == infinilm::runtime::DataType::kBFloat16) {
        uint16_t bits = 0;
        copy_bytes(&bits, sizeof(uint16_t));
        uint32_t u32 = static_cast<uint32_t>(bits) << 16;
        float val = 0.0f;
        std::memcpy(&val, &u32, sizeof(float));
        return val;
    }
    if (t->dtype() == infinilm::runtime::DataType::kFloat16) {
        fp16_t raw{};
        copy_bytes(&raw, sizeof(fp16_t));
        return ::utils::cast<float, fp16_t>(raw);
    }
    throw std::invalid_argument("read_scalar_float unsupported dtype");
}

inline infinilm::runtime::Tensor op_cat(
    infinilm::runtime::Runtime &runtime,
    const std::vector<infinilm::runtime::Tensor> &tensors,
    int64_t dim) {
    if (tensors.empty()) {
        throw std::invalid_argument("op_cat requires non-empty tensor list");
    }
    auto out_shape = tensors[0]->shape();
    const size_t d = dim < 0 ? static_cast<size_t>(static_cast<int64_t>(out_shape.size()) + dim) : static_cast<size_t>(dim);
    size_t sum_d = 0;
    std::vector<infinilm::runtime::Tensor> contig;
    contig.reserve(tensors.size());
    for (const auto &t : tensors) {
        auto c = t->is_contiguous() ? t : t->contiguous(runtime);
        sum_d += c->size(d);
        contig.push_back(std::move(c));
    }
    out_shape[d] = sum_d;
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, tensors[0]->dtype());
    infinilm::execution::submit<infini::ops::Cat>(
        runtime, infini::ops::Cat::DefaultConfig(runtime.device().type()), contig, dim, out);
    return out;
}

inline infinilm::runtime::Tensor op_silu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) {
    auto x_c = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_c->shape(), x_c->dtype());
    infinilm::execution::submit<infini::ops::Silu>(
        runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()), x_c, out);
    return out;
}

inline infinilm::runtime::Tensor op_sigmoid(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) {
    auto x_c = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_c->shape(), x_c->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), x_c, out);
    return out;
}

inline infinilm::runtime::Tensor op_zeros(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype) {
    auto out = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()), out, 0.0, out);
    return out;
}

inline infinilm::runtime::Tensor op_clamp_scalar(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    double lo,
    double hi) {
    auto x_c = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_c->shape(), x_c->dtype());
    infinilm::execution::submit<infini::ops::Clamp>(
        runtime, infini::ops::Clamp::DefaultConfig(runtime.device().type()),
        x_c, std::optional<double>(lo), std::optional<double>(hi), out);
    return out;
}

inline infinilm::runtime::Tensor op_layer_norm_no_bias(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &weight,
    float eps) {
    auto x_c = x->is_contiguous() ? x : x->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, x_c->shape(), x_c->dtype());
    infinilm::execution::submit<infini::ops::LayerNorm>(
        runtime, infini::ops::LayerNorm::DefaultConfig(runtime.device().type()),
        x_c, weight, std::optional<infinilm::runtime::Tensor>(std::nullopt), eps, out);
    return out;
}

inline infinilm::runtime::Tensor op_conv2d(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight,
    const std::vector<int64_t> &stride,
    const std::vector<int64_t> &padding,
    const std::vector<int64_t> &dilation,
    int64_t groups) {
    auto in_c = input->is_contiguous() ? input : input->contiguous(runtime);
    const size_t N = in_c->size(0);
    const size_t H_in = in_c->size(2);
    const size_t W_in = in_c->size(3);
    const size_t C_out = weight->size(0);
    const size_t kH = weight->size(2);
    const size_t kW = weight->size(3);
    const size_t H_out = (H_in + 2 * static_cast<size_t>(padding[0]) - static_cast<size_t>(dilation[0]) * (kH - 1) - 1)
                           / static_cast<size_t>(stride[0])
                       + 1;
    const size_t W_out = (W_in + 2 * static_cast<size_t>(padding[1]) - static_cast<size_t>(dilation[1]) * (kW - 1) - 1)
                           / static_cast<size_t>(stride[1])
                       + 1;
    auto out = infinilm::runtime::Tensor::empty(runtime, {N, C_out, H_out, W_out}, in_c->dtype());
    infinilm::execution::submit<infini::ops::Conv2d>(
        runtime, infini::ops::Conv2d::DefaultConfig(runtime.device().type()),
        in_c, weight, std::optional<infinilm::runtime::Tensor>(std::nullopt),
        stride, padding, dilation, groups, out);
    return out;
}

inline infinilm::runtime::Tensor op_conv1d(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight,
    const std::vector<int64_t> &stride,
    const std::vector<int64_t> &padding,
    const std::vector<int64_t> &dilation,
    int64_t groups) {
    auto in_c = input->is_contiguous() ? input : input->contiguous(runtime);
    const size_t N = in_c->size(0);
    const size_t L_in = in_c->size(2);
    const size_t C_out = weight->size(0);
    const size_t kL = weight->size(2);
    const size_t L_out = (L_in + 2 * static_cast<size_t>(padding[0]) - static_cast<size_t>(dilation[0]) * (kL - 1) - 1)
                           / static_cast<size_t>(stride[0])
                       + 1;
    auto out = infinilm::runtime::Tensor::empty(runtime, {N, C_out, L_out}, in_c->dtype());
    infinilm::execution::submit<infini::ops::Conv1d>(
        runtime, infini::ops::Conv1d::DefaultConfig(runtime.device().type()),
        in_c, weight, std::optional<infinilm::runtime::Tensor>(std::nullopt),
        stride, padding, dilation, groups, out);
    return out;
}

} // namespace infinilm::models::gemma4::ops
