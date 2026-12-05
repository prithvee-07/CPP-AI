// moe/model.hpp — model hyperparameters and weight container.
//
// Kept architecture-agnostic enough to cover the current open MoE families
// (DeepSeek-V3/V4, Qwen3.x-A*B, etc.): dense attention + a routed-expert FFN
// with optional shared experts.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include "moe/rope.hpp"
#include "moe/tensor.hpp"

namespace moe {

struct ModelConfig {
    // Transformer shape
    int32_t n_layers      = 0;
    int32_t n_heads       = 0;
    int32_t n_kv_heads    = 0;   // GQA: < n_heads
    int32_t d_model       = 0;
    int32_t d_head        = 0;
    int32_t d_ff          = 0;   // dense/shared-expert FFN width
    int32_t vocab_size    = 0;
    int32_t max_seq_len   = 0;
    float   rope_theta    = 10000.0f;
    float   rms_eps       = 1e-6f;
    RopeType rope_type    = RopeType::NeoX;  // pairing; set per-arch at load

    // MoE
    int32_t n_experts       = 0;  // routed experts per MoE layer (e.g. 256)
    int32_t n_experts_used  = 0;  // top-k per token            (e.g. 8)
    int32_t n_shared_experts = 0; // always-on experts          (e.g. 1)
    int32_t d_expert_ff      = 0; // per-expert FFN width

    bool is_moe() const { return n_experts > 0; }
};

// Owns nothing but the index; Tensor::data points into the mmapped file that
// the loader keeps alive for the model's lifetime.
struct Model {
    ModelConfig cfg;
    std::unordered_map<std::string, Tensor> tensors;  // by name

    const Tensor* get(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

}  // namespace moe
