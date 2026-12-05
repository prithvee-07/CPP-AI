// moe/forward.hpp — M1 reference forward pass (embed -> layers -> logits).
//
// Single-sequence, CPU, F32 reference. Correctness is the only goal: this is
// the oracle every later optimization (quant kernels, SIMD, GPU, the expert
// scheduler) is checked against. It drives the pieces already built: the GGUF
// Model, dequant, the Backend (matvec/expert_ffn) and the KV-cache.
//
// Tensor names follow the llama.cpp/GGUF convention (token_embd.weight,
// blk.{i}.attn_*.weight, blk.{i}.ffn_*_exps.weight, output_norm.weight, ...).
//
// MODEL-SPECIFIC CONVENTIONS (must be confirmed against a reference impl to
// claim bit/token match — see forward.cpp for where each is applied):
//   * RoPE pairing is chosen per-architecture by the loader (Norm for the
//     llama family, NeoX for the Qwen/DeepSeek targets); overridable here;
//   * router gating is softmax over all experts, top-k selected, the k weights
//     renormalized to sum 1;
//   * a shared expert, if present, is added with weight 1.
// These are the common choices; some models (e.g. DeepSeek-V3 sigmoid gating)
// differ and will need a switch here.
#pragma once
#include <cstdint>
#include <optional>
#include <span>
#include <vector>
#include "moe/backend.hpp"
#include "moe/kv_cache.hpp"
#include "moe/model.hpp"

namespace moe {

class Runner {
public:
    // `max_seq` caps the KV-cache length (0 = use the model's context_length).
    // A real model's advertised context can be enormous; cap it for bounded
    // memory when you only need a short run. `rope_override`, if set, replaces
    // the model's per-architecture RoPE pairing (for verification / debugging).
    Runner(const Model& model, Backend& backend, int32_t max_seq = 0,
           std::optional<RopeType> rope_override = std::nullopt);

    // Run one token at sequence position `pos` (0-based, strictly increasing),
    // append its K/V to the cache, and write vocab_size logits into `out`.
    void forward(int32_t token, int32_t pos, std::span<float> out);

    // Run a whole prompt (positions 0..n-1) and return the last token's logits.
    std::vector<float> forward_prompt(std::span<const int32_t> tokens);

    // argmax over the last-token logits of a prompt (greedy next token).
    int32_t greedy_next(std::span<const int32_t> tokens);

    const ModelConfig& config() const { return cfg_; }

private:
    void   embed(int32_t token, std::span<float> x) const;
    void   rmsnorm(std::span<float> out, std::span<const float> x, const Tensor& w) const;
    void   attention(int layer, int32_t pos, std::span<float> x);
    void   ffn(int layer, std::span<const float> h, std::span<float> out);

    const Model&  m_;
    Backend&      be_;
    ModelConfig   cfg_;
    KVCache       kv_;
};

}  // namespace moe
