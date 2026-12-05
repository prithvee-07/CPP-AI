// moe/kv_cache.hpp — per-sequence key/value cache.
//
// Lives in VRAM on the GPU path (it is read every token by attention, so it
// must be on the high-bandwidth device). Simple contiguous ring for now;
// paged/quantized KV is a later optimization.
#pragma once
#include <cstdint>
#include <vector>
#include "moe/model.hpp"

namespace moe {

class KVCache {
public:
    KVCache(const ModelConfig& c)
        : cfg_(c),
          k_(static_cast<std::size_t>(c.n_layers) * c.max_seq_len *
             c.n_kv_heads * c.d_head, 0.0f),
          v_(k_.size(), 0.0f) {}

    int32_t pos() const { return pos_; }
    void reset() { pos_ = 0; }
    void advance() { if (pos_ < cfg_.max_seq_len) ++pos_; }

    // Slot for (layer, position) — attention writes K/V here then reads [0..pos].
    float* k_at(int layer, int position) { return &k_[offset(layer, position)]; }
    float* v_at(int layer, int position) { return &v_[offset(layer, position)]; }

private:
    std::size_t offset(int layer, int position) const {
        const std::size_t per_tok =
            static_cast<std::size_t>(cfg_.n_kv_heads) * cfg_.d_head;
        return (static_cast<std::size_t>(layer) * cfg_.max_seq_len + position) * per_tok;
    }
    ModelConfig cfg_;
    std::vector<float> k_, v_;
    int32_t pos_ = 0;
};

}  // namespace moe
