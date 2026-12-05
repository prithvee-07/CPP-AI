// src/rope.cpp — RoPE pairing selection and application. See moe/rope.hpp.
#include "moe/rope.hpp"

#include <cmath>

namespace moe {

RopeType rope_type_for_arch(const std::string& arch) {
    // Norm = rotate consecutive pairs (2i, 2i+1). The GGUF converter permutes
    // Q/K for these architectures so Norm reproduces the original rotate-half;
    // the clearest and most load-bearing case is the `llama` family. This list
    // is intentionally conservative: only architectures confirmed to use Norm
    // appear here. Everything else defaults to NeoX (rotate halves) — the
    // common modern case, including the Qwen and DeepSeek MoE targets. Verify
    // and extend per target against llama.cpp's llama_model_rope_type(); the
    // moe_run --rope flag overrides this at runtime for experimentation.
    if (arch == "llama" || arch == "baichuan") return RopeType::Norm;
    return RopeType::NeoX;
}

void apply_rope(RopeType type, float* vec, int heads, int d_head,
                int32_t pos, float theta) {
    if (type == RopeType::None) return;
    const int half = d_head / 2;
    for (int h = 0; h < heads; ++h) {
        float* v = vec + static_cast<std::size_t>(h) * static_cast<std::size_t>(d_head);
        for (int i = 0; i < half; ++i) {
            const float freq =
                std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(d_head));
            const float angle = static_cast<float>(pos) * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            // Norm pairs (2i, 2i+1); NeoX pairs (i, i+half). Same rotation.
            const int a = (type == RopeType::Norm) ? (2 * i)     : i;
            const int b = (type == RopeType::Norm) ? (2 * i + 1) : (i + half);
            const float x0 = v[a];
            const float x1 = v[b];
            v[a] = x0 * c - x1 * s;
            v[b] = x0 * s + x1 * c;
        }
    }
}

}  // namespace moe
