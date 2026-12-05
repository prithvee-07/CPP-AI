// moe/rope.hpp — rotary position embedding (RoPE) variants.
//
// Two pairings exist and models disagree on which:
//   Norm — rotate consecutive pairs (2i, 2i+1); used by the GGUF `llama` family
//          (the converter permutes Q/K so this reproduces HF's rotate-half).
//   NeoX — rotate halves (i, i+d_head/2); used by most modern archs
//          (GPT-NeoX, Falcon, Qwen, DeepSeek, ...).
// Picking the wrong one silently corrupts attention, so it is selected per
// architecture at load time (and overridable — see moe_run --rope).
#pragma once
#include <cstdint>
#include <string>

namespace moe {

enum class RopeType : uint8_t { None, Norm, NeoX };

// Maps a GGUF general.architecture string to its RoPE pairing, mirroring
// llama.cpp's llama_model_rope_type(). Conservative: only architectures
// confirmed to use Norm are listed; everything else defaults to NeoX (the
// common modern case, including the Qwen/DeepSeek targets). Verify/extend per
// target against llama.cpp; the moe_run --rope flag overrides at runtime.
RopeType rope_type_for_arch(const std::string& arch);

// Rotate `heads` consecutive head-vectors (each `d_head` long) in `vec` for
// sequence position `pos`, using base frequency `theta`. None is a no-op.
// Rotates the full head dimension (partial/`n_rot` rope is not modeled yet).
void apply_rope(RopeType type, float* vec, int heads, int d_head,
                int32_t pos, float theta);

}  // namespace moe
