// moe/tensor.hpp — minimal tensor + quant type definitions.
//
// Design note: a "tensor" here is just a typed, shaped view over a block of
// memory that the loader mmaps from a model file. We never copy weights; the
// engine operates on views. Quantized blocks keep their scale/zero metadata
// inline (ggml-style) so a kernel can dequant a block at a time.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace moe {

enum class DType : uint8_t {
    F32,   // reference path (M1)
    F16,   // half
    Q8_0,  // 8-bit, per-block scale
    Q4_0,  // 4-bit, per-block scale        (M2)
    // k-quants: ggml super-blocks of QK_K = 256 elements (M2+). Each carries
    // block + sub-block scales inline; dequant a 256-element super-block at a
    // time. Byte layouts in block_geom() / tensor.cpp.
    Q2_K,  // 2-bit k-quant
    Q3_K,  // 3-bit k-quant
    Q4_K,  // 4-bit k-quant
    Q5_K,  // 5-bit k-quant
    Q6_K,  // 6-bit k-quant
    Q8_K,  // 8-bit k-quant (activation/intermediate; rare as stored weights)
};

// Bytes per element for dense types; for quant types this is meaningless
// per-element, so use block_size()/block_bytes() instead.
std::size_t dtype_size(DType t);

// Quant block geometry (elements per block, bytes per block). {0,0} => dense.
struct BlockGeom { std::size_t elems; std::size_t bytes; };
BlockGeom block_geom(DType t);

// A non-owning, row-major view of weights living in mmapped model memory.
struct Tensor {
    std::string name;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;   // e.g. {out_features, in_features}
    const void* data = nullptr;   // points into the mmapped file
    std::size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    int64_t rows() const { return shape.empty() ? 0 : shape[0]; }
    int64_t cols() const { return shape.size() < 2 ? 0 : shape[1]; }
};

}  // namespace moe
