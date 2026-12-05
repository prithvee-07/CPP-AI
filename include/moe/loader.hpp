// moe/loader.hpp — model file loader interface.
//
// Recommendation: read the GGUF container rather than inventing a format —
// every current open model ships (or converts cleanly) to GGUF, and the
// metadata + quant block layout are stable. Implement mmap + a GGUF header
// parser here; the rest of the engine only ever sees Model/Tensor.
#pragma once
#include <memory>
#include <string>
#include "moe/model.hpp"

namespace moe {

class ModelFile {
public:
    virtual ~ModelFile() = default;
    virtual const Model& model() const = 0;
};

// Throws std::runtime_error on failure. Keeps the file mmapped for the
// returned object's lifetime (Tensor::data stays valid until it is destroyed).
std::unique_ptr<ModelFile> load_gguf(const std::string& path);

}  // namespace moe
