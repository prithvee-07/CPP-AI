// src/loader.cpp — GGUF model loader (README step 1: mmap, parse header,
// populate Model with metadata + tensor views).
//
// SECURITY POSTURE. A model file is untrusted input: every count, length and
// offset in it is attacker-controlled. This parser therefore:
//   * maps the file read-only (PROT_READ, MAP_PRIVATE) and never writes it;
//   * bounds-checks every read against the mapped region before dereferencing;
//   * uses overflow-checked integer arithmetic for all sizes/offsets;
//   * caps structural counts and recursion depth so a crafted file cannot
//     exhaust memory or the stack;
//   * verifies each tensor's [data, data+nbytes) lies fully inside the file;
//   * fails closed — any inconsistency throws std::runtime_error and the
//     mmap is released — rather than returning a partial/misdescribed Model.
// Tensor data is never copied; Tensor::data points into the mmap, which the
// returned ModelFile keeps alive (and munmaps on destruction).
//
// Supported container versions: GGUF v2 and v3 (identical layout for our
// purposes). Supported weight dtypes: F32, F16, Q4_0, Q8_0, Q4_K — the set the
// engine's DType can represent. A tensor in any other ggml quant type is
// rejected with a named error rather than silently mislabeled; extend DType
// (and tensor.cpp's block_geom) to admit more.
#include "moe/loader.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace moe {
namespace {

// ---- GGUF constants --------------------------------------------------------

// "GGUF" as a little-endian uint32 (bytes 0x47 0x47 0x55 0x46).
constexpr uint32_t kGgufMagic = 0x46554747u;

// Defensive caps. Real models stay orders of magnitude under these; the point
// is only to make a hostile count fail fast instead of allocating wildly.
constexpr uint64_t kMaxTensors   = 1u << 24;  // 16M tensors
constexpr uint64_t kMaxMetaKv    = 1u << 24;  // 16M metadata keys
constexpr uint32_t kMaxDims      = 4;         // ggml's GGML_MAX_DIMS
constexpr int      kMaxArrayDepth = 64;       // nested metadata arrays
constexpr uint64_t kMaxAlignment = 1u << 20;

// GGUF metadata value type tags.
enum GgufType : uint32_t {
    GT_U8 = 0, GT_I8 = 1, GT_U16 = 2, GT_I16 = 3, GT_U32 = 4, GT_I32 = 5,
    GT_F32 = 6, GT_BOOL = 7, GT_STRING = 8, GT_ARRAY = 9,
    GT_U64 = 10, GT_I64 = 11, GT_F64 = 12,
};

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("gguf: " + msg);
}

// ---- overflow-checked unsigned arithmetic ----------------------------------

size_t checked_add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) fail("size overflow (add)");
    return a + b;
}
size_t checked_mul(size_t a, size_t b) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) fail("size overflow (mul)");
    return a * b;
}
int64_t checked_mul_i64(int64_t a, int64_t b) {  // a, b >= 0
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) fail("element-count overflow");
    return a * b;
}

// ---- bounds-checked little-endian reader over the mmapped file -------------

class Reader {
public:
    Reader(const uint8_t* base, size_t size) : base_(base), size_(size) {}

    size_t pos() const { return pos_; }
    void seek(size_t p) { if (p > size_) fail("seek past end of file"); pos_ = p; }

    // Returns a pointer to n bytes at the cursor and advances, or throws.
    const uint8_t* take(size_t n) {
        if (n > size_ - pos_) fail("truncated: read past end of file");
        const uint8_t* p = base_ + pos_;
        pos_ += n;
        return p;
    }

    uint8_t  u8()  { return *take(1); }
    uint16_t u16() { auto p = take(2); return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8); }
    uint32_t u32() {
        auto p = take(4);
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }
    uint64_t u64() {
        auto p = take(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
        return v;
    }
    float  f32() { uint32_t b = u32(); float  f; std::memcpy(&f, &b, 4); return f; }
    double f64() { uint64_t b = u64(); double d; std::memcpy(&d, &b, 8); return d; }

    // GGUF string: uint64 length + raw bytes (not NUL-terminated).
    std::string str() {
        uint64_t len = u64();
        const uint8_t* p = take(static_cast<size_t>(len));  // bounds-checks len
        return std::string(reinterpret_cast<const char*>(p), static_cast<size_t>(len));
    }

    // Byte offset of the mmap base (for computing tensor data pointers).
    const uint8_t* base() const { return base_; }
    size_t size() const { return size_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

// ---- metadata values (scalars we care about; arrays are skipped) -----------

using MetaVal = std::variant<std::monostate, int64_t, double, std::string, bool>;
using MetaMap = std::unordered_map<std::string, MetaVal>;

MetaVal read_scalar(Reader& r, uint32_t type) {
    switch (type) {
        case GT_U8:     return int64_t(r.u8());
        case GT_I8:     return int64_t(int8_t(r.u8()));
        case GT_U16:    return int64_t(r.u16());
        case GT_I16:    return int64_t(int16_t(r.u16()));
        case GT_U32:    return int64_t(r.u32());
        case GT_I32:    return int64_t(int32_t(r.u32()));
        case GT_U64:    return int64_t(r.u64());  // values we read fit in i64
        case GT_I64:    return int64_t(r.u64());
        case GT_F32:    return double(r.f32());
        case GT_F64:    return r.f64();
        case GT_BOOL:   return bool(r.u8() != 0);
        case GT_STRING: return r.str();
        default:        fail("unknown metadata value type " + std::to_string(type));
    }
}

void skip_value(Reader& r, uint32_t type, int depth);  // fwd

void skip_array(Reader& r, int depth) {
    if (depth > kMaxArrayDepth) fail("metadata array nested too deep");
    uint32_t elem_type = r.u32();
    uint64_t n = r.u64();
    // Each element consumes >=1 byte, so a bogus huge n throws via bounds
    // checks within at most (remaining bytes) iterations — no runaway loop.
    for (uint64_t i = 0; i < n; ++i) skip_value(r, elem_type, depth + 1);
}

void skip_value(Reader& r, uint32_t type, int depth) {
    switch (type) {
        case GT_U8: case GT_I8: case GT_BOOL:        r.take(1); break;
        case GT_U16: case GT_I16:                    r.take(2); break;
        case GT_U32: case GT_I32: case GT_F32:       r.take(4); break;
        case GT_U64: case GT_I64: case GT_F64:       r.take(8); break;
        case GT_STRING:                              r.str();   break;
        case GT_ARRAY:                               skip_array(r, depth); break;
        default: fail("unknown metadata value type " + std::to_string(type));
    }
}

const MetaVal* meta_find(const MetaMap& m, const std::string& key) {
    auto it = m.find(key);
    return it == m.end() ? nullptr : &it->second;
}

std::optional<int64_t> meta_int(const MetaMap& m, const std::string& key) {
    const MetaVal* v = meta_find(m, key);
    if (!v) return std::nullopt;
    if (auto p = std::get_if<int64_t>(v)) return *p;
    if (auto p = std::get_if<bool>(v))    return int64_t(*p);
    return std::nullopt;
}
std::optional<double> meta_flt(const MetaMap& m, const std::string& key) {
    const MetaVal* v = meta_find(m, key);
    if (!v) return std::nullopt;
    if (auto p = std::get_if<double>(v))  return *p;
    if (auto p = std::get_if<int64_t>(v)) return double(*p);
    return std::nullopt;
}
std::optional<std::string> meta_str(const MetaMap& m, const std::string& key) {
    const MetaVal* v = meta_find(m, key);
    if (!v) return std::nullopt;
    if (auto p = std::get_if<std::string>(v)) return *p;
    return std::nullopt;
}

int32_t narrow32(int64_t v, const char* what) {
    if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max())
        fail(std::string("config value out of int32 range: ") + what);
    return int32_t(v);
}

// ---- ggml tensor type geometry ---------------------------------------------

struct TypeInfo {
    const char* name;
    uint32_t    blck;      // elements per block
    uint32_t    bytes;     // bytes per block
    bool        has_dtype; // representable by moe::DType?
    DType       dtype;
};

std::optional<TypeInfo> ggml_type_info(uint32_t t) {
    switch (t) {
        case 0:  return TypeInfo{"F32",  1,   4,   true,  DType::F32};
        case 1:  return TypeInfo{"F16",  1,   2,   true,  DType::F16};
        case 2:  return TypeInfo{"Q4_0", 32,  18,  true,  DType::Q4_0};
        case 3:  return TypeInfo{"Q4_1", 32,  20,  false, DType::F32};
        case 6:  return TypeInfo{"Q5_0", 32,  22,  false, DType::F32};
        case 7:  return TypeInfo{"Q5_1", 32,  24,  false, DType::F32};
        case 8:  return TypeInfo{"Q8_0", 32,  34,  true,  DType::Q8_0};
        case 9:  return TypeInfo{"Q8_1", 32,  36,  false, DType::F32};
        case 10: return TypeInfo{"Q2_K", 256, 84,  true,  DType::Q2_K};
        case 11: return TypeInfo{"Q3_K", 256, 110, true,  DType::Q3_K};
        case 12: return TypeInfo{"Q4_K", 256, 144, true,  DType::Q4_K};
        case 13: return TypeInfo{"Q5_K", 256, 176, true,  DType::Q5_K};
        case 14: return TypeInfo{"Q6_K", 256, 210, true,  DType::Q6_K};
        case 15: return TypeInfo{"Q8_K", 256, 292, true,  DType::Q8_K};
        case 30: return TypeInfo{"BF16", 1,   2,   false, DType::F32};
        default: return std::nullopt;
    }
}

size_t align_up(size_t x, size_t a) {
    size_t rem = x % a;
    return rem ? checked_add(x, a - rem) : x;
}

// ---- parse: fills model.cfg and model.tensors (views into [base, size)) -----

void parse(const uint8_t* base, size_t size, Model& model) {
    Reader r(base, size);

    if (r.u32() != kGgufMagic) fail("bad magic (not a GGUF file)");
    const uint32_t version = r.u32();
    if (version != 2 && version != 3)
        fail("unsupported GGUF version " + std::to_string(version) + " (need 2 or 3)");

    const uint64_t n_tensors = r.u64();
    const uint64_t n_kv      = r.u64();
    if (n_tensors > kMaxTensors) fail("implausible tensor count");
    if (n_kv > kMaxMetaKv)       fail("implausible metadata count");

    // --- metadata key/value pairs ---
    MetaMap meta;
    meta.reserve(static_cast<size_t>(n_kv < 4096 ? n_kv : 4096));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.str();
        uint32_t type = r.u32();
        if (type == GT_ARRAY) {
            skip_array(r, 0);               // arrays (tokenizer, etc.) aren't needed here
        } else {
            meta.insert_or_assign(std::move(key), read_scalar(r, type));
        }
    }

    // Tensor-data alignment (default 32), validated power-of-two.
    uint64_t alignment = 32;
    if (auto a = meta_int(meta, "general.alignment")) {
        if (*a <= 0 || uint64_t(*a) > kMaxAlignment || (uint64_t(*a) & (uint64_t(*a) - 1)) != 0)
            fail("invalid general.alignment");
        alignment = uint64_t(*a);
    }

    // --- tensor info records ---
    struct RawTensor {
        std::string name;
        std::vector<int64_t> dims;  // ggml ne-order (dims[0] = contiguous)
        uint32_t ggml_type;
        uint64_t offset;            // relative to the (aligned) data section
    };
    std::vector<RawTensor> raw;
    raw.reserve(static_cast<size_t>(n_tensors < 65536 ? n_tensors : 65536));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensor t;
        t.name = r.str();
        uint32_t n_dims = r.u32();
        if (n_dims < 1 || n_dims > kMaxDims) fail("tensor '" + t.name + "' has bad dim count");
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = r.u64();
            if (dim == 0 || dim > uint64_t(std::numeric_limits<int64_t>::max()))
                fail("tensor '" + t.name + "' has invalid dimension");
            t.dims[d] = int64_t(dim);
        }
        t.ggml_type = r.u32();
        t.offset = r.u64();
        raw.push_back(std::move(t));
    }

    // Data section begins at the aligned end of the info section.
    const size_t data_start = align_up(r.pos(), static_cast<size_t>(alignment));
    if (data_start > size) fail("tensor data section starts past end of file");

    // --- materialize tensors as views, validating each byte range ---
    model.tensors.reserve(raw.size());
    for (const RawTensor& t : raw) {
        auto ti = ggml_type_info(t.ggml_type);
        if (!ti) fail("tensor '" + t.name + "' has unknown ggml type " + std::to_string(t.ggml_type));

        int64_t numel = 1;
        for (int64_t d : t.dims) numel = checked_mul_i64(numel, d);

        if (numel % int64_t(ti->blck) != 0)
            fail("tensor '" + t.name + "' element count not a multiple of block size for " + ti->name);
        const size_t nblocks = static_cast<size_t>(numel / int64_t(ti->blck));
        const size_t nbytes  = checked_mul(nblocks, ti->bytes);

        if (t.offset % alignment != 0)
            fail("tensor '" + t.name + "' data offset is not aligned");
        const size_t abs_off = checked_add(data_start, static_cast<size_t>(t.offset));
        const size_t end     = checked_add(abs_off, nbytes);
        if (end > size) fail("tensor '" + t.name + "' data extends past end of file");

        if (!ti->has_dtype)
            fail("tensor '" + t.name + "' uses ggml type " + ti->name +
                 ", which the engine's DType cannot represent yet "
                 "(extend DType + block_geom to load this model)");

        Tensor out;
        out.name   = t.name;
        out.dtype  = ti->dtype;
        // Store shape row-major ({out_features, in_features, ...}), i.e. the
        // reverse of ggml's ne-order where ne[0] is the contiguous dimension.
        out.shape.assign(t.dims.rbegin(), t.dims.rend());
        out.data   = base + abs_off;
        out.nbytes = nbytes;

        if (!model.tensors.insert({t.name, std::move(out)}).second)
            fail("duplicate tensor name '" + t.name + "'");
    }

    // --- hyperparameters from metadata (architecture-prefixed keys) ---
    ModelConfig& cfg = model.cfg;
    const std::string arch = meta_str(meta, "general.architecture").value_or("");
    const std::string p = arch.empty() ? std::string() : arch + ".";
    cfg.rope_type = rope_type_for_arch(arch);  // Norm vs NeoX, per architecture

    auto geti = [&](const std::string& suffix) { return meta_int(meta, p + suffix); };
    auto getf = [&](const std::string& suffix) { return meta_flt(meta, p + suffix); };

    if (auto v = geti("block_count"))                     cfg.n_layers    = narrow32(*v, "block_count");
    if (auto v = geti("attention.head_count"))            cfg.n_heads     = narrow32(*v, "head_count");
    if (auto v = geti("attention.head_count_kv"))         cfg.n_kv_heads  = narrow32(*v, "head_count_kv");
    else                                                  cfg.n_kv_heads  = cfg.n_heads;
    if (auto v = geti("embedding_length"))                cfg.d_model     = narrow32(*v, "embedding_length");
    if (auto v = geti("feed_forward_length"))             cfg.d_ff        = narrow32(*v, "feed_forward_length");
    if (auto v = geti("context_length"))                  cfg.max_seq_len = narrow32(*v, "context_length");
    if (auto v = geti("vocab_size"))                      cfg.vocab_size  = narrow32(*v, "vocab_size");
    if (auto v = getf("attention.layer_norm_rms_epsilon")) cfg.rms_eps    = float(*v);
    if (auto v = getf("rope.freq_base"))                  cfg.rope_theta  = float(*v);

    // MoE block.
    if (auto v = geti("expert_count"))                cfg.n_experts        = narrow32(*v, "expert_count");
    if (auto v = geti("expert_used_count"))           cfg.n_experts_used   = narrow32(*v, "expert_used_count");
    if (auto v = geti("expert_shared_count"))         cfg.n_shared_experts = narrow32(*v, "expert_shared_count");
    if (auto v = geti("expert_feed_forward_length"))  cfg.d_expert_ff      = narrow32(*v, "expert_feed_forward_length");

    // Head dim: explicit key, else derived.
    if (auto v = geti("attention.key_length"))        cfg.d_head = narrow32(*v, "key_length");
    else if (cfg.n_heads > 0 && cfg.d_model > 0)      cfg.d_head = cfg.d_model / cfg.n_heads;

    // vocab_size is often implicit: infer from the token-embedding rows.
    if (cfg.vocab_size == 0) {
        if (const Tensor* emb = model.get("token_embd.weight"))
            cfg.vocab_size = narrow32(emb->rows(), "inferred vocab_size");
        else if (const Tensor* out = model.get("output.weight"))
            cfg.vocab_size = narrow32(out->rows(), "inferred vocab_size");
    }
}

// ---- ModelFile: owns the mmap for the Model's lifetime ---------------------

class GgufModelFile : public ModelFile {
public:
    GgufModelFile(void* map, size_t size) : map_(map), size_(size) {}
    ~GgufModelFile() override {
        if (map_ && map_ != MAP_FAILED) ::munmap(map_, size_);
    }
    GgufModelFile(const GgufModelFile&) = delete;
    GgufModelFile& operator=(const GgufModelFile&) = delete;

    const Model& model() const override { return model_; }

    const uint8_t* base() const { return static_cast<const uint8_t*>(map_); }
    size_t size() const { return size_; }
    Model& mutable_model() { return model_; }

private:
    void*  map_;
    size_t size_;
    Model  model_;
};

}  // namespace

std::unique_ptr<ModelFile> load_gguf(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("cannot open '" + path + "'");

    struct stat st {};
    if (::fstat(fd, &st) != 0) { ::close(fd); fail("cannot stat '" + path + "'"); }
    if (!S_ISREG(st.st_mode)) { ::close(fd); fail("'" + path + "' is not a regular file"); }
    if (st.st_size < 24)      { ::close(fd); fail("'" + path + "' is too small to be a GGUF file"); }

    const size_t size = static_cast<size_t>(st.st_size);
    void* map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);  // the mapping stays valid after the fd is closed
    if (map == MAP_FAILED) fail("mmap failed for '" + path + "'");

    // unique_ptr so a throw from parse() unwinds into ~GgufModelFile -> munmap.
    auto mf = std::make_unique<GgufModelFile>(map, size);
    parse(mf->base(), mf->size(), mf->mutable_model());
    return mf;
}

}  // namespace moe
