// Hand-crafts GGUF v3 files and checks moe::load_gguf against them.
#include "moe/loader.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using std::uint32_t; using std::uint64_t;

struct Buf {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { for (int i=0;i<4;++i) b.push_back(uint8_t(v>>(8*i))); }
    void u64(uint64_t v) { for (int i=0;i<8;++i) b.push_back(uint8_t(v>>(8*i))); }
    void f32(float f) { uint32_t v; std::memcpy(&v,&f,4); u32(v); }
    void str(const std::string& s) { u64(s.size()); for (char c : s) b.push_back(uint8_t(c)); }
    // metadata helpers
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4 /*U32*/); u32(v); }
    void kv_f32(const std::string& k, float v)    { str(k); u32(6 /*F32*/); f32(v); }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8 /*STRING*/); str(v); }
    void align_to(size_t a) { while (b.size() % a) b.push_back(0); }
};

// Build a valid tiny GGUF: arch "llama", 2 tensors (F32 token_embd + F16 ffn).
static std::vector<uint8_t> make_valid() {
    Buf h; // header + metadata + tensor-info
    h.u32(0x46554747u);          // magic "GGUF"
    h.u32(3);                    // version
    h.u64(2);                    // n_tensors
    h.u64(6);                    // n_kv
    h.kv_str("general.architecture", "llama");
    h.kv_u32("llama.block_count", 12);
    h.kv_u32("llama.attention.head_count", 8);
    h.kv_u32("llama.embedding_length", 64);
    h.kv_u32("llama.expert_count", 256);
    h.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);

    // tensor 0: token_embd.weight, ggml ne = [d_model=64, vocab=100] -> F32
    h.str("token_embd.weight"); h.u32(2); h.u64(64); h.u64(100); h.u32(0 /*F32*/); h.u64(0);
    // tensor 1: blk.0.ffn_gate.weight, ne = [64, 32] -> F16, offset after t0
    const uint64_t t0_bytes = uint64_t(64)*100*4;             // 25600, 32-aligned
    h.str("blk.0.ffn_gate.weight"); h.u32(2); h.u64(64); h.u64(32); h.u32(1 /*F16*/); h.u64(t0_bytes);

    // data section begins at 32-aligned end of info
    std::vector<uint8_t> out = h.b;
    while (out.size() % 32) out.push_back(0);
    const size_t data_start = out.size();
    out.resize(data_start + t0_bytes + uint64_t(64)*32*2, 0);
    // stamp a recognizable float at token_embd[0] and a byte in the F16 tensor
    float marker = 1.5f; std::memcpy(out.data()+data_start, &marker, 4);
    out[data_start + t0_bytes] = 0xAB;
    return out;
}

static std::string write_tmp(const std::vector<uint8_t>& bytes, const char* name) {
    std::string path = std::string("./") + name;  // CTest working dir (build/tests)
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    return path;
}

static bool throws(const std::string& path) {
    try { moe::load_gguf(path); return false; }
    catch (const std::exception& e) { std::printf("    rejected: %s\n", e.what()); return true; }
}

int main() {
    // --- happy path ---
    auto good = make_valid();
    auto path = write_tmp(good, "good.gguf");
    auto mf = moe::load_gguf(path);
    const moe::Model& m = mf->model();

    assert(m.cfg.n_layers == 12);
    assert(m.cfg.n_heads == 8);
    assert(m.cfg.n_kv_heads == 8);          // fell back to head_count
    assert(m.cfg.d_model == 64);
    assert(m.cfg.d_head == 8);              // derived 64/8
    assert(m.cfg.n_experts == 256);
    assert(m.cfg.is_moe());
    assert(m.cfg.vocab_size == 100);        // inferred from token_embd rows
    assert(m.cfg.rms_eps == 1e-5f);
    assert(m.cfg.rope_type == moe::RopeType::Norm);  // arch "llama" -> Norm pairing
    assert(m.tensors.size() == 2);

    const moe::Tensor* emb = m.get("token_embd.weight");
    assert(emb && emb->dtype == moe::DType::F32);
    assert(emb->rows() == 100 && emb->cols() == 64);   // reversed ne-order
    assert(emb->numel() == 6400 && emb->nbytes == 25600);
    float got; std::memcpy(&got, emb->data, 4);
    assert(got == 1.5f);                                // view points at real bytes

    const moe::Tensor* ffn = m.get("blk.0.ffn_gate.weight");
    assert(ffn && ffn->dtype == moe::DType::F16);
    assert(ffn->rows() == 32 && ffn->cols() == 64);
    assert(*static_cast<const uint8_t*>(ffn->data) == 0xAB);
    std::printf("[ok] valid GGUF parsed: cfg + 2 tensor views correct\n");

    // --- fail-closed cases ---
    std::printf("[fail-closed checks]\n");

    { auto b = good; b[0] = 0; assert(throws(write_tmp(b, "badmagic.gguf"))); }         // bad magic
    { auto b = good; b[4] = 9; assert(throws(write_tmp(b, "badver.gguf"))); }           // version 9
    { auto b = good; b.resize(30); assert(throws(write_tmp(b, "trunc.gguf"))); }        // truncated mid-metadata

    // tensor offset that runs past EOF: rewrite t1 offset to a huge value by
    // rebuilding with a bogus offset.
    {
        auto b = make_valid();
        // find the second tensor's offset field is hard to locate blindly;
        // instead just chop the data section so the last tensor can't fit.
        b.resize(b.size() - 100);
        assert(throws(write_tmp(b, "oob.gguf")));
    }

    // still unsupported: a non-k ggml quant (Q5_0 = 6) stays rejected.
    {
        Buf h;
        h.u32(0x46554747u); h.u32(3); h.u64(1); h.u64(1);
        h.kv_str("general.architecture", "llama");
        h.str("w"); h.u32(1); h.u64(32); h.u32(6 /*Q5_0*/); h.u64(0);
        std::vector<uint8_t> out = h.b;
        while (out.size() % 32) out.push_back(0);
        out.resize(out.size() + 22, 0); // one Q5_0 block
        assert(throws(write_tmp(out, "q5_0.gguf")));
    }

    // --- k-quants now load (Q6_K = 14, Q2_K = 10) ---
    std::printf("[k-quant checks]\n");
    auto load_kquant = [&](uint32_t ggml_type, uint64_t nelem, uint64_t blk_bytes,
                           moe::DType want, const char* tag) {
        Buf h;
        h.u32(0x46554747u); h.u32(3); h.u64(1); h.u64(1);
        h.kv_str("general.architecture", "llama");
        h.str("w"); h.u32(1); h.u64(nelem); h.u32(ggml_type); h.u64(0);
        std::vector<uint8_t> out = h.b;
        while (out.size() % 32) out.push_back(0);
        const uint64_t nblocks = nelem / 256;
        out.resize(out.size() + nblocks * blk_bytes, 0);
        auto f = moe::load_gguf(write_tmp(out, tag));
        const moe::Tensor* w = f->model().get("w");
        assert(w && w->dtype == want);
        assert(w->numel() == int64_t(nelem));
        assert(w->nbytes == nblocks * blk_bytes);
        assert(moe::block_geom(want).elems == 256);
        assert(moe::block_geom(want).bytes == blk_bytes);
        std::printf("    [ok] %s: %lld elems, %zu bytes\n", tag,
                    (long long)w->numel(), w->nbytes);
    };
    load_kquant(14, 512, 210, moe::DType::Q6_K, "q6k.gguf"); // 2 super-blocks
    load_kquant(10, 256, 84,  moe::DType::Q2_K, "q2k.gguf");
    load_kquant(13, 256, 176, moe::DType::Q5_K, "q5k.gguf");

    std::printf("\nALL TESTS PASSED\n");
    return 0;
}
