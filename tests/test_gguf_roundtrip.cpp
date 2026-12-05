// On-disk integration test: write a tiny F32 GGUF, load it through the real
// loader (mmap + parse), run the forward pass, and assert it reproduces the
// logits pinned by the in-memory forward test (test_forward.cpp). This guards
// the loader + mmap-lifetime + forward integration against regressions; the
// independent numeric oracle for those logits lives in test_forward.cpp.
#include "moe/cpu_backend.hpp"
#include "moe/forward.hpp"
#include "moe/loader.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using std::uint8_t; using std::uint32_t; using std::uint64_t;

static const int DM = 4, NH = 2, NKV = 2, DH = 2, VOCAB = 3, NE = 2, DFF = 4;
static const int QD = NH * DH, KVD = NKV * DH;

static std::vector<float> gen(int n, double seed) {   // identical to test_forward
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = 0.1f * std::sin(seed * 1.7 + i * 0.9 + 0.3);
    return v;
}

struct Buf {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i))); }
    void f32(float f) { uint32_t v; std::memcpy(&v, &f, 4); u32(v); }
    void str(const std::string& s) { u64(s.size()); for (char ch : s) b.push_back(uint8_t(ch)); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4); u32(v); }
    void kv_f32(const std::string& k, float v)    { str(k); u32(6); f32(v); }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8); str(v); }
};

struct T { std::string name; std::vector<uint64_t> ne; std::vector<float> data; };
static uint64_t align32(uint64_t x) { uint64_t r = x % 32; return r ? x + (32 - r) : x; }

static void write_gguf(const std::string& path) {
    std::vector<T> ts = {
        {"token_embd.weight",          {DM, VOCAB},    gen(VOCAB * DM, 1)},
        {"blk.0.attn_norm.weight",     {DM},           gen(DM, 2)},
        {"blk.0.attn_q.weight",        {DM, QD},       gen(QD * DM, 3)},
        {"blk.0.attn_k.weight",        {DM, KVD},      gen(KVD * DM, 4)},
        {"blk.0.attn_v.weight",        {DM, KVD},      gen(KVD * DM, 5)},
        {"blk.0.attn_output.weight",   {QD, DM},       gen(DM * QD, 6)},
        {"blk.0.ffn_norm.weight",      {DM},           gen(DM, 7)},
        {"blk.0.ffn_gate_inp.weight",  {DM, NE},       gen(NE * DM, 8)},
        {"blk.0.ffn_gate_exps.weight", {DM, DFF, NE},  gen(NE * DFF * DM, 9)},
        {"blk.0.ffn_up_exps.weight",   {DM, DFF, NE},  gen(NE * DFF * DM, 10)},
        {"blk.0.ffn_down_exps.weight", {DFF, DM, NE},  gen(NE * DM * DFF, 11)},
        {"output_norm.weight",         {DM},           gen(DM, 12)},
        {"output.weight",              {DM, VOCAB},    gen(VOCAB * DM, 13)},
    };

    Buf h;
    h.u32(0x46554747u); h.u32(3); h.u64(ts.size()); h.u64(13);
    h.kv_str("general.architecture", "llama");
    h.kv_u32("llama.block_count", 1);
    h.kv_u32("llama.embedding_length", DM);
    h.kv_u32("llama.attention.head_count", NH);
    h.kv_u32("llama.attention.head_count_kv", NKV);
    h.kv_u32("llama.feed_forward_length", DFF);
    h.kv_u32("llama.context_length", 8);
    h.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    h.kv_f32("llama.rope.freq_base", 10000.0f);
    h.kv_u32("llama.expert_count", NE);
    h.kv_u32("llama.expert_used_count", 1);
    h.kv_u32("llama.expert_feed_forward_length", DFF);
    h.kv_u32("llama.vocab_size", VOCAB);

    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const T& t : ts) {
        h.str(t.name);
        h.u32(uint32_t(t.ne.size()));
        for (uint64_t d : t.ne) h.u64(d);
        h.u32(0);           // F32
        h.u64(off);
        offs.push_back(off);
        off = align32(off + uint64_t(t.data.size()) * 4);
    }
    std::vector<uint8_t> file = h.b;
    while (file.size() % 32) file.push_back(0);
    const uint64_t data_start = file.size();
    file.resize(data_start + off, 0);
    for (size_t i = 0; i < ts.size(); ++i)
        std::memcpy(file.data() + data_start + offs[i], ts[i].data.data(), ts[i].data.size() * 4);

    FILE* f = std::fopen(path.c_str(), "wb");
    assert(f);
    std::fwrite(file.data(), 1, file.size(), f);
    std::fclose(f);
}

int main() {
    const std::string path = "./tiny_roundtrip.gguf";
    write_gguf(path);

    auto mf = moe::load_gguf(path);
    const moe::Model& m = mf->model();
    assert(m.cfg.n_layers == 1 && m.cfg.d_model == DM && m.cfg.d_head == DH);
    assert(m.cfg.vocab_size == VOCAB && m.cfg.is_moe() && m.cfg.n_experts == NE);
    std::printf("  [ok] loaded tiny GGUF: %zu tensors\n", m.tensors.size());

    moe::CpuBackendF32 be;
    moe::Runner r(m, be, 8);
    std::vector<float> logits(VOCAB);
    r.forward(/*token=*/1, /*pos=*/0, logits);

    // pinned by test_forward.cpp's independent pos=0 reference check.
    const float want[VOCAB] = {0.007492f, -0.002939f, -0.002221f};
    for (int i = 0; i < VOCAB; ++i) {
        if (std::fabs(logits[i] - want[i]) > 1e-4f) {
            std::printf("  FAIL logit[%d]=%g want %g\n", i, logits[i], want[i]);
            assert(false);
        }
    }
    std::printf("  [ok] on-disk forward matches pinned logits (%.6f %.6f %.6f)\n",
                logits[0], logits[1], logits[2]);

    std::remove(path.c_str());
    std::printf("\nGGUF ROUNDTRIP TEST PASSED\n");
    return 0;
}
