// End-to-end tests for moe::Runner on a tiny synthetic F32 MoE model.
// Expected outputs are recomputed by an independent reference in cases where
// the pass collapses to a verifiable chain:
//   * pos=0: attention softmax over one score = 1, so att = V (RoPE at pos 0 is
//     identity) -> the whole forward is a plain recomputable sequence;
//   * zeroed Wq/Wk: all scores equal -> attention = mean of V over the cache.
#include "moe/cpu_backend.hpp"
#include "moe/forward.hpp"
#include "moe/model.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

using std::vector;

// ---- model dimensions ----
static const int DM = 4, NL = 1, NH = 2, NKV = 2, DH = 2, VOCAB = 3, NE = 2, TOPK = 1, DFF = 4;
static const float EPS = 1e-5f;

struct Store {
    std::deque<vector<float>> bufs;        // stable addresses across adds
    moe::Model model;
    void add(const std::string& name, vector<int64_t> shape, vector<float> data) {
        bufs.push_back(std::move(data));
        moe::Tensor t;
        t.name = name; t.dtype = moe::DType::F32; t.shape = std::move(shape);
        t.data = bufs.back().data(); t.nbytes = bufs.back().size() * 4;
        model.tensors[name] = t;
    }
    const float* get(const std::string& n) const {
        return static_cast<const float*>(model.tensors.at(n).data);
    }
};

static vector<float> gen(int n, double seed) {
    vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = 0.1f * std::sin(seed * 1.7 + i * 0.9 + 0.3);
    return v;
}
// Scaled variant: used for the attention projections so the attention path
// (and thus RoPE's effect on it) is a sizeable, not vanishing, contribution.
static vector<float> gens(int n, double seed, float scale) {
    vector<float> v = gen(n, seed);
    for (float& f : v) f *= scale;
    return v;
}

static void build(Store& s, bool zero_qk) {
    auto& c = s.model.cfg;
    c.n_layers = NL; c.n_heads = NH; c.n_kv_heads = NKV; c.d_model = DM; c.d_head = DH;
    c.vocab_size = VOCAB; c.max_seq_len = 8; c.rms_eps = EPS; c.rope_theta = 10000.0f;
    c.n_experts = NE; c.n_experts_used = TOPK; c.d_expert_ff = DFF;

    s.add("token_embd.weight", {VOCAB, DM}, gen(VOCAB * DM, 1));
    s.add("blk.0.attn_norm.weight", {DM}, gen(DM, 2));
    s.add("blk.0.attn_q.weight", {NH * DH, DM}, zero_qk ? vector<float>(NH * DH * DM, 0.f) : gens(NH * DH * DM, 3, 6.f));
    s.add("blk.0.attn_k.weight", {NKV * DH, DM}, zero_qk ? vector<float>(NKV * DH * DM, 0.f) : gens(NKV * DH * DM, 4, 6.f));
    s.add("blk.0.attn_v.weight", {NKV * DH, DM}, gens(NKV * DH * DM, 5, 6.f));
    s.add("blk.0.attn_output.weight", {DM, NH * DH}, gens(DM * NH * DH, 6, 6.f));
    s.add("blk.0.ffn_norm.weight", {DM}, gen(DM, 7));
    s.add("blk.0.ffn_gate_inp.weight", {NE, DM}, gen(NE * DM, 8));
    s.add("blk.0.ffn_gate_exps.weight", {NE, DFF, DM}, gen(NE * DFF * DM, 9));
    s.add("blk.0.ffn_up_exps.weight", {NE, DFF, DM}, gen(NE * DFF * DM, 10));
    s.add("blk.0.ffn_down_exps.weight", {NE, DM, DFF}, gen(NE * DM * DFF, 11));
    s.add("output_norm.weight", {DM}, gen(DM, 12));
    s.add("output.weight", {VOCAB, DM}, gen(VOCAB * DM, 13));
}

// ---- reference primitives ----
static vector<float> mv(const float* W, int rows, int cols, const float* x) {
    vector<float> y(rows, 0.f);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) y[r] += W[r * cols + c] * x[c];
    return y;
}
static vector<float> rms(const float* x, const float* g, int n) {
    double ss = 0; for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    float inv = 1.f / std::sqrt(float(ss / n) + EPS);
    vector<float> o(n); for (int i = 0; i < n; ++i) o[i] = x[i] * inv * g[i];
    return o;
}
static float silu(float v) { return v / (1.f + std::exp(-v)); }
static void smax(vector<float>& v) {
    float mx = v[0]; for (float f : v) mx = std::max(mx, f);
    float s = 0; for (float& f : v) { f = std::exp(f - mx); s += f; }
    for (float& f : v) f /= s;
}
// expert FFN on normalized hidden hn -> d_model vector
static vector<float> expert(const Store& s, int e, const vector<float>& hn) {
    const float* ge = s.get("blk.0.ffn_gate_exps.weight") + e * DFF * DM;
    const float* ue = s.get("blk.0.ffn_up_exps.weight")   + e * DFF * DM;
    const float* de = s.get("blk.0.ffn_down_exps.weight") + e * DM * DFF;
    auto g = mv(ge, DFF, DM, hn.data());
    auto u = mv(ue, DFF, DM, hn.data());
    vector<float> h(DFF); for (int j = 0; j < DFF; ++j) h[j] = silu(g[j]) * u[j];
    return mv(de, DM, DFF, h.data());
}
// shared MoE tail: given x1 (post-attention residual), return final logits
static vector<float> moe_tail(const Store& s, const vector<float>& x1) {
    auto hn = rms(x1.data(), s.get("blk.0.ffn_norm.weight"), DM);
    auto gate = mv(s.get("blk.0.ffn_gate_inp.weight"), NE, DM, hn.data());
    smax(gate);
    int e = int(std::max_element(gate.begin(), gate.end()) - gate.begin()); // top-1, w=1
    auto ff = expert(s, e, hn);
    vector<float> x2(DM); for (int i = 0; i < DM; ++i) x2[i] = x1[i] + ff[i];
    auto xn = rms(x2.data(), s.get("output_norm.weight"), DM);
    return mv(s.get("output.weight"), VOCAB, DM, xn.data());
}
static void close(const vector<float>& a, const vector<float>& b, const char* tag) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i)
        if (std::fabs(a[i] - b[i]) > 1e-4f) { std::printf("  FAIL %s [%zu]: %g vs %g\n", tag, i, a[i], b[i]); assert(false); }
    std::printf("  [ok] %s matches reference (", tag);
    for (float f : a) std::printf("%.5f ", f);
    std::printf(")\n");
}

int main() {
    moe::CpuBackendF32 be;

    // ---- Test 1: pos=0 exact match ----
    {
        Store s; build(s, /*zero_qk=*/false);
        moe::Runner r(s.model, be, 8);
        const int tok = 1;
        vector<float> got(VOCAB);
        r.forward(tok, 0, got);

        // reference: att = V (single position), then Wo, residual, MoE tail.
        auto x0 = vector<float>(s.get("token_embd.weight") + tok * DM, s.get("token_embd.weight") + tok * DM + DM);
        auto h  = rms(x0.data(), s.get("blk.0.attn_norm.weight"), DM);
        auto v  = mv(s.get("blk.0.attn_v.weight"), NKV * DH, DM, h.data());  // att == v at pos 0
        auto proj = mv(s.get("blk.0.attn_output.weight"), DM, NH * DH, v.data());
        vector<float> x1(DM); for (int i = 0; i < DM; ++i) x1[i] = x0[i] + proj[i];
        auto want = moe_tail(s, x1);
        close(got, want, "pos0 full forward");
    }

    // ---- Test 2: zeroed Wq/Wk, 2 tokens -> attention averages V over cache ----
    {
        Store s; build(s, /*zero_qk=*/true);
        moe::Runner r(s.model, be, 8);
        vector<int32_t> prompt = {0, 2};
        auto got = r.forward_prompt(prompt);  // logits for last token (pos 1)

        const float* emb = s.get("token_embd.weight");
        auto v_of = [&](int tok) {
            auto x = vector<float>(emb + tok * DM, emb + tok * DM + DM);
            auto h = rms(x.data(), s.get("blk.0.attn_norm.weight"), DM);
            return mv(s.get("blk.0.attn_v.weight"), NKV * DH, DM, h.data());
        };
        auto v0 = v_of(0), v1 = v_of(2);
        vector<float> att(DM); for (int i = 0; i < DM; ++i) att[i] = 0.5f * (v0[i] + v1[i]); // uniform scores
        auto x1e = vector<float>(emb + 2 * DM, emb + 2 * DM + DM);
        auto proj = mv(s.get("blk.0.attn_output.weight"), DM, NH * DH, att.data());
        vector<float> x1(DM); for (int i = 0; i < DM; ++i) x1[i] = x1e[i] + proj[i];
        auto want = moe_tail(s, x1);
        close(got, want, "2-token KV-cache average");
    }

    // ---- Test 3: real Wq/Wk multi-token run is finite + greedy is valid ----
    {
        Store s; build(s, /*zero_qk=*/false);
        moe::Runner r(s.model, be, 16);
        vector<int32_t> prompt = {2, 0, 1, 1};
        auto logits = r.forward_prompt(prompt);
        for (float f : logits) assert(std::isfinite(f));
        int32_t nxt = r.greedy_next(prompt);
        assert(nxt >= 0 && nxt < VOCAB);
        std::printf("  [ok] 4-token RoPE run finite; greedy_next = %d\n", nxt);
    }

    // ---- Test 4: out-of-range position rejected ----
    {
        Store s; build(s, false);
        moe::Runner r(s.model, be, 2);
        vector<float> out(VOCAB);
        bool threw = false;
        try { r.forward(0, 5, out); } catch (const std::exception& e) { threw = true; std::printf("  [ok] rejected pos>=max_seq: %s\n", e.what()); }
        assert(threw);
    }

    // ---- Test 5: the RoPE override is wired into the forward pass ----
    // The override must reach apply_rope: disabling RoPE (None) vs applying it
    // (NeoX) has to change the output at pos>0, and must NOT change it at pos=0
    // (RoPE is identity there). (This model has d_head=2, where the Norm and
    // NeoX *pairings* coincide; test_rope covers their divergence at d_head>=4.)
    {
        Store s; build(s, /*zero_qk=*/false);
        vector<int32_t> prompt = {1, 2};  // pos 1 exercises the rotation

        moe::Runner r_off(s.model, be, 8, moe::RopeType::None);
        moe::Runner r_on (s.model, be, 8, moe::RopeType::NeoX);
        auto loff = r_off.forward_prompt(prompt);
        auto lon  = r_on.forward_prompt(prompt);
        for (float f : loff) assert(std::isfinite(f));
        for (float f : lon)  assert(std::isfinite(f));
        float maxd = 0.f;
        for (size_t i = 0; i < loff.size(); ++i) maxd = std::max(maxd, std::fabs(loff[i] - lon[i]));
        assert(maxd > 1e-6f);  // deterministic signal; attention weights scaled up so it is clear

        // pos=0 alone: RoPE is identity, so None and NeoX must agree.
        moe::Runner r0off(s.model, be, 8, moe::RopeType::None);
        moe::Runner r0on (s.model, be, 8, moe::RopeType::NeoX);
        vector<float> g0off(VOCAB), g0on(VOCAB);
        r0off.forward(1, 0, g0off);
        r0on.forward(1, 0, g0on);
        close(g0off, g0on, "pos0 None==NeoX (rope identity)");
        std::printf("  [ok] RoPE override reaches the forward pass (off vs on differ at pos>0)\n");
    }

    std::printf("\nALL FORWARD TESTS PASSED\n");
    return 0;
}
