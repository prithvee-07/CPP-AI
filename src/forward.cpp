// src/forward.cpp — reference forward pass implementation.
#include "moe/forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>

#include "moe/dequant.hpp"

namespace moe {
namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("forward: " + m); }

// Bytes of one in_features-long weight row (mirrors cpu_backend); validates a
// quantized row begins on a block boundary.
std::size_t weight_row_bytes(DType dt, int64_t in) {
    if (dt == DType::F32) return std::size_t(in) * 4;
    if (dt == DType::F16) return std::size_t(in) * 2;
    const BlockGeom g = block_geom(dt);
    if (g.elems == 0) fail("unsupported weight dtype");
    if (in % int64_t(g.elems) != 0) fail("in_features not a block multiple");
    return std::size_t(in / int64_t(g.elems)) * g.bytes;
}

// A 2-D {out,in} view of expert `e` inside a stacked 3-D expert tensor
// {n_experts, out, in} (row-major; experts quantized independently along `in`).
Tensor slice_expert(const Tensor& t, int e) {
    if (t.shape.size() != 3) fail("expert tensor is not 3-D");
    const int64_t ne = t.shape[0], rows = t.shape[1], cols = t.shape[2];
    if (e < 0 || e >= ne) fail("expert index out of range");
    const std::size_t rb = weight_row_bytes(t.dtype, cols);
    const std::size_t expert_bytes = std::size_t(rows) * rb;
    Tensor s;
    s.dtype = t.dtype;
    s.shape = {rows, cols};
    s.data  = static_cast<const uint8_t*>(t.data) + std::size_t(e) * expert_bytes;
    s.nbytes = expert_bytes;
    return s;
}

void softmax(std::span<float> v) {
    if (v.empty()) return;
    float mx = v[0];
    for (float f : v) mx = std::max(mx, f);
    float sum = 0.0f;
    for (float& f : v) { f = std::exp(f - mx); sum += f; }
    const float inv = 1.0f / sum;
    for (float& f : v) f *= inv;
}

// NeoX / rotate-half RoPE over a buffer of `heads` heads, each `d_head` long.
void rope(std::span<float> buf, int heads, int d_head, int32_t pos, float theta) {
    const int half = d_head / 2;
    for (int h = 0; h < heads; ++h) {
        float* v = buf.data() + std::size_t(h) * d_head;
        for (int i = 0; i < half; ++i) {
            const float freq  = std::pow(theta, -2.0f * float(i) / float(d_head));
            const float angle = float(pos) * freq;
            const float c = std::cos(angle), s = std::sin(angle);
            const float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

ModelConfig capped(const ModelConfig& c, int32_t max_seq) {
    ModelConfig cc = c;
    if (max_seq > 0) cc.max_seq_len = max_seq;
    if (cc.max_seq_len <= 0) cc.max_seq_len = 1;  // KV-cache needs >=1 slot
    return cc;
}

}  // namespace

Runner::Runner(const Model& model, Backend& backend, int32_t max_seq)
    : m_(model), be_(backend), cfg_(capped(model.cfg, max_seq)), kv_(cfg_) {
    if (cfg_.d_model <= 0 || cfg_.n_layers <= 0 || cfg_.n_heads <= 0 || cfg_.d_head <= 0)
        fail("model config is missing core dimensions");
    if (cfg_.n_heads % std::max(cfg_.n_kv_heads, 1) != 0)
        fail("n_heads is not a multiple of n_kv_heads");
}

void Runner::embed(int32_t token, std::span<float> x) const {
    const Tensor* emb = m_.get("token_embd.weight");
    if (!emb) fail("missing token_embd.weight");
    if (emb->cols() != cfg_.d_model) fail("token_embd width != d_model");
    if (token < 0 || token >= emb->rows()) fail("token id out of range");
    const std::size_t rb = weight_row_bytes(emb->dtype, cfg_.d_model);
    const auto* row = static_cast<const uint8_t*>(emb->data) + std::size_t(token) * rb;
    dequantize(emb->dtype, row, cfg_.d_model, x.data());
}

void Runner::rmsnorm(std::span<float> out, std::span<const float> x, const Tensor& w) const {
    const int64_t n = cfg_.d_model;
    if (w.dtype != DType::F32) fail("norm weight expected F32");  // norms ship as F32
    const auto* g = static_cast<const float*>(w.data);
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = 1.0f / std::sqrt(float(ss / double(n)) + cfg_.rms_eps);
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * inv * g[i];
}

void Runner::attention(int layer, int32_t pos, std::span<float> x) {
    const std::string pfx = "blk." + std::to_string(layer) + ".";
    auto req = [&](const std::string& s) -> const Tensor& {
        const Tensor* t = m_.get(pfx + s);
        if (!t) fail("missing " + pfx + s);
        return *t;
    };
    const int     dh      = cfg_.d_head;
    const int     nh      = cfg_.n_heads;
    const int     nkv     = std::max(cfg_.n_kv_heads, 1);
    const int     group   = nh / nkv;
    const int64_t q_dim   = int64_t(nh)  * dh;
    const int64_t kv_dim  = int64_t(nkv) * dh;
    const float   scale   = 1.0f / std::sqrt(float(dh));

    // Pre-attention RMSNorm.
    std::vector<float> h(cfg_.d_model);
    rmsnorm(h, x, req("attn_norm.weight"));

    // Q/K/V projections.
    std::vector<float> q(q_dim, 0.0f), k(kv_dim, 0.0f), v(kv_dim, 0.0f);
    be_.matvec(req("attn_q.weight"), h, q);
    be_.matvec(req("attn_k.weight"), h, k);
    be_.matvec(req("attn_v.weight"), h, v);

    // Positional rotation, then stash K/V for this position.
    rope(q, nh,  dh, pos, cfg_.rope_theta);
    rope(k, nkv, dh, pos, cfg_.rope_theta);
    std::copy(k.begin(), k.end(), kv_.k_at(layer, pos));
    std::copy(v.begin(), v.end(), kv_.v_at(layer, pos));

    // Scaled dot-product attention, causal over positions 0..pos.
    std::vector<float> att(q_dim, 0.0f), scores(std::size_t(pos) + 1);
    for (int hh = 0; hh < nh; ++hh) {
        const int    kvh = hh / group;
        const float* qh  = q.data() + std::size_t(hh) * dh;
        for (int p = 0; p <= pos; ++p) {
            const float* kp = kv_.k_at(layer, p) + std::size_t(kvh) * dh;
            float s = 0.0f;
            for (int d = 0; d < dh; ++d) s += qh[d] * kp[d];
            scores[std::size_t(p)] = s * scale;
        }
        softmax(std::span<float>(scores.data(), std::size_t(pos) + 1));
        float* oh = att.data() + std::size_t(hh) * dh;
        for (int p = 0; p <= pos; ++p) {
            const float* vp = kv_.v_at(layer, p) + std::size_t(kvh) * dh;
            const float   w  = scores[std::size_t(p)];
            for (int d = 0; d < dh; ++d) oh[d] += w * vp[d];
        }
    }

    // Output projection, residual add.
    std::vector<float> proj(cfg_.d_model, 0.0f);
    be_.matvec(req("attn_output.weight"), att, proj);
    for (int64_t i = 0; i < cfg_.d_model; ++i) x[i] += proj[i];
}

void Runner::ffn(int layer, std::span<const float> h, std::span<float> out) {
    const std::string pfx = "blk." + std::to_string(layer) + ".";
    std::fill(out.begin(), out.end(), 0.0f);

    const Tensor* gate_exps = m_.get(pfx + "ffn_gate_exps.weight");
    if (!gate_exps) {
        // Dense FFN fallback.
        auto req = [&](const std::string& s) -> const Tensor& {
            const Tensor* t = m_.get(pfx + s);
            if (!t) fail("missing " + pfx + s);
            return *t;
        };
        be_.expert_ffn(req("ffn_gate.weight"), req("ffn_up.weight"), req("ffn_down.weight"), h, out);
        return;
    }

    // --- MoE FFN ---
    const Tensor* up_exps   = m_.get(pfx + "ffn_up_exps.weight");
    const Tensor* down_exps = m_.get(pfx + "ffn_down_exps.weight");
    const Tensor* router    = m_.get(pfx + "ffn_gate_inp.weight");
    if (!up_exps || !down_exps || !router) fail("incomplete MoE tensors in " + pfx);

    const int n_exp = cfg_.n_experts;
    const int top_k = cfg_.n_experts_used;
    if (n_exp <= 0 || top_k <= 0 || top_k > n_exp) fail("bad MoE expert counts");

    // Router: softmax over all experts.
    std::vector<float> gate(n_exp, 0.0f);
    be_.matvec(*router, h, gate);
    softmax(gate);

    // Select top-k experts, renormalize their weights to sum 1.
    std::vector<int> idx(n_exp);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                      [&](int a, int b) { return gate[a] > gate[b]; });
    float wsum = 0.0f;
    for (int t = 0; t < top_k; ++t) wsum += gate[idx[t]];
    const float winv = wsum > 0.0f ? 1.0f / wsum : 0.0f;

    std::vector<float> tmp(cfg_.d_model);
    for (int t = 0; t < top_k; ++t) {
        const int e = idx[t];
        const float w = gate[e] * winv;
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        be_.expert_ffn(slice_expert(*gate_exps, e), slice_expert(*up_exps, e),
                       slice_expert(*down_exps, e), h, tmp);
        for (int64_t i = 0; i < cfg_.d_model; ++i) out[i] += w * tmp[i];
    }

    // Optional always-on shared expert (added with weight 1).
    const Tensor* sh_gate = m_.get(pfx + "ffn_gate_shexp.weight");
    const Tensor* sh_up   = m_.get(pfx + "ffn_up_shexp.weight");
    const Tensor* sh_down = m_.get(pfx + "ffn_down_shexp.weight");
    if (sh_gate && sh_up && sh_down) {
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        be_.expert_ffn(*sh_gate, *sh_up, *sh_down, h, tmp);
        for (int64_t i = 0; i < cfg_.d_model; ++i) out[i] += tmp[i];
    }
}

void Runner::forward(int32_t token, int32_t pos, std::span<float> out) {
    if (pos < 0 || pos >= cfg_.max_seq_len) fail("position out of KV-cache range");
    const int64_t vocab = cfg_.vocab_size;
    if (int64_t(out.size()) != vocab) fail("out length != vocab_size");

    std::vector<float> x(cfg_.d_model);
    embed(token, x);

    std::vector<float> ff(cfg_.d_model);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        attention(l, pos, x);            // x += attn(norm(x))
        const Tensor* ffn_norm = m_.get("blk." + std::to_string(l) + ".ffn_norm.weight");
        if (!ffn_norm) fail("missing blk." + std::to_string(l) + ".ffn_norm.weight");
        std::vector<float> hn(cfg_.d_model);
        rmsnorm(hn, x, *ffn_norm);
        ffn(l, hn, ff);                  // ff = FFN(norm(x))
        for (int64_t i = 0; i < cfg_.d_model; ++i) x[i] += ff[i];
    }

    // Final norm + output projection (tied to token_embd if no output.weight).
    const Tensor* onorm = m_.get("output_norm.weight");
    if (!onorm) fail("missing output_norm.weight");
    std::vector<float> xn(cfg_.d_model);
    rmsnorm(xn, x, *onorm);

    const Tensor* wout = m_.get("output.weight");
    if (!wout) wout = m_.get("token_embd.weight");
    if (!wout) fail("missing output.weight / token_embd.weight");
    if (wout->rows() != vocab) fail("output projection rows != vocab_size");
    std::fill(out.begin(), out.end(), 0.0f);
    be_.matvec(*wout, xn, out);
}

std::vector<float> Runner::forward_prompt(std::span<const int32_t> tokens) {
    if (tokens.empty()) fail("empty prompt");
    std::vector<float> logits(std::size_t(cfg_.vocab_size));
    for (std::size_t i = 0; i < tokens.size(); ++i)
        forward(tokens[i], int32_t(i), logits);
    return logits;
}

int32_t Runner::greedy_next(std::span<const int32_t> tokens) {
    const std::vector<float> logits = forward_prompt(tokens);
    return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

}  // namespace moe
