// src/moe_run.cpp — CLI: load a GGUF model, run the reference forward pass on a
// prompt of token ids, print / dump logits, and (optionally) diff them against
// a reference dump (e.g. exported from llama.cpp) to check the M1 oracle.
//
// There is no tokenizer here by design: the prompt is given as integer token
// ids, so this stays a pure engine/reference tool. Produce the ids and the
// reference logits with your known-good impl, then compare.
//
//   moe_run <model.gguf> [--tokens 1,2,3] [--topk 10]
//                        [--dump logits.f32] [--ref ref.f32] [--max-seq N]
//                        [--rope norm|neox|none]
//
// Logit dumps are raw little-endian float32, length = vocab_size (the LAST
// token's logits). --ref reports max/mean/RMS error, cosine similarity and
// whether the argmax (greedy next token) agrees.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "moe/cpu_backend.hpp"
#include "moe/forward.hpp"
#include "moe/loader.hpp"

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "moe_run: %s\n", msg.c_str());
    std::exit(2);
}

const char* rope_name(moe::RopeType t) {
    switch (t) {
        case moe::RopeType::None: return "none";
        case moe::RopeType::Norm: return "norm";
        case moe::RopeType::NeoX: return "neox";
    }
    return "?";
}

moe::RopeType parse_rope(const std::string& s) {
    if (s == "norm") return moe::RopeType::Norm;
    if (s == "neox") return moe::RopeType::NeoX;
    if (s == "none") return moe::RopeType::None;
    die("--rope expects norm|neox|none, got: " + s);
}

std::vector<int32_t> parse_tokens(const std::string& s) {
    std::vector<int32_t> out;
    std::size_t i = 0;
    while (i < s.size()) {
        std::size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back(int32_t(std::strtol(s.substr(i, j - i).c_str(), nullptr, 10)));
        i = j + 1;
    }
    return out;
}

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) die("cannot open " + path);
    const std::streamsize n = f.tellg();
    if (n < 0 || n % 4 != 0) die("bad logit file size: " + path);
    f.seekg(0);
    std::vector<float> v(std::size_t(n) / 4);
    if (!f.read(reinterpret_cast<char*>(v.data()), n)) die("read failed: " + path);
    return v;
}

void write_f32(const std::string& path, std::span<const float> v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) die("cannot write " + path);
    f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4));
}

int argmax(std::span<const float> v) {
    return int(std::max_element(v.begin(), v.end()) - v.begin());
}

void print_topk(std::span<const float> logits, int k) {
    std::vector<int> idx(logits.size());
    for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = int(i);
    k = std::min<int>(k, int(idx.size()));
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    std::printf("top-%d logits (token : value):\n", k);
    for (int i = 0; i < k; ++i) std::printf("  %6d : % .6f\n", idx[i], logits[idx[i]]);
}

int diff(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        std::printf("MISMATCH: lengths differ (%zu vs %zu)\n", a.size(), b.size());
        return 1;
    }
    double maxabs = 0, sumabs = 0, sumsq = 0, da = 0, db = 0, dab = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs(double(a[i]) - double(b[i]));
        maxabs = std::max(maxabs, e);
        sumabs += e; sumsq += e * e;
        da += double(a[i]) * a[i]; db += double(b[i]) * b[i]; dab += double(a[i]) * b[i];
    }
    const double n = double(a.size());
    const double cos = (da > 0 && db > 0) ? dab / (std::sqrt(da) * std::sqrt(db)) : 0.0;
    const int am_a = argmax(a), am_b = argmax(b);
    std::printf("--- diff vs reference (%zu logits) ---\n", a.size());
    std::printf("  max |err|   : %.6e\n", maxabs);
    std::printf("  mean |err|  : %.6e\n", sumabs / n);
    std::printf("  RMS err     : %.6e\n", std::sqrt(sumsq / n));
    std::printf("  cosine sim  : %.8f\n", cos);
    std::printf("  argmax      : ours=%d ref=%d  %s\n", am_a, am_b, am_a == am_b ? "MATCH" : "DIFFER");
    return am_a == am_b ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) die("usage: moe_run <model.gguf> [--tokens a,b,c] [--topk N] "
                      "[--dump FILE] [--ref FILE] [--max-seq N]");

    std::string model_path = argv[1];
    std::vector<int32_t> tokens = {0};
    int topk = 10, user_max_seq = 0;
    std::string dump_path, ref_path;
    std::optional<moe::RopeType> rope_override;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) die("missing value for " + a); return argv[++i]; };
        if (a == "--tokens")       tokens = parse_tokens(next());
        else if (a == "--topk")    topk = int(std::strtol(next().c_str(), nullptr, 10));
        else if (a == "--dump")    dump_path = next();
        else if (a == "--ref")     ref_path = next();
        else if (a == "--max-seq") user_max_seq = int(std::strtol(next().c_str(), nullptr, 10));
        else if (a == "--rope")    rope_override = parse_rope(next());
        else die("unknown argument: " + a);
    }
    if (tokens.empty()) die("empty prompt");

    std::unique_ptr<moe::ModelFile> mf;
    try {
        mf = moe::load_gguf(model_path);
    } catch (const std::exception& e) {
        die(std::string("load failed: ") + e.what());
    }
    const moe::Model& model = mf->model();
    const moe::ModelConfig& c = model.cfg;

    std::printf("loaded %s\n", model_path.c_str());
    std::printf("  layers=%d  d_model=%d  heads=%d/%d  d_head=%d  vocab=%d\n",
                c.n_layers, c.d_model, c.n_heads, c.n_kv_heads, c.d_head, c.vocab_size);
    std::printf("  rope=%s%s\n", rope_name(rope_override.value_or(c.rope_type)),
                rope_override ? " (overridden via --rope)" : " (from architecture)");
    if (c.is_moe())
        std::printf("  MoE: experts=%d top_k=%d shared=%d d_expert_ff=%d\n",
                    c.n_experts, c.n_experts_used, c.n_shared_experts, c.d_expert_ff);
    std::printf("  tensors=%zu  prompt=%zu tokens\n", model.tensors.size(), tokens.size());
    if (c.vocab_size <= 0) die("model has no vocab_size; cannot produce logits");

    const int needed = int(tokens.size());
    int max_seq = user_max_seq > 0 ? user_max_seq : (c.max_seq_len > 0 ? c.max_seq_len : needed);
    if (max_seq < needed) max_seq = needed;

    moe::CpuBackendF32 backend;
    std::vector<float> logits;
    try {
        moe::Runner runner(model, backend, max_seq, rope_override);
        logits = runner.forward_prompt(tokens);
    } catch (const std::exception& e) {
        die(std::string("forward failed: ") + e.what());
    }

    std::printf("\n");
    print_topk(logits, topk);
    std::printf("greedy next token = %d\n", argmax(logits));

    if (!dump_path.empty()) { write_f32(dump_path, logits); std::printf("wrote %s (%zu floats)\n", dump_path.c_str(), logits.size()); }

    int rc = 0;
    if (!ref_path.empty()) {
        std::printf("\n");
        rc = diff(logits, read_f32(ref_path));
    }
    return rc;
}
