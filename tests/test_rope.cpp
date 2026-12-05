// Known-answer tests for moe::apply_rope and moe::rope_type_for_arch.
//
// The thing that actually differs between the two RoPE conventions — and the
// easy thing to get wrong — is which element pairs are rotated: Norm pairs
// (2i, 2i+1), NeoX pairs (i, i+d_head/2). These tests pin that pairing against
// an independent, explicitly-indexed reference, for a single head and for
// multiple heads, and confirm pos=0 is identity, None is a no-op, and the
// arch table maps the load-bearing cases.
#include "moe/rope.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using std::vector;

// Reference rotation written out longhand, independent of apply_rope's loop.
static vector<float> ref_rope(moe::RopeType type, vector<float> v, int heads,
                              int d_head, int pos, float theta) {
    if (type == moe::RopeType::None) return v;
    const int half = d_head / 2;
    for (int h = 0; h < heads; ++h) {
        float* p = v.data() + h * d_head;
        for (int i = 0; i < half; ++i) {
            const float angle = pos * std::pow(theta, -2.0f * float(i) / float(d_head));
            const float c = std::cos(angle), s = std::sin(angle);
            const int a = (type == moe::RopeType::Norm) ? 2 * i : i;
            const int b = (type == moe::RopeType::Norm) ? 2 * i + 1 : i + half;
            const float x0 = p[a], x1 = p[b];
            p[a] = x0 * c - x1 * s;
            p[b] = x0 * s + x1 * c;
        }
    }
    return v;
}

static void close(const vector<float>& got, const vector<float>& want, const char* tag) {
    assert(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i)
        if (std::fabs(got[i] - want[i]) > 1e-6f) {
            std::printf("  FAIL %s [%zu]: %g vs %g\n", tag, i, got[i], want[i]);
            assert(false);
        }
    std::printf("  [ok] %s\n", tag);
}

static vector<float> apply(moe::RopeType type, vector<float> v, int heads,
                           int d_head, int pos, float theta) {
    moe::apply_rope(type, v.data(), heads, d_head, pos, theta);
    return v;
}

int main() {
    const float theta = 10000.0f;

    // Single head, d_head=4, pos=1 — Norm and NeoX rotate different pairs.
    {
        const int heads = 1, dh = 4, pos = 1;
        vector<float> in = {1.0f, 2.0f, 3.0f, 4.0f};
        close(apply(moe::RopeType::Norm, in, heads, dh, pos, theta),
              ref_rope(moe::RopeType::Norm, in, heads, dh, pos, theta), "Norm d=4 pos=1");
        close(apply(moe::RopeType::NeoX, in, heads, dh, pos, theta),
              ref_rope(moe::RopeType::NeoX, in, heads, dh, pos, theta), "NeoX d=4 pos=1");

        // The two conventions must genuinely disagree here (not both identity).
        auto n = apply(moe::RopeType::Norm, in, heads, dh, pos, theta);
        auto x = apply(moe::RopeType::NeoX, in, heads, dh, pos, theta);
        bool differ = false;
        for (size_t i = 0; i < n.size(); ++i) if (std::fabs(n[i] - x[i]) > 1e-6f) differ = true;
        assert(differ);
        std::printf("  [ok] Norm != NeoX for d=4 pos=1\n");

        // Explicit first-pair check for Norm: (v0,v1) rotate by angle=1 rad.
        const float c = std::cos(1.0f), s = std::sin(1.0f);
        assert(std::fabs(n[0] - (1.0f * c - 2.0f * s)) < 1e-6f);
        assert(std::fabs(n[1] - (1.0f * s + 2.0f * c)) < 1e-6f);
        std::printf("  [ok] Norm first pair matches closed form\n");
    }

    // Multiple heads, odd-ish d_head, larger pos.
    {
        const int heads = 3, dh = 6, pos = 5;
        vector<float> in(heads * dh);
        for (size_t i = 0; i < in.size(); ++i) in[i] = 0.3f * float(i) - 1.1f;
        close(apply(moe::RopeType::Norm, in, heads, dh, pos, theta),
              ref_rope(moe::RopeType::Norm, in, heads, dh, pos, theta), "Norm 3x6 pos=5");
        close(apply(moe::RopeType::NeoX, in, heads, dh, pos, theta),
              ref_rope(moe::RopeType::NeoX, in, heads, dh, pos, theta), "NeoX 3x6 pos=5");
    }

    // pos=0 is identity for both pairings; None never changes anything.
    {
        const int heads = 2, dh = 4;
        vector<float> in = {1.f, -2.f, 3.f, -4.f, 5.f, -6.f, 7.f, -8.f};
        close(apply(moe::RopeType::Norm, in, heads, dh, 0, theta), in, "Norm pos=0 identity");
        close(apply(moe::RopeType::NeoX, in, heads, dh, 0, theta), in, "NeoX pos=0 identity");
        close(apply(moe::RopeType::None, in, heads, dh, 7, theta), in, "None is a no-op");
    }

    // Architecture table: llama family -> Norm; everything else -> NeoX.
    {
        assert(moe::rope_type_for_arch("llama")     == moe::RopeType::Norm);
        assert(moe::rope_type_for_arch("baichuan")  == moe::RopeType::Norm);
        assert(moe::rope_type_for_arch("qwen2")     == moe::RopeType::NeoX);
        assert(moe::rope_type_for_arch("qwen3moe")  == moe::RopeType::NeoX);
        assert(moe::rope_type_for_arch("deepseek2") == moe::RopeType::NeoX);
        assert(moe::rope_type_for_arch("")          == moe::RopeType::NeoX);
        assert(moe::rope_type_for_arch("something-new") == moe::RopeType::NeoX);
        std::printf("  [ok] rope_type_for_arch maps llama->Norm, others->NeoX\n");
    }

    std::printf("\nALL ROPE TESTS PASSED\n");
    return 0;
}
