// Hand-derived known-answer tests for moe::dequantize.
// Each block is built with a simple/uniform scale configuration so the exact
// F32 output can be computed by hand from the ggml spec (independent of the
// implementation under test). All expected values are integer-valued.
#include "moe/dequant.hpp"
#include "moe/tensor.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using std::uint8_t;

static const uint16_t H0 = 0x0000, H1 = 0x3C00, H2 = 0x4000; // fp16 0.0, 1.0, 2.0

static void put16(std::vector<uint8_t>& b, size_t off, uint16_t v) {
    b[off] = uint8_t(v); b[off + 1] = uint8_t(v >> 8);
}
static void putf32(std::vector<uint8_t>& b, size_t off, float f) {
    std::memcpy(&b[off], &f, 4);
}
static std::vector<float> deq(moe::DType dt, const std::vector<uint8_t>& blk, int64_t n) {
    std::vector<float> out(size_t(n), -999.0f);
    moe::dequantize(dt, blk.data(), n, out.data());
    return out;
}
static void all_eq(const std::vector<float>& y, float v, const char* tag) {
    for (size_t i = 0; i < y.size(); ++i)
        if (y[i] != v) { std::printf("  FAIL %s: y[%zu]=%g expected %g\n", tag, i, y[i], v); assert(false); }
    std::printf("  [ok] %s: all %zu == %g\n", tag, y.size(), v);
}

int main() {
    // ---- Q4_0 (32 elems, 18 bytes): d=1; qs[j]=j -> y[j]=j-8, y[j+16]=-8 ----
    {
        std::vector<uint8_t> b(18, 0);
        put16(b, 0, H1);
        for (int j = 0; j < 16; ++j) b[2 + j] = uint8_t(j);  // low nibble j, high 0
        auto y = deq(moe::DType::Q4_0, b, 32);
        for (int j = 0; j < 16; ++j) { assert(y[j] == j - 8); assert(y[j + 16] == -8); }
        std::printf("  [ok] Q4_0 ramp\n");
    }

    // ---- Q8_0 (32 elems, 34 bytes): d=1; qs[j]=j-16 -> y[j]=j-16 ----
    {
        std::vector<uint8_t> b(34, 0);
        put16(b, 0, H1);
        for (int j = 0; j < 32; ++j) b[2 + j] = uint8_t(int8_t(j - 16));
        auto y = deq(moe::DType::Q8_0, b, 32);
        for (int j = 0; j < 32; ++j) assert(y[j] == j - 16);
        std::printf("  [ok] Q8_0 ramp\n");
    }

    // ---- Q2_K (84 bytes): d=1, dmin=2, scales=0x21 (scale=1,min=2), qs=0xFF.
    // y = d*1*3 - dmin*2 = 3 - 4 = -1 everywhere. ----
    {
        std::vector<uint8_t> b(84, 0);
        for (int i = 0; i < 16; ++i) b[i] = 0x21;     // scales
        for (int i = 0; i < 64; ++i) b[16 + i] = 0xFF; // qs
        put16(b, 80, H1);  // d
        put16(b, 82, H2);  // dmin
        all_eq(deq(moe::DType::Q2_K, b, 256), -1.0f, "Q2_K (scale+min)");
    }

    // ---- Q3_K (110 bytes): uniform 6-bit scale S=34 (-> scale-32 = 2), d=1.
    // raw scale bytes: [0..3]=0x22, [4..7]=0x22, [8..11]=0xAA. qs=0x55 ((q>>sh)&3=1),
    // hmask=0 (=> subtract 4). value = 1-4 = -3; y = 2 * -3 = -6 everywhere. ----
    {
        std::vector<uint8_t> b(110, 0);
        // hmask p[0..31] = 0 (already); qs p[32..95] = 0x55
        for (int i = 0; i < 64; ++i) b[32 + i] = 0x55;
        for (int i = 0; i < 4; ++i)  b[96 + i] = 0x22;
        for (int i = 4; i < 8; ++i)  b[96 + i] = 0x22;
        for (int i = 8; i < 12; ++i) b[96 + i] = 0xAA;
        put16(b, 108, H1); // d
        all_eq(deq(moe::DType::Q3_K, b, 256), -6.0f, "Q3_K (scale repack+hmask)");
    }

    // ---- Q4_K (144 bytes): d=1, dmin=0, scales pattern giving sc=1,m=0 for all
    // 8 sub-blocks: {1,1,1,1,0,0,0,0,1,1,1,1}. qs=0x21 -> low nibble 1, high 2.
    // Each 64-group: 32 ones then 32 twos. ----
    {
        std::vector<uint8_t> b(144, 0);
        put16(b, 0, H1); put16(b, 2, H0);
        const uint8_t sc[12] = {1,1,1,1, 0,0,0,0, 1,1,1,1};
        for (int i = 0; i < 12; ++i) b[4 + i] = sc[i];
        for (int i = 0; i < 128; ++i) b[16 + i] = 0x21;
        auto y = deq(moe::DType::Q4_K, b, 256);
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) { assert(y[g*64 + l] == 1); assert(y[g*64 + 32 + l] == 2); }
        }
        std::printf("  [ok] Q4_K (6-bit scale unpack, both branches)\n");
    }

    // ---- Q5_K (176 bytes): d=1,dmin=0, same scales (sc=1,m=0). ql=0x10
    // (low nibble 0, high 1), qh=0xFF (every high-bit set -> +16).
    // y = [16 x32, 17 x32] per 64-group. ----
    {
        std::vector<uint8_t> b(176, 0);
        put16(b, 0, H1); put16(b, 2, H0);
        const uint8_t sc[12] = {1,1,1,1, 0,0,0,0, 1,1,1,1};
        for (int i = 0; i < 12; ++i) b[4 + i] = sc[i];
        for (int i = 0; i < 32; ++i)  b[16 + i] = 0xFF;  // qh
        for (int i = 0; i < 128; ++i) b[48 + i] = 0x10;  // ql
        auto y = deq(moe::DType::Q5_K, b, 256);
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) { assert(y[g*64 + l] == 16); assert(y[g*64 + 32 + l] == 17); }
        }
        std::printf("  [ok] Q5_K (high-bit + nibble + scale)\n");
    }

    // ---- Q6_K (210 bytes): d=1, scales all=1. ----
    // Case A: ql=qh=0 -> q = 0-32 = -32 everywhere; y = -32.
    {
        std::vector<uint8_t> b(210, 0);
        for (int i = 0; i < 16; ++i) b[192 + i] = 1;  // int8 scales
        put16(b, 208, H1);
        all_eq(deq(moe::DType::Q6_K, b, 256), -32.0f, "Q6_K (zero -> -32)");
    }
    // Case B: ql[0]=0x0F, qh[0]=0x03 -> q1[0] = (15 | 3<<4) - 32 = 63-32 = 31. ----
    {
        std::vector<uint8_t> b(210, 0);
        for (int i = 0; i < 16; ++i) b[192 + i] = 1;
        put16(b, 208, H1);
        b[0] = 0x0F;    // ql[0]
        b[128] = 0x03;  // qh[0]
        auto y = deq(moe::DType::Q6_K, b, 256);
        assert(y[0] == 31);   // low nibble | low-2-of-qh << 4
        assert(y[32] == -32); // q2[0]: ql[32]=0, qh bits 2..3 =0
        assert(y[64] == -32); // q3[0]: ql[0]>>4 = 0
        std::printf("  [ok] Q6_K (ql|qh packing): y[0]=%g\n", y[0]);
    }

    // ---- Q8_K (292 bytes): float d=1; qs[j]=j-128 -> y[j]=j-128. ----
    {
        std::vector<uint8_t> b(292, 0);
        putf32(b, 0, 1.0f);
        for (int j = 0; j < 256; ++j) b[4 + j] = uint8_t(int8_t(j - 128));
        auto y = deq(moe::DType::Q8_K, b, 256);
        for (int j = 0; j < 256; ++j) assert(y[j] == j - 128);
        std::printf("  [ok] Q8_K ramp\n");
    }

    // ---- F16 passthrough: 1.0, 2.0, 0.0 ----
    {
        std::vector<uint8_t> b(6, 0);
        put16(b, 0, H1); put16(b, 2, H2); put16(b, 4, H0);
        auto y = deq(moe::DType::F16, b, 3);
        assert(y[0] == 1.0f && y[1] == 2.0f && y[2] == 0.0f);
        std::printf("  [ok] F16 passthrough\n");
    }

    // ---- block-misalignment rejection ----
    {
        std::vector<uint8_t> b(210, 0);
        bool threw = false;
        try { auto y = deq(moe::DType::Q6_K, b, 255); (void)y; }
        catch (const std::exception& e) { threw = true; std::printf("  [ok] rejected n=255: %s\n", e.what()); }
        assert(threw);
    }

    std::printf("\nALL DEQUANT TESTS PASSED\n");
    return 0;
}
